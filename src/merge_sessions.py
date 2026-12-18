"""Combine processed Android sessions in a separate output/merged directory."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
import threading

import cv2
import numpy as np

from common.data_io import merged_root, session_names, settings
from common.progress import StageProgress
from camera_registration.multisession import (Walk, discover, fit, residuals, sample_surfaces,
                                             split_tracks)


def statistics(errors):
    return dict(count=int(len(errors)), median_m=float(np.median(errors)),
                p90_m=float(np.percentile(errors,90)), within_25cm=int((errors<.25).sum()))


def check_overlap(count, matches, train, test, errors):
    """Every session must link through distributed and independently checked matches."""
    links = []
    for a,b in np.unique(matches[:,:2].astype(int),axis=0):
        if a==b:
            continue
        pair = (matches[:,0]==a)&(matches[:,1]==b)
        good = matches[pair&train&(errors<.25)]
        held = errors[pair&test]
        if (len(good)>=25 and len(held)>=10 and np.median(held)<=.25 and
                min(len(np.unique(good[:,side])) for side in (2,3))>=3):
            links.append((a,b))
    group = {0}
    for _ in range(count):
        for a,b in links:
            if a in group or b in group:
                group.update((a,b))
    if len(group)!=count:
        raise ValueError("Insufficient visual agreement between GPS sessions")


def align(walks, dest, progress=None):
    matches = discover(walks, progress=progress)
    train,test = split_tracks(matches)
    cross = matches[:,0]!=matches[:,1]
    np.savez(dest/"ties.npz",matches=matches,train=train,test=test)
    if (train&cross).sum()<30 or (test&cross).sum()<10:
        raise ValueError("Too few independent visual correspondences to merge")
    if progress is not None:
        progress.update(19.0, "표면 법선 샘플링 및 정합 최적화", force=True)
    surfaces = [sample_surfaces(w) for w in walks]
    position,rotation,scale = fit(walks,matches[train],surfaces=surfaces)
    initial = np.vstack([w.C+w.offset-walks[0].offset for w in walks])
    baseline = residuals(walks,matches,initial,np.tile(np.eye(3),(len(initial),1,1)),np.ones(len(initial)))
    adjusted = residuals(walks,matches,position,rotation,scale)
    before,after = np.linalg.norm(baseline,axis=1),np.linalg.norm(adjusted,axis=1)
    report = dict(sessions=[w.name for w in walks], cross_matches=int(cross.sum()),
                  gps_only=statistics(before[cross&test]),aligned=statistics(after[cross&test]),
                  local_scale_range=[float(scale.min()),float(scale.max())])
    if (test&~cross).any():
        report["revisits_before"] = statistics(before[test&~cross])
        report["revisits_after"] = statistics(after[test&~cross])
    if progress is None:
        print("[Alignment]",report,flush=True)
    check_overlap(len(walks),matches,train,test,after)
    if not np.isfinite(after).all() or scale.min()<.6 or scale.max()>1.5:
        raise ValueError("Unstable multi-session fit")
    position -= position[0].copy()
    np.savez(dest/"alignment.npz",centers=position,rotation=rotation,scale=scale,
             gps_centers=initial,errors_before=before,errors_after=after,
             ids=np.concatenate([w.ids for w in walks]),counts=[len(w.ids) for w in walks])
    (dest/"alignment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if progress is not None:
        progress.update(25.0, f"세션 정합 완료 (중앙 오차 {report['aligned']['median_m']*100:.1f} cm)", force=True)
    return report


def single_cameras(walk, dest):
    """Build camera poses and metadata for single-session mesh generation."""
    poses = {j: walk.P[j].copy() for j in range(len(walk.ids))}
    frames = [(walk, int(i)) for i in walk.ids]
    scale = np.ones(len(walk.ids), dtype=np.float64)
    report = dict(sessions=[walk.name], mode="single_session")
    (dest / "alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return poses, frames, scale


def make_cameras(walks, dest):
    with np.load(dest/"alignment.npz") as data:
        pos,rot,scale = data["centers"],data["rotation"],data["scale"]
    poses = {}
    frames = []
    for w in walks:
        for j,i in enumerate(w.ids):
            k = len(frames)
            R = w.P[j,:,:3]@rot[k].T
            poses[k] = np.column_stack([R,-R@pos[k]])
            frames.append((w,i))
    return poses,frames,scale


_REMAP_CACHE = {}
_REMAP_LOCK = threading.Lock()


def raster(w,i,shape,K):
    """Rectify directly from the full image to the requested intrinsics."""
    bgr = cv2.imread(str(w.seg/"frames"/w.frames[i]["file"]))
    if bgr is None:
        raise OSError(f"Missing frame {w.name} / {i}")
    key = (w.name, w.shape, w.K.tobytes(), w.dist.tobytes(), shape, K.tobytes())
    with _REMAP_LOCK:
        cached = _REMAP_CACHE.get(key)
    if cached is None:
        mx,my = cv2.initUndistortRectifyMap(w.K,w.dist,None,K,shape[::-1],cv2.CV_32FC1)
        h,width = w.shape
        mask = (mx>=0)&(my>=0)&(mx<width-1)&(my<h-1)
        cached = (mx, my, mask)
        with _REMAP_LOCK:
            _REMAP_CACHE[key] = cached
    mx, my, mask = cached
    h,width = w.shape
    image = cv2.resize(bgr,(width,h),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.remap(image,mx,my,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB),mask


def integrate(poses, frames, scale, depths_mm=None, K_list=None, voxel=.035, max_depth_m=8.5, progress=None, load_photo=raster):
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    integration = o3d.pipelines.integration
    sdf_trunc = 3.2 * voxel
    volume = integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=sdf_trunc,
        color_type=integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
    observations = []

    def prepare_frame(k):
        w, i = frames[k]
        if depths_mm is not None and K_list is not None:
            z = depths_mm[k].astype(np.float32) * np.float32(1e-3)
            K = K_list[k]
        else:
            z = np.load(w.verified/f"{i:06d}.npy")
            with np.load(w.depths/f"{i:06d}.npz") as source:
                K = source["K"]
                if not np.allclose(source["pose"],w.P[np.searchsorted(w.ids,i)]):
                    raise ValueError("Depth map and registered camera differ")
            z = (z * scale[k]).astype(np.float32)
        image,mask = load_photo(w,i,z.shape,K)
        z[~mask] = 0.
        z[z > max_depth_m] = 0.
        return z, K, image

    n = len(frames)
    prefetch = 16
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        pending = [pool.submit(prepare_frame, k) for k in range(min(n, prefetch))]
        for k in range(n):
            z, K, image = pending[k % prefetch].result()
            if k + prefetch < n:
                pending[k % prefetch] = pool.submit(prepare_frame, k + prefetch)
            observations.append(int(np.count_nonzero(z)))
            if not observations[-1]:
                continue
            camera = o3d.camera.PinholeCameraIntrinsic(z.shape[1],z.shape[0],K[0,0],K[1,1],K[0,2],K[1,2])
            extrinsic = np.eye(4)
            extrinsic[:3] = poses[k]
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(image),o3d.geometry.Image(z),depth_scale=1.,
                depth_trunc=float(z.max())*1.01,convert_rgb_to_intensity=False)
            volume.integrate(rgbd,camera,extrinsic)
            if progress is not None:
                progress.update(45.0 + 22.0 * (k + 1) / n, f"TSDF 통합 {k + 1}/{n}")
            elif k%100==0:
                print(f"[TSDF] {k}/{n}",flush=True)
    if progress is not None:
        progress.update(68.0, "메시 추출 및 정리", force=True)
    mesh = volume.extract_triangle_mesh()
    del volume
    if progress is None:
        print("[TSDF] raw faces",len(mesh.triangles),flush=True)
    if not mesh.has_triangles():
        raise ValueError("No surfaces were reconstructed")
    labels,sizes,_ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)]<20)
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=1,filter_scope=o3d.geometry.FilterScope.Vertex)
    mesh.compute_vertex_normals()
    cloud = o3d.geometry.PointCloud()
    cloud.points,cloud.colors,cloud.normals = mesh.vertices,mesh.vertex_colors,mesh.vertex_normals
    report = dict(voxel_size_m=voxel,sdf_trunc_m=sdf_trunc,depth_sampling_stride=1,max_depth_m=max_depth_m,
                  frames=len(frames),surface_points=len(cloud.points),
                  triangles=len(mesh.triangles),raw_triangles=len(mesh.triangles),
                  depth_pixels=int(sum(observations)))
    return mesh, cloud, report


def filter_components(mesh, cloud, geometry, poses, frames, scale, views, depths_mm=None, K_list=None):
    """Keep the main surface plus disconnected components backed by multi-view depth evidence."""
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    from scipy.spatial import cKDTree
    labels, counts, areas = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    areas = np.asarray(areas, dtype=np.float64)
    if not len(areas) or areas.max() <= 0:
        raise ValueError("연결된 표면을 찾을 수 없습니다.")
    main = int(np.argmax(areas))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    centers = np.array([-poses[k][:, :3].T @ poses[k][:, 3] for k in range(len(frames))], dtype=np.float64)
    main_tree = cKDTree(vertices[np.unique(faces[labels == main])])
    cam_xy_tree = cKDTree(centers[:, :2])

    keep_comp = np.zeros(len(areas), dtype=bool)
    keep_comp[main] = True

    order = np.argsort(labels, kind="stable")
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]

    sample_pts = []
    sample_owner = []
    comp_gap = {}
    for c in range(len(areas)):
        if c == main or counts[c] == 0:
            continue
        f_idx = order[starts[c]:ends[c]]
        area = areas[c]
        comp_verts = vertices[np.unique(faces[f_idx])]
        gap_to_main = float(main_tree.query(comp_verts)[0].min())
        cam_xy_dist = float(cam_xy_tree.query(comp_verts[:, :2])[0].min())
        if area < 0.03 and not (gap_to_main <= 0.12 and area >= 0.008):
            continue
        if gap_to_main > 1.2 and cam_xy_dist > 4.0:
            continue
        pick = f_idx[np.linspace(0, len(f_idx) - 1, min(len(f_idx), 64), dtype=int)]
        sample_pts.append(vertices[faces[pick]].mean(axis=1))
        sample_owner.append(np.full(len(pick), c, dtype=int))
        comp_gap[c] = gap_to_main

    if sample_pts:
        pts = np.vstack(sample_pts)
        owner = np.concatenate(sample_owner)
        agree = np.zeros(len(pts), dtype=np.int32)
        free = np.zeros(len(pts), dtype=np.int32)
        for k in views:
            w, i = frames[k]
            if depths_mm is not None and K_list is not None:
                depth = depths_mm[k]
                K = K_list[k]
            else:
                depth = np.load(w.verified / f"{i:06d}.npy", mmap_mode="r")
                with np.load(w.depths / f"{i:06d}.npz") as source:
                    K = source["K"]
            R, t = poses[k][:, :3], poses[k][:, 3]
            local = pts @ R.T + t
            z = local[:, 2]
            ids = np.flatnonzero((z > 0.25) & (z < 10.0))
            if not len(ids):
                continue
            uv = local[ids] @ K.T
            u, v = np.rint(uv[:, :2] / uv[:, 2:3]).astype(int).T
            inside = (u >= 2) & (v >= 2) & (u < depth.shape[1] - 2) & (v < depth.shape[0] - 2)
            ids, u, v = ids[inside], u[inside], v[inside]
            if not len(ids):
                continue
            obs = depth[v, u].astype(np.float32) * np.float32(1e-3) if depths_mm is not None else depth[v, u] * scale[k]
            zz = z[ids]
            tol = 0.06 + 0.045 * zz
            agree[ids[(obs > 0.0) & (np.abs(obs - zz) <= tol)]] += 1
            free[ids[obs > zz + tol]] += 1
        for c, gap_to_main in comp_gap.items():
            m = owner == c
            ag, fr = agree[m], free[m]
            free_veto_frac = ((fr >= 2) & (fr > ag)).mean()
            support_frac = (ag >= 2).mean()
            near_support_frac = (ag >= 1).mean()
            if free_veto_frac < 0.40 and (
                support_frac >= 0.35 or (areas[c] >= 0.20 and gap_to_main <= 0.60 and near_support_frac >= 0.45)
            ):
                keep_comp[c] = True

    keep = keep_comp[labels]
    # Query before removing triangles. Otherwise isolated samples could be
    # reassigned to an unrelated nearby wall or stair after their mesh vanished.
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    points = np.asarray(cloud.points)
    selected = np.zeros(len(points), bool)
    max_dist = 1.5 * geometry["voxel_size_m"]
    for start in range(0,len(points),131072):
        xyz = points[start:start+131072].astype(np.float32)
        hit = scene.compute_closest_points(o3d.core.Tensor(xyz))
        distance = np.linalg.norm(hit["points"].numpy()-xyz,axis=1)
        selected[start:start+len(xyz)] = (keep[hit["primitive_ids"].numpy()]
                                         & (distance <= max_dist))
    if not selected.any():
        raise ValueError("남은 표면에 해당하는 점이 없습니다.")
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    result = cloud.select_by_index(np.flatnonzero(selected).tolist())
    kept_area = float(areas[keep_comp].sum())
    total_area = float(areas.sum())
    stats = dict(mode="evidence_based", kept_components=int(keep_comp.sum()),
                 removed_components=int((~keep_comp).sum()), removed_faces=int((~keep).sum()),
                 removed_points=int((~selected).sum()),
                 retained_area_fraction=kept_area / total_area if total_area > 0 else 1.0,
                 kept_original_faces=int(keep.sum()), kept_added_faces=0)
    geometry["connectivity"] = stats
    print(f"[연결성] 유지 {stats['kept_components']:,}개 / 제거 {stats['removed_components']:,}개 "
          f"(면적 보존 {100.0 * stats['retained_area_fraction']:.1f}%, 삼각형 {len(mesh.triangles):,}개)", flush=True)
    return result


def boundary_stats(mesh):
    """Count open boundary edges and connected boundary loops on the final mesh."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    faces = np.asarray(mesh.triangles)
    n_verts = len(mesh.vertices)
    if not len(faces) or not n_verts:
        return dict(boundary_edges=0, boundary_loops=0)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    keys = edges.min(1).astype(np.int64) * n_verts + edges.max(1)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    be = edges[cnt[inv] == 1]
    if not len(be):
        return dict(boundary_edges=0, boundary_loops=0)
    bv, bidx = np.unique(be, return_inverse=True)
    bidx = bidx.reshape(-1, 2)
    n_loops, _ = connected_components(
        coo_matrix((np.ones(len(be)), bidx.T), shape=(len(bv), len(bv))), directed=False
    )
    return dict(boundary_edges=int(len(be)), boundary_loops=int(n_loops))


def texture_views(poses, frames, limit=240):
    """Select keyframes per session, including views during in-place turns."""
    runs = {}
    for k,(walk,_) in enumerate(frames):
        runs.setdefault(walk,[]).append(k)
    views = []
    for run in runs.values():
        chosen = []
        for k in run:
            R,t = poses[k][:,:3],poses[k][:,3]
            center = -R.T@t
            if (not chosen or k==run[-1] or np.linalg.norm(center-last)>=1.05 or
                    R[2]@axis<np.cos(np.deg2rad(18))):
                chosen.append(k)
                last,axis = center,R[2]
        count = min(len(chosen),max(2,limit//len(runs)))
        views.extend(chosen[j] for j in np.linspace(0,len(chosen)-1,count,dtype=int))
    return views


def finish_merge(walks, dest, poses, frames, scale, mesh, cloud, geometry, options, depths_mm=None, K_list=None, progress=None, load_photo=raster, signature=None):
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    from mesh.texture import save_textured_mesh
    eval_views = texture_views(poses, frames, 240)
    if options.get("remove_disconnected", False):
        if progress is not None:
            progress.update(71.0, "근거 기반 조각 필터링", force=True)
        cloud = filter_components(
            mesh, cloud, geometry, poses, frames, scale, eval_views, depths_mm=depths_mm, K_list=K_list
        )
    if len(mesh.triangles) > 1600000:
        if progress is not None:
            progress.update(75.0, "메시 단순화", force=True)
        mesh = mesh.simplify_quadric_decimation(1600000, boundary_weight=4.)
        mesh.compute_vertex_normals()
        if "connectivity" in geometry:
            geometry["connectivity"]["kept_original_faces"] = int(len(mesh.triangles))
    completion = options.get("surface_completion", {})
    if completion.get("enabled", False):
        if progress is not None:
            progress.update(77.0, "표면 보완", force=True)
        from mesh.surface_completion import complete_surface
        geometry["surface_completion"] = complete_surface(
            mesh, completion, poses, frames, scale, eval_views, load_photo,
            depths_mm=depths_mm, K_list=K_list,
        )
        if "connectivity" in geometry:
            geometry["connectivity"]["kept_added_faces"] = int(geometry["surface_completion"]["added_faces"])
    post_opts = options.get("post_refine", {})
    if post_opts.get("enabled", True):
        from mesh.post_refine import refine_mesh
        geometry["post_refine"] = refine_mesh(
            mesh, poses=poses, frames=frames, scale=scale, views=eval_views,
            depths_mm=depths_mm, K_list=K_list, dest=dest, options=post_opts, progress=progress,
        )
        cloud = o3d.geometry.PointCloud()
        cloud.points = mesh.vertices
        cloud.colors = mesh.vertex_colors
        cloud.normals = mesh.vertex_normals
    geometry["boundary"] = boundary_stats(mesh)
    geometry["surface_points"] = len(cloud.points)
    if not o3d.io.write_point_cloud(str(dest/"surface_points.ply"),cloud):
        raise OSError("Unable to write surface cloud")
    if not o3d.io.write_triangle_mesh(str(dest/"surface.ply"),mesh):
        raise OSError("Unable to write merged surface")
    geometry["triangles"] = len(mesh.triangles)
    (dest/"geometry.json").write_text(json.dumps(geometry,indent=2),encoding="utf-8")
    if progress is None:
        print("[Mesh]",geometry,flush=True)
    target = walks[0]
    def load(k):
        walk,i = frames[k]
        return load_photo(walk,i,target.shape,target.K)
    views = eval_views
    chosen_set = set(views)
    rest = [k for k in range(len(frames)) if k not in chosen_set]
    extra_views = [rest[j] for j in np.linspace(0, len(rest) - 1, min(240, len(rest)), dtype=int)] if rest else []
    if progress is not None:
        progress.update(80.0, f"텍스처 매핑 ({len(views)}시점)", force=True)
    else:
        print(f"[Texture] {len(views)} views",flush=True)
    textured_faces, total_faces = save_textured_mesh(
        mesh, poses, target.K, views, load, dest/"surface_textured.glb", z_up=True, progress=progress,
        extra_views=extra_views,
    )
    report = dict(status="complete", units="m", ply_up="Z", glb_up="Y",
                  alignment=json.loads((dest/"alignment.json").read_text(encoding="utf-8")),
                  geometry=geometry,
                  texture_views={k:[frames[k][0].name,int(frames[k][1])] for k in views})
    report["mesh_signature"] = signature
    report["file_sizes"] = {name: (dest/name).stat().st_size
                            for name in ("surface.ply", "surface_points.ply", "surface_textured.glb")}
    (dest/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if progress is not None:
        tex_pct = 100.0 * textured_faces / max(total_faces, 1)
        progress.done(f"삼각형 {len(mesh.triangles):,}면 | 텍스처 {tex_pct:.1f}% -> {dest}")
    else:
        print(f"[Complete] {dest}",flush=True)


def mesh_signature(walks, options):
    """Fingerprint the inputs used by meshing, including individual depth files."""
    import hashlib
    from pathlib import Path
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in [Path(__file__), root / "camera_registration/multisession.py",
                 root / "pointcloud/metric_scene.py", *sorted((root / "mesh").glob("*.py"))]:
        digest.update(path.read_bytes())
    digest.update(json.dumps(options, sort_keys=True).encode())
    for w in walks:
        digest.update(w.name.encode())
        digest.update((w.output / "pointcloud/depth_cache/manifest.json").read_bytes())
        for i in w.ids:
            for p in (w.depths / f"{i:06d}.npz", w.depths / f"{i:06d}_normal.npy",
                      w.verified / f"{i:06d}.npy", w.seg / "frames" / w.frames[i]["file"]):
                stat = p.stat()
                digest.update(f"{stat.st_size},{stat.st_mtime_ns}|".encode())
    return digest.hexdigest()


def main():
    from mesh.depth_recovery import prepare_merged_depths
    cfg, output = settings()
    names = session_names(cfg)
    prog = StageProgress("mesh")
    walks = []
    if names:
        require_gps = len(names) >= 2
        for name in names:
            walks.append(Walk(name, walks[0].origin if walks else None, require_gps=require_gps))
        dest = merged_root(cfg)/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        options = cfg["multi_session"]
    else:
        walks.append(Walk(output.name, require_gps=False))
        dest = output / "mesh" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        options = {
            "remove_disconnected": True,
            "surface_completion": {"enabled": True, "grid_m": 0.035, "max_span_m": 2.6},
            **cfg.get("multi_session", {}),
        }
    signature = mesh_signature(walks, options)
    if options.get("reuse_existing", True) and options.get("reuse_mesh", True):
        for marker in sorted(dest.parent.glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                record = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if record.get("alignment", {}).get("sessions") != [w.name for w in walks]:
                continue
            files = [marker.parent / f for f in ("surface.ply", "surface_points.ply", "surface_textured.glb")]
            if (record.get("status") == "complete" and record.get("mesh_signature") == signature
                    and all(p.is_file() and p.stat().st_size == record.get("file_sizes", {}).get(p.name)
                            for p in files)):
                prog.done(f"동일한 메시·점군 재사용 -> {marker.parent}")
                return
            break
    dest.mkdir(parents=True)
    if len(walks) >= 2:
        prog.update(0.0, f"세션 {len(walks)}개 정합 -> {dest.name}", force=True)
        align(walks, dest, progress=prog)
        poses, frames, scale = make_cameras(walks, dest)
    else:
        prog.update(5.0, f"단일 세션 {walks[0].name} -> {dest.name}", force=True)
        poses, frames, scale = single_cameras(walks[0], dest)
    # Reuse rectified views from depth recovery in TSDF and texture mapping.
    # Bound memory even for long drives. Camera maps are shared and read-only.
    from functools import lru_cache
    max_pixels = max(w.shape[0] * w.shape[1] for w in walks)
    capacity = min(len(frames), (2048 * 1024**2) // (3 * max_pixels))

    @lru_cache(maxsize=capacity)
    def photo(w, i, shape, intrinsics):
        return raster(w, i, shape, np.frombuffer(intrinsics, dtype=np.float64).reshape(3, 3))

    def load_photo(w, i, shape, K):
        return photo(w, i, tuple(shape), np.asarray(K, dtype=np.float64).tobytes())

    depths_mm, K_list, recovery_stats = prepare_merged_depths(
        poses, frames, scale, raster=load_photo, progress=prog)
    voxel = 0.028 if depths_mm and max(depths_mm[0].shape) >= 960 else 0.035
    mesh, cloud, geometry = integrate(
        poses, frames, scale, depths_mm=depths_mm, K_list=K_list, voxel=voxel, progress=prog, load_photo=load_photo
    )
    geometry["depth_recovery"] = recovery_stats
    finish_merge(
        walks, dest, poses, frames, scale, mesh, cloud, geometry, options,
        depths_mm=depths_mm, K_list=K_list, progress=prog, load_photo=load_photo, signature=signature,
    )


if __name__=="__main__":
    main()
