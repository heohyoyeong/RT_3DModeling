"""Combine processed Android sessions in a separate output/merged directory."""
from datetime import datetime
import json

import cv2
import numpy as np

from common.data_io import merged_root, session_names, settings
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


def align(walks, dest):
    matches = discover(walks)
    train,test = split_tracks(matches)
    cross = matches[:,0]!=matches[:,1]
    np.savez(dest/"ties.npz",matches=matches,train=train,test=test)
    if (train&cross).sum()<30 or (test&cross).sum()<10:
        raise ValueError("Too few independent visual correspondences to merge")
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
    print("[Alignment]",report,flush=True)
    check_overlap(len(walks),matches,train,test,after)
    if not np.isfinite(after).all() or scale.min()<.6 or scale.max()>1.5:
        raise ValueError("Unstable multi-session fit")
    position -= position[0].copy()
    np.savez(dest/"alignment.npz",centers=position,rotation=rotation,scale=scale,
             gps_centers=initial,errors_before=before,errors_after=after,
             ids=np.concatenate([w.ids for w in walks]),counts=[len(w.ids) for w in walks])
    (dest/"alignment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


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


def raster(w,i,shape,K):
    """Rectify directly from the full image to the requested intrinsics."""
    bgr = cv2.imread(str(w.seg/"frames"/w.frames[i]["file"]))
    if bgr is None:
        raise OSError(f"Missing frame {w.name} / {i}")
    key = (w.name, w.shape, w.K.tobytes(), w.dist.tobytes(), shape, K.tobytes())
    cached = _REMAP_CACHE.get(key)
    if cached is None:
        mx,my = cv2.initUndistortRectifyMap(w.K,w.dist,None,K,shape[::-1],cv2.CV_32FC1)
        h,width = w.shape
        mask = (mx>=0)&(my>=0)&(mx<width-1)&(my<h-1)
        cached = (mx, my, mask)
        _REMAP_CACHE[key] = cached
    mx, my, mask = cached
    h,width = w.shape
    image = cv2.resize(bgr,(width,h),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.remap(image,mx,my,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB),mask


def integrate(poses, frames, scale, depths_mm=None, K_list=None, voxel=.035, max_depth_m=9.0):
    import open3d as o3d
    integration = o3d.pipelines.integration
    sdf_trunc = 5.0 * voxel
    volume = integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=sdf_trunc,
        color_type=integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
    observations = []
    for k,(w,i) in enumerate(frames):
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
        image,mask = raster(w,i,z.shape,K)
        z[~mask] = 0.
        z[z > max_depth_m] = 0.
        observations.append(int(np.count_nonzero(z)))
        if not observations[-1]:
            continue
        camera = o3d.camera.PinholeCameraIntrinsic(z.shape[1],z.shape[0],K[0,0],K[1,1],K[0,2],K[1,2])
        extrinsic = np.eye(4)
        extrinsic[:3] = poses[k]
        img_o3d = o3d.geometry.Image(image)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            img_o3d,o3d.geometry.Image(z),depth_scale=1.,
            depth_trunc=float(z.max())*1.01,convert_rgb_to_intensity=False)
        volume.integrate(rgbd,camera,extrinsic)
        # Double-weight close observations (<= 4 m) so noisy far rays do not carve nearby structures.
        near_mask = (z > 0.0) & (z <= 4.0)
        if near_mask.any():
            z_near = np.where(near_mask, z, np.float32(0.0))
            rgbd_near = o3d.geometry.RGBDImage.create_from_color_and_depth(
                img_o3d,o3d.geometry.Image(z_near),depth_scale=1.,
                depth_trunc=4.05,convert_rgb_to_intensity=False)
            volume.integrate(rgbd_near,camera,extrinsic)
        if k%100==0:
            print(f"[TSDF] {k}/{len(frames)}",flush=True)
    mesh = volume.extract_triangle_mesh()
    del volume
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


def finish_merge(walks, dest, poses, frames, scale, mesh, cloud, geometry, options, depths_mm=None, K_list=None):
    import open3d as o3d
    from mesh.texture import save_textured_mesh
    eval_views = texture_views(poses, frames, 240)
    if options.get("remove_disconnected", False):
        cloud = filter_components(
            mesh, cloud, geometry, poses, frames, scale, eval_views, depths_mm=depths_mm, K_list=K_list
        )
    if len(mesh.triangles) > 1600000:
        mesh = mesh.simplify_quadric_decimation(1600000, boundary_weight=4.)
        mesh.compute_vertex_normals()
        if "connectivity" in geometry:
            geometry["connectivity"]["kept_original_faces"] = int(len(mesh.triangles))
    completion = options.get("surface_completion", {})
    if completion.get("enabled", False):
        from mesh.surface_completion import complete_surface
        geometry["surface_completion"] = complete_surface(
            mesh, completion, poses, frames, scale, eval_views, raster,
            depths_mm=depths_mm, K_list=K_list,
        )
        if "connectivity" in geometry:
            geometry["connectivity"]["kept_added_faces"] = int(geometry["surface_completion"]["added_faces"])
    geometry["boundary"] = boundary_stats(mesh)
    geometry["surface_points"] = len(cloud.points)
    if not o3d.io.write_point_cloud(str(dest/"surface_points.ply"),cloud):
        raise OSError("Unable to write surface cloud")
    if not o3d.io.write_triangle_mesh(str(dest/"surface.ply"),mesh):
        raise OSError("Unable to write merged surface")
    geometry["triangles"] = len(mesh.triangles)
    (dest/"geometry.json").write_text(json.dumps(geometry,indent=2),encoding="utf-8")
    print("[Mesh]",geometry,flush=True)
    target = walks[0]
    def load(k):
        walk,i = frames[k]
        return raster(walk,i,target.shape,target.K)
    views = eval_views
    print(f"[Texture] {len(views)} views",flush=True)
    save_textured_mesh(mesh,poses,target.K,views,load,dest/"surface_textured.glb",z_up=True)
    report = dict(status="complete", units="m", ply_up="Z", glb_up="Y",
                  alignment=json.loads((dest/"alignment.json").read_text(encoding="utf-8")),
                  geometry=geometry,
                  texture_views={k:[frames[k][0].name,int(frames[k][1])] for k in views})
    (dest/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"[Complete] {dest}",flush=True)


def main():
    from mesh.depth_recovery import prepare_merged_depths
    cfg, _ = settings()
    names = session_names(cfg)
    if not names:
        raise ValueError("config.json에서 multi_session.enabled를 켜세요.")
    walks = []
    for name in names:
        walks.append(Walk(name,walks[0].origin if walks else None))
    dest = merged_root(cfg)/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    print(f"[Output] {dest}",flush=True)
    align(walks,dest)
    poses,frames,scale = make_cameras(walks,dest)
    depths_mm, K_list, recovery_stats = prepare_merged_depths(poses, frames, scale)
    mesh, cloud, geometry = integrate(poses, frames, scale, depths_mm=depths_mm, K_list=K_list)
    geometry["depth_recovery"] = recovery_stats
    finish_merge(
        walks, dest, poses, frames, scale, mesh, cloud, geometry, cfg["multi_session"],
        depths_mm=depths_mm, K_list=K_list,
    )


if __name__=="__main__":
    main()
