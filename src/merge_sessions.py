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


def raster(w,i,shape,K):
    """Rectify directly from the full image to the requested intrinsics."""
    bgr = cv2.imread(str(w.seg/"frames"/w.frames[i]["file"]))
    if bgr is None:
        raise OSError(f"Missing frame {w.name} / {i}")
    mx,my = cv2.initUndistortRectifyMap(w.K,w.dist,None,K,shape[::-1],cv2.CV_32FC1)
    h,width = w.shape
    mask = (mx>=0)&(my>=0)&(mx<width-1)&(my<h-1)
    image = cv2.resize(bgr,(width,h),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.remap(image,mx,my,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB),mask


def integrate(poses, frames, scale, voxel=.04):
    import open3d as o3d
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=3.5*voxel,
        color_type=integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=2)
    observations = []
    for k,(w,i) in enumerate(frames):
        z = np.load(w.verified/f"{i:06d}.npy")
        with np.load(w.depths/f"{i:06d}.npz") as source:
            K = source["K"]
            if not np.allclose(source["pose"],w.P[np.searchsorted(w.ids,i)]):
                raise ValueError("Depth map and registered camera differ")
        image,mask = raster(w,i,z.shape,K)
        z[~mask] = 0.
        z *= scale[k]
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
        if k%100==0:
            print(f"[TSDF] {k}/{len(frames)}",flush=True)
    mesh = volume.extract_triangle_mesh()
    del volume
    print("[TSDF] raw faces",len(mesh.triangles),flush=True)
    if not mesh.has_triangles():
        raise ValueError("No surfaces were reconstructed")
    labels,sizes,_ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)]<70)
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3,filter_scope=o3d.geometry.FilterScope.Vertex)
    mesh.compute_vertex_normals()
    cloud = o3d.geometry.PointCloud()
    cloud.points,cloud.colors,cloud.normals = mesh.vertices,mesh.vertex_colors,mesh.vertex_normals
    if len(mesh.triangles)>1400000:
        mesh = mesh.simplify_quadric_decimation(1400000,boundary_weight=4.)
    mesh.compute_vertex_normals()
    report = dict(voxel_size_m=voxel,frames=len(frames),surface_points=len(cloud.points),
                  triangles=len(mesh.triangles),depth_pixels=int(sum(observations)))
    return mesh, cloud, report


def keep_main_surface(mesh, cloud, geometry):
    """Keep the largest edge-connected surface and its dense pre-decimation samples."""
    import open3d as o3d
    labels, _, areas = mesh.cluster_connected_triangles()
    if not len(areas) or max(areas)<=0:
        raise ValueError("연결된 표면을 찾을 수 없습니다.")
    main = int(np.argmax(areas))
    keep = np.asarray(labels) == main
    original = geometry.get("surface_completion", {}).get("original_faces", len(keep))

    # Query before removing triangles. Otherwise isolated samples could be
    # reassigned to an unrelated nearby wall or stair after their mesh vanished.
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    points = np.asarray(cloud.points)
    selected = np.zeros(len(points), bool)
    for start in range(0,len(points),131072):
        xyz = points[start:start+131072].astype(np.float32)
        hit = scene.compute_closest_points(o3d.core.Tensor(xyz))
        distance = np.linalg.norm(hit["points"].numpy()-xyz,axis=1)
        selected[start:start+len(xyz)] = (keep[hit["primitive_ids"].numpy()]
                                         & (distance <= geometry["voxel_size_m"]))
    if not selected.any():
        raise ValueError("남은 표면에 해당하는 점이 없습니다.")
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    result = cloud.select_by_index(np.flatnonzero(selected).tolist())
    stats = dict(removed_components=len(areas)-1, removed_faces=int((~keep).sum()),
                 removed_points=int((~selected).sum()), retained_area_fraction=areas[main]/sum(areas),
                 kept_original_faces=int(keep[:original].sum()), kept_added_faces=int(keep[original:].sum()))
    geometry["connectivity"] = stats
    print(f"[연결성] 분리된 조각 {stats['removed_components']:,}개 제거 / "
          f"남은 삼각형 {len(mesh.triangles):,}개", flush=True)
    return result


def texture_views(poses, frames, limit=180):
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
            if (not chosen or k==run[-1] or np.linalg.norm(center-last)>=1.35 or
                    R[2]@axis<np.cos(np.deg2rad(21))):
                chosen.append(k)
                last,axis = center,R[2]
        count = min(len(chosen),max(2,limit//len(runs)))
        views.extend(chosen[j] for j in np.linspace(0,len(chosen)-1,count,dtype=int))
    return views


def finish_merge(walks, dest, poses, frames, scale, mesh, cloud, geometry, options):
    import open3d as o3d
    from mesh.texture import save_textured_mesh
    completion = options.get("surface_completion", {})
    if completion.get("enabled", False):
        from mesh.surface_completion import complete_surface
        geometry["surface_completion"] = complete_surface(
            mesh, completion, poses, frames, scale, texture_views(poses,frames,240), raster)
    if options.get("remove_disconnected", False):
        cloud = keep_main_surface(mesh,cloud,geometry)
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
    views = texture_views(poses,frames)
    print(f"[Texture] {len(views)} views",flush=True)
    save_textured_mesh(mesh,poses,target.K,views,load,dest/"surface_textured.glb",z_up=True)
    report = dict(status="complete", units="m", ply_up="Z", glb_up="Y",
                  alignment=json.loads((dest/"alignment.json").read_text(encoding="utf-8")),
                  geometry=geometry,
                  texture_views={k:[frames[k][0].name,int(frames[k][1])] for k in views})
    (dest/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"[Complete] {dest}",flush=True)


def main():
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
    mesh, cloud, geometry = integrate(poses,frames,scale)
    finish_merge(walks,dest,poses,frames,scale,mesh,cloud,geometry,cfg["multi_session"])


if __name__=="__main__":
    main()
