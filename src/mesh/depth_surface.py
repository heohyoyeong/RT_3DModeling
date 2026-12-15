"""RGB-D integration using Open3D's scalable TSDF and registered GoMVS views."""
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from stereo_detail import pair_depth, partners


def raster_depth(xyz, pose, camera, shape):
    """Nearest projected sample on a camera raster, in camera-Z units."""
    h,w = shape
    depth = np.full(shape, np.inf, np.float32)
    for start in range(0, len(xyz), 200000):
        local = xyz[start:start+200000] @ pose[:, :3].T + pose[:, 3]
        local = local[np.isfinite(local).all(axis=1) & (local[:,2]>0)]
        uv = local @ camera.T
        uv = uv[:,:2] / local[:,2:]
        inside = (uv[:,0]>=0) & (uv[:,0]<=w-1) & (uv[:,1]>=0) & (uv[:,1]<=h-1)
        x,y = np.rint(uv[inside]).astype(int).T
        np.minimum.at(depth,(y,x),local[inside,2])
    depth[~np.isfinite(depth)] = 0
    return depth


def source_rows(fusion, frames, count):
    path = fusion / "sam2_fusion" / "point_regions.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        origins = data["frame"]
    if origins.shape != (count,) or not np.isin(origins, frames).all():
        raise ValueError("점군과 관측 시점 기록이 일치하지 않습니다.")
    # Read each source's final point set without scanning the whole cloud per frame.
    order = np.argsort(origins, kind="stable")
    ids, starts = np.unique(origins[order], return_index=True)
    return dict(zip(ids, np.split(order, starts[1:])))


def supported_detail(base, left, right, mask, camera, pose, tree, ground=None):
    # Keep measured depths after fusion. Extra samples require two independent
    # stereo baselines and proximity to the retained 3D surface.
    agree = (abs(left-right) <= .018*np.minimum(left,right))
    y,x = np.nonzero(mask & (base==0) & (left>0) & (right>0) & agree)
    z = (left[y,x] + right[y,x])*.5
    if not len(z):
        return 0
    rays = np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(camera).T
    world = (rays*z[:,None] - pose[:,3]) @ pose[:,:3]
    radius = 6*z / np.sqrt(camera[0,0]*camera[1,1])
    distance = tree.query(world, distance_upper_bound=float(radius.max()),workers=4)[0]
    use = distance <= radius
    if ground:
        use &= abs(world @ ground["normal"] - ground["offset"]) > ground["tolerance"]
    base[y[use],x[use]] = z[use]
    return int(use.sum())


def build_mesh(cloud, cache, record, poses, camera, shape, load):
    """Fuse depth measurements at the resolution of the registered photographs."""
    frames = record["anchors"]
    depth_dir = cache / record.get("depth_workspace", record["workspace"])
    fusion = cache / record["workspace"]
    xyz = np.asarray(cloud.points)
    verified = record.get("verified_depths")
    rows = None if verified else source_rows(fusion, frames, len(xyz))
    tree = None if verified else cKDTree(xyz)
    training = sorted(set(poses) - set(record.get("held_out", [])))
    h,w = shape
    focal = np.sqrt(camera[0,0]*camera[1,1])
    # COLMAP coordinates have no guaranteed metric scale. Estimate a pixel's
    # footprint from actual visible depths; no fixed metre-sized voxel.
    footprints = []
    for frame in frames:
        with np.load(depth_dir / f"{frame:06d}.npz") as data:
            z = data["depth"][::8,::8]
            valid = z[np.isfinite(z) & (z>0)]
            if valid.size:
                footprints.append(np.median(valid)/focal)
    if not footprints:
        raise ValueError("유효한 깊이 관측이 없습니다.")
    voxel = 1.5 * float(np.median(footprints))
    if verified:
        # GPS-scaled walking captures include surfaces several metres away.
        voxel = float(np.clip(3.5*np.median(footprints), .028, .045))
    truncation = (3.5 if verified else 2.5)*voxel
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=truncation,
                color_type=integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=2 if verified else 1)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w,h,camera[0,0],camera[1,1],camera[0,2],camera[1,2])
    counts = {}
    for frame in frames:
        pose = poses[frame]
        with np.load(depth_dir / f"{frame:06d}.npz") as data:
            depth, kc = data["depth"], data["K"]
            if not np.allclose(data["pose"],pose):
                raise ValueError(f"카메라 정합과 깊이 좌표 불일치: {frame}")
            passed = data["photo_pass"].astype(bool)
        rgb,mask = load(frame)
        if verified:
            low = np.load(fusion / verified / f"{frame:06d}.npy")
            if low.shape != depth.shape:
                raise ValueError(f"Depth resolution mismatch at frame {frame}")
        elif rows is not None:
            selected = rows.get(frame, np.empty(0,np.int64))
            low = raster_depth(xyz[selected],pose,kc,depth.shape)
        else:
            # Legacy and ROI clouds may have been cropped after fusion; use
            # only surviving vertices that this camera actually measured.
            low = raster_depth(xyz,pose,kc,depth.shape)
            low[~passed | ~(np.abs(low-depth)<=.018*depth)] = 0
        base = cv2.warpPerspective(low,camera @ np.linalg.inv(kc),(w,h),flags=cv2.INTER_NEAREST)
        base[~mask] = 0
        valid = depth[np.isfinite(depth) & (depth>0)]
        n_base = int(np.count_nonzero(base))
        added = 0
        other = []
        if len(valid) and not verified:
            near, median = np.percentile(valid,[1,50])
            other = partners(frame,poses,training,camera,(w,h),median)
            if other:
                a,b = [pair_depth((rgb,mask),load(j),camera,pose,poses[j],near*.8) for j in other]
                added = supported_detail(base,a,b,mask,camera,pose,tree,record.get("ground_plane"))
        counts[frame] = dict(base_pixels=n_base,stereo_pixels=added,source_frames=other)
        if not np.any(base):
            continue
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(base)),
            depth_scale=1.,depth_trunc=float(base.max())*1.01,convert_rgb_to_intensity=False)
        extrinsic = np.eye(4)
        extrinsic[:3] = pose
        volume.integrate(rgbd,intrinsic,extrinsic)
        print(f"[깊이 메시] frame {frame}: 기존 {n_base:,}, 스테레오 추가 {added:,}",flush=True)
    mesh = volume.extract_triangle_mesh()
    del volume, tree
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError("깊이맵을 통합한 표면이 비어 있습니다.")
    # Texture selection allocates per-face/per-view buffers. Simplify by
    # collapsing existing edges, retaining boundaries such as narrow strips.
    extracted = len(mesh.triangles)
    if verified:
        labels, sizes, _ = mesh.cluster_connected_triangles()
        mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < 80)
        mesh.remove_unreferenced_vertices()
        mesh = mesh.filter_smooth_taubin(number_of_iterations=3,filter_scope=o3d.geometry.FilterScope.Vertex)
    retained = len(mesh.triangles)
    if retained > 1200000:
        mesh = mesh.simplify_quadric_decimation(1200000, boundary_weight=4.)
    mesh.compute_vertex_normals()
    return mesh, dict(voxel_size=voxel,truncation=truncation,extracted_faces=extracted,views=counts)
