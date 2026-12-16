"""Metric, gravity-aligned walking captures with changing visibility between views."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np
import open3d as o3d
import torch
from torch.nn.functional import grid_sample

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

_VOXEL_OFFSET = 1 << 20
_VOXEL_MASK21 = (1 << 21) - 1


class _VoxelAccumulator:
    """Streaming GPU voxel-grid downsampler storing intra-voxel offsets in float32."""

    def __init__(self, voxel=0.018, device=torch.device("cpu")):
        self.voxel = float(voxel)
        self.device = device
        self.keys = None
        self.off = None
        self.rgb = None
        self.nrm = None
        self.cnt = None

    @staticmethod
    def _reduce(keys, off, rgb, nrm, cnt=None):
        u_keys, inv = torch.unique(keys, return_inverse=True)
        m = len(u_keys)
        u_off = torch.zeros((m, 3), device=keys.device, dtype=torch.float32)
        u_rgb = torch.zeros((m, 3), device=keys.device, dtype=torch.float32)
        u_nrm = torch.zeros((m, 3), device=keys.device, dtype=torch.float32)
        u_off.index_add_(0, inv, off)
        u_rgb.index_add_(0, inv, rgb)
        u_nrm.index_add_(0, inv, nrm)
        if cnt is None:
            u_cnt = torch.bincount(inv, minlength=m).to(torch.int64)
        else:
            u_cnt = torch.zeros(m, device=keys.device, dtype=torch.int64)
            u_cnt.index_add_(0, inv, cnt)
        return u_keys, u_off, u_rgb, u_nrm, u_cnt

    def add(self, pts_np, rgb_np, nrm_np):
        if not len(pts_np):
            return
        pts = torch.as_tensor(pts_np, device=self.device, dtype=torch.float32)
        rgb = torch.as_tensor(rgb_np, device=self.device, dtype=torch.float32)
        nrm = torch.as_tensor(nrm_np, device=self.device, dtype=torch.float32)
        ijk = torch.floor(pts / self.voxel).to(torch.int64)
        off = pts - ijk.to(torch.float32) * self.voxel
        ix, iy, iz = (ijk + _VOXEL_OFFSET).clamp(0, _VOXEL_MASK21).unbind(1)
        b_keys = (ix << 42) | (iy << 21) | iz
        u_keys, u_off, u_rgb, u_nrm, u_cnt = self._reduce(b_keys, off, rgb, nrm)
        if self.keys is None:
            self.keys, self.off, self.rgb, self.nrm, self.cnt = u_keys, u_off, u_rgb, u_nrm, u_cnt
        else:
            self.keys, self.off, self.rgb, self.nrm, self.cnt = self._reduce(
                torch.cat([self.keys, u_keys]),
                torch.cat([self.off, u_off]),
                torch.cat([self.rgb, u_rgb]),
                torch.cat([self.nrm, u_nrm]),
                torch.cat([self.cnt, u_cnt]),
            )

    def to_point_cloud(self):
        cloud = o3d.geometry.PointCloud()
        if self.keys is None or not len(self.keys):
            return cloud
        inv_cnt = (1.0 / self.cnt.to(torch.float32)).unsqueeze(1)
        ix = ((self.keys >> 42) & _VOXEL_MASK21) - _VOXEL_OFFSET
        iy = ((self.keys >> 21) & _VOXEL_MASK21) - _VOXEL_OFFSET
        iz = (self.keys & _VOXEL_MASK21) - _VOXEL_OFFSET
        xyz = torch.stack([ix, iy, iz], dim=1).to(torch.float32) * self.voxel + self.off * inv_cnt
        rgb = (self.rgb * inv_cnt).clamp_(0.0, 1.0)
        nrm = self.nrm * inv_cnt
        nrm = nrm / torch.linalg.vector_norm(nrm, dim=1, keepdim=True).clamp_min(1e-6)
        cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(xyz.cpu().numpy(), dtype=np.float64))
        cloud.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(rgb.cpu().numpy(), dtype=np.float64))
        cloud.normals = o3d.utility.Vector3dVector(np.ascontiguousarray(nrm.cpu().numpy(), dtype=np.float64))
        return cloud


def sky_mask(rgb, K, pose, dilate_px=1):
    """Identify bright cool/neutral sky pixels above or near the gravity horizon."""
    h, w = rgb.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    dirs = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(K).astype(np.float32).T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True).clip(min=1e-6)
    wray_z = dirs @ pose[:, :3][:, 2].astype(np.float32)
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    vmax = np.maximum(np.maximum(r, g), b)
    vmin = np.minimum(np.minimum(r, g), b)
    sat = (vmax - vmin) / np.maximum(vmax, 1.0)
    sky = (
        (wray_z > -0.02)
        & (vmax >= 140.0)
        & (b >= r - 8.0)
        & ((sat <= 0.25) | ((b >= r + 10.0) & (b >= g - 4.0)))
    )
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        sky = cv2.dilate(sky.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return sky


def erode_depth_edges(depth, rel_thresh=0.05, abs_thresh=0.08, sky=None):
    """Strip flying silhouette bleed at steep 3x3 depth jumps and near sky fringes."""
    out = np.asarray(depth, dtype=np.float32).copy()
    if sky is not None:
        out[sky] = 0.0
    valid = out > 0.0
    if not valid.any():
        return out
    k3 = np.ones((3, 3), np.uint8)
    d_max = cv2.dilate(out, k3)
    d_min = cv2.erode(np.where(valid, out, np.float32(1e6)), k3)
    tol = rel_thresh * out + abs_thresh
    steep = valid & (((d_max - out) > tol) | ((d_min < 1e5) & ((out - d_min) > tol)))
    if sky is not None:
        sky_near = cv2.dilate(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        has_zero_nb = cv2.erode(valid.astype(np.uint8), k3) == 0
        steep |= valid & sky_near & has_zero_nb
    out[steep] = 0.0
    return out


def capture_bounds(points, pose, supported, limit):
    """Limit each cost volume to the local scene, excluding distant skyline tracks."""
    xyz = np.asarray([p for k, p in points.items() if k in supported]).reshape(-1, 3)
    z = xyz @ pose[2, :3] + pose[2, 3]
    z = z[np.isfinite(z) & (z > .25) & (z < limit)]
    if len(z) < 12:
        return .5, float(limit)
    near, far = np.percentile(z, [1, 98])
    return max(.25, float(near * .72)), min(float(limit), float(far * 1.2))


def track_surface(points, pose, K, shape, limit):
    """Piecewise inverse-depth proposals between observed tracks, pending validation."""
    from scipy.spatial import Delaunay
    h, w = shape
    result = np.zeros(shape, np.float32)
    xyz = np.asarray(list(points.values())).reshape(-1, 3)
    local = xyz @ pose[:, :3].T + pose[:, 3]
    local = local[(local[:, 2] > .25) & (local[:, 2] < limit)]
    projected = local @ K.T
    uv = projected[:, :2] / projected[:, 2:]
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, z = uv[valid], local[valid, 2]
    if len(uv) < 6 or np.linalg.matrix_rank(uv - uv.mean(0)) < 2:
        return result
    tri = Delaunay(uv).simplices
    corners = uv[tri]
    depths = z[tri]
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    dz = abs(depths - np.roll(depths, 1, axis=1))
    # Skip long unsupported spans and large depth jumps on short edges.
    ok = (edges.max(1) < .28 * min(h, w)) & (edges.min(1) > 1.)
    ok &= (dz < depths.min(1)[:, None] * (.045 + 3.5 * edges / K[0, 0])).all(1)
    ok &= (depths.max(1) < 1.5 * depths.min(1))
    coeff = np.concatenate([corners, np.ones((len(tri), 3, 1))], axis=2)
    ok &= abs(np.linalg.det(coeff)) > 2
    if not np.any(ok):
        return result
    planes = np.linalg.solve(coeff[ok], 1 / depths[ok, :, None])[:, :, 0]
    raster = np.full(shape, -1, np.int32)
    for idx, polygon in enumerate(np.rint(16 * corners[ok]).astype(np.int32)):
        cv2.fillConvexPoly(raster, polygon, idx, shift=4)
    y, x = np.nonzero(raster >= 0)
    a, b, c = planes[raster[y, x]].T
    result[y, x] = 1 / np.maximum(a * x + b * y + c, 1e-5)
    result[result > limit] = 0
    return result


def verified_depth(i, others, maps, strong, poses, K, rays):
    """Check depths in other registered cameras, accounting for parallax and occlusion."""
    ref = maps[i][0]
    h, w = ref.shape
    device = rays.device

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=rays.dtype)

    pose = poses[i]
    src = np.stack([poses[j] for j in others])
    rot = src[:, :, :3] @ pose[:, :3].T
    shift = src[:, :, 3] - rot @ pose[:, 3]
    rotation, translation = tensor(rot), tensor(shift)[:, None, :]
    direction = rays @ rotation.transpose(1, 2)
    points = direction * ref.reshape(1, -1, 1) + translation
    projected = points @ tensor(np.stack([K[j].T for j in others]))
    z = projected[:, :, 2]
    # Project into pixel-centred coordinates on each source raster.
    uv = projected[:, :, :2] / z.clamp_min(.01).unsqueeze(2)
    grid = ((uv + .5) * tensor([2 / w, 2 / h]) - 1).reshape(-1, h, w, 2)
    sample = grid_sample(torch.stack([maps[j] for j in others]), grid,
                         mode="nearest", padding_mode="zeros", align_corners=False)
    seen = sample[:, 0].flatten(1)
    valid = (z > .1) & (seen > 0) & (sample[:, 1].flatten(1) > 0)
    # Require a transverse baseline. Pure rotation cannot validate depth.
    unit = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    axial = (translation * unit).sum(-1)
    transverse = ((translation ** 2).sum(-1) - axial ** 2).clamp_min(0).sqrt()
    along = (points * unit).sum(-1)
    usable = valid & (transverse > along * .009)
    error = seen - z
    is_patch = sample.shape[1] > 2
    agree = usable & (error.abs() < (.032 if is_patch else .024) * z)
    if is_patch:
        delta = (sample[:, 2:] - maps[i][None, 2:]).abs().mean(1).flatten(1)
        agree &= delta < 23
    support = agree.sum(0)
    parallax = (agree & (transverse > along * .027)).any(0)
    # Nearer objects can occlude a sample. A farther surface sees through it.
    conflict = (usable & (error > .04 * z)).sum(0)
    keep = (ref.flatten() > 0) & (support >= 2) & parallax & (support >= conflict)
    keep &= strong.flatten() | (support >= 3)
    correction = (error * direction[:, :, 2] * agree).sum(0) / (support + 1)
    out = torch.where(keep, ref.flatten() + correction, 0.).reshape(h, w)
    return out.cpu().numpy()


def _subsample_centers(centers_np, min_step=0.05):
    """Thin dense 30fps trajectory points so 0.25m path carving skips redundant 1cm neighbors."""
    if len(centers_np) <= 256:
        return centers_np
    kept = [centers_np[0]]
    min_d2 = float(min_step * min_step)
    for pt in centers_np[1:]:
        diff = np.asarray(kept) - pt
        if float((diff * diff).sum(axis=1).min()) >= min_d2:
            kept.append(pt)
    return np.asarray(kept, dtype=np.float32)


@torch.inference_mode()
def check_visibility(world, projections, centers, observations):
    """Reject geometry in the camera path or in front of measured surfaces."""
    h, w = observations.shape[-2:]
    obs_f = observations if observations.dtype == torch.float32 else observations.float()
    keep = []
    for start in range(0, len(world), 16384):
        p = torch.as_tensor(world[start:start + 16384], device=projections.device, dtype=projections.dtype)
        # In this metre-scale mode the nearest supported depth is 25 cm.
        if len(centers):
            closest = torch.cdist(p, centers).amin(1) > .25
        else:
            closest = torch.ones(len(p), device=projections.device, dtype=torch.bool)
        uvz = projections[:, :, :3] @ p.T + projections[:, :, 3:]
        z = uvz[:, 2]
        uv = uvz[:, :2] / z[:, None].clamp_min(.05)
        uv[:, 0].add_(.5).mul_(2 / w).sub_(1.)
        uv[:, 1].add_(.5).mul_(2 / h).sub_(1.)
        other = grid_sample(obs_f, uv.transpose(1, 2)[:, :, None, :],
                            mode="nearest", align_corners=False)[:, 0, :, 0]
        seen = (other > 0) & (z > .05)
        dz = other - z
        agrees = seen & (dz.abs() < .035 * z + .035)
        through = seen & (dz > .09 * z + .10)
        # Closer views have more pixels on the same surface. A single
        # contrary measurement at a silhouette is insufficient to carve it.
        weight = z.clamp_min(.4).reciprocal()
        pos = (weight * agrees).sum(0)
        neg = (weight * through).sum(0)
        blocked = (through.sum(0) >= 3) & (neg > pos)
        keep.append((closest & ~blocked).cpu().numpy())
    return np.concatenate(keep) if keep else np.empty(0, bool)


@torch.inference_mode()
def fuse_capture(depths, masks, last, images, poses, cameras, graph, source, cache, objects, limit,
                 progress=None, normals_mem=None):
    """Retain per-frame depth provenance for TSDF before reducing the exported cloud."""
    dest = cache / "verified"
    dest.mkdir(exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    frames = list(graph)
    h, w = depths[frames[0]].shape
    y, x = np.indices((h, w), dtype=np.float32)
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)

    def prep_one(i):
        sky = sky_mask(images[i], cameras[i], poses[i], dilate_px=1)
        proposal = track_surface(objects[i], poses[i], cameras[i], (h, w), limit)
        proposal[sky] = 0.0
        rgb = cv2.GaussianBlur(images[i], (5, 5), 1.2)
        return i, sky, proposal, rgb

    workers = min(12, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepped = list(pool.map(prep_one, frames))

    est_bytes = len(frames) * h * w * 7 * 4
    stream_to_gpu = not (device.type == "cuda" and est_bytes <= 2_500_000_000)

    skies = {}
    maps, checks = {}, {}
    maps_cpu, checks_cpu = {}, {}
    for i, sky, proposal, rgb in prepped:
        skies[i] = sky
        if stream_to_gpu:
            maps_cpu[i] = (np.where(sky, np.float32(0.0), depths[i]), last[i] & ~sky)
            checks_cpu[i] = (proposal.astype(np.float16), rgb)
        else:
            maps[i] = torch.as_tensor(
                np.stack([np.where(sky, np.float32(0.0), depths[i]), last[i] & ~sky]),
                device=device, dtype=torch.float32,
            )
            checks[i] = torch.as_tensor(
                np.stack([proposal, proposal > 0, *rgb.transpose(2, 0, 1)]),
                device=device, dtype=torch.float32,
            )
    del prepped

    ray_cpu_cache = {}
    ray_gpu_cache = {}

    def get_rays(i):
        key = cameras[i].tobytes()
        if key not in ray_cpu_cache:
            r_cpu = pixels @ np.linalg.inv(cameras[i]).astype(np.float32).T
            ray_cpu_cache[key] = r_cpu
            ray_gpu_cache[key] = torch.as_tensor(r_cpu, device=device, dtype=torch.float32)
        return ray_cpu_cache[key], ray_gpu_cache[key]

    ver_list = []
    gpu_maps = OrderedDict()
    gpu_checks = OrderedDict()
    cache_limit = 32
    for idx, i in enumerate(frames):
        _, rays_gpu = get_rays(i)
        nearby = frames[max(idx - 7, 0):idx + 8]
        others = sorted((set(nearby) | set(graph[i])) - {i})
        if stream_to_gpu:
            need = [i, *others]
            limit_cap = max(cache_limit, len(need))
            for j in need:
                if j in gpu_maps:
                    gpu_maps.move_to_end(j)
                else:
                    gpu_maps[j] = torch.as_tensor(
                        np.stack([maps_cpu[j][0], maps_cpu[j][1]]), device=device, dtype=torch.float32
                    )
            while len(gpu_maps) > limit_cap:
                gpu_maps.popitem(last=False)
            depth = verified_depth(i, others, gpu_maps, torch.as_tensor(masks[i], device=device),
                                   poses, cameras, rays_gpu)
            depth[~last[i]] = 0
            for j in need:
                if j in gpu_checks:
                    gpu_checks.move_to_end(j)
                else:
                    prop32 = checks_cpu[j][0].astype(np.float32)
                    gpu_checks[j] = torch.as_tensor(
                        np.stack([prop32, prop32 > 0, *checks_cpu[j][1].transpose(2, 0, 1)]),
                        device=device, dtype=torch.float32,
                    )
            while len(gpu_checks) > limit_cap:
                gpu_checks.popitem(last=False)
            patch = verified_depth(i, others, gpu_checks, gpu_checks[i][1] > 0, poses, cameras, rays_gpu)
        else:
            depth = verified_depth(i, others, maps, torch.as_tensor(masks[i], device=device),
                                   poses, cameras, rays_gpu)
            depth[~last[i]] = 0
            patch = verified_depth(i, others, checks, checks[i][1] > 0, poses, cameras, rays_gpu)
        # Only add observations in gaps. Keep direct stereo measurements intact.
        take = (depth == 0) & (patch > 0)
        take &= ~masks[i] | (abs(depths[i] - patch) < .045 * patch)
        depth[take] = patch[take]
        # Remove isolated pixels without interpolating across empty regions.
        n = cv2.boxFilter((depth > 0).astype(np.uint8), -1, (3, 3), normalize=False)
        depth[n < 4] = 0
        depth = erode_depth_edges(depth, sky=skies[i])
        ver_list.append(depth)
        if progress is not None:
            progress.update(65.0 + 20.0 * (idx + 1) / len(frames), f"다중시점 깊이 검증 {idx + 1}/{len(frames)}")
    gpu_maps.clear()
    gpu_checks.clear()
    del maps, checks, maps_cpu, checks_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Use a frozen set of observations so visibility votes are independent of traversal order.
    obs_dtype = torch.float16 if device.type == "cuda" else torch.float32
    observations = torch.as_tensor(np.stack(ver_list), device=device, dtype=obs_dtype)[:, None]
    projections = torch.as_tensor(np.stack([cameras[i] @ poses[i] for i in frames]),
                                  device=device, dtype=torch.float32)
    anchor_centers = np.stack([-poses[i][:, :3].T @ poses[i][:, 3] for i in frames])
    all_centers_np = _subsample_centers(np.stack([-p[:, :3].T @ p[:, 3] for p in poses.values()]), min_step=0.05)
    centers = torch.as_tensor(all_centers_np, device=device, dtype=torch.float32)

    if normals_mem is None:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            normals_mem = dict(zip(frames, pool.map(lambda f: np.load(source / f"{f:06d}_normal.npy"), frames)))

    accum = _VoxelAccumulator(voxel=0.018, device=device)
    pts_acc, cols_acc, nrm_acc = [], [], []
    acc_count = 0

    def flush_cloud():
        nonlocal acc_count
        if not acc_count:
            return
        accum.add(np.concatenate(pts_acc), np.concatenate(cols_acc), np.concatenate(nrm_acc))
        pts_acc.clear()
        cols_acc.clear()
        nrm_acc.clear()
        acc_count = 0

    save_pending = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as save_pool:
        for idx, i in enumerate(frames):
            depth = ver_list[idx].copy()
            rays_cpu, _ = get_rays(i)
            match = depth.ravel() > 0
            pose32 = poses[i].astype(np.float32)
            xyz = (rays_cpu[match] * depth.ravel()[match, None] - pose32[:, 3]) @ pose32[:, :3]
            if len(xyz):
                c_i = anchor_centers[idx]
                dists_a = np.linalg.norm(anchor_centers - c_i, axis=1)
                vis_idx = np.flatnonzero(dists_a <= limit + 4.0)
                if len(vis_idx) > 128:
                    vis_idx = vis_idx[np.argsort(dists_a[vis_idx])[:128]]
                near_c = np.flatnonzero(np.linalg.norm(all_centers_np - c_i, axis=1) <= limit + 2.0)
                vis_t = torch.as_tensor(vis_idx, device=device, dtype=torch.long)
                near_t = torch.as_tensor(near_c, device=device, dtype=torch.long)
                retain = check_visibility(xyz, projections[vis_t], centers[near_t], observations[vis_t])
                depth.ravel()[np.flatnonzero(match)[~retain]] = 0
                xyz = xyz[retain]
            save_pending.append(save_pool.submit(np.save, dest / f"{i:06d}.npy", depth))
            if len(save_pending) >= 32:
                save_pending.pop(0).result()

            match = depth.ravel() > 0
            if len(xyz):
                nrm_f32 = normals_mem[i].astype(np.float32, copy=False)
                normal = (nrm_f32.reshape(3, -1)[:, match].T @ pose32[:, :3]).astype(np.float32)
                normal[np.sum(normal * (rays_cpu[match] @ pose32[:, :3]), axis=1) > 0] *= -1
                pts_acc.append(xyz)
                cols_acc.append(images[i].reshape(-1, 3)[match].astype(np.float32) * np.float32(1.0 / 255.0))
                nrm_acc.append(normal)
                acc_count += len(xyz)
                if acc_count >= 2_500_000:
                    flush_cloud()
            if progress is not None:
                progress.update(85.0 + 13.0 * (idx + 1) / len(frames), f"가시성 정리 {idx + 1}/{len(frames)}")
        for fut in save_pending:
            fut.result()

    del observations, projections, centers
    flush_cloud()
    return accum.to_point_cloud()
