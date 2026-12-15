"""Official GoMVS inference on registered object views, followed by masked fusion."""
from pathlib import Path
import gc
import sys

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parents[1] / "input" / "weights"
REVISION = "3ff3c51603480247e39889496c6a2caaaa00fe95"
DEPTH_POLICY = "near_far_witnesses_v1"


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def supported_tracks(graph, objects, poses, min_angle=15):
    # Track IDs are shared across registered object observations. Measure parallax
    # at the actual 3D point so repeated frames at a single position do not count.
    sightings = {}
    for frame in graph:
        pose = poses[frame]
        center = -pose[:, :3].T @ pose[:, 3]
        for track, point in objects[frame].items():
            ray = center - point
            length = np.linalg.norm(ray)
            if np.isfinite(length) and length > 0:
                sightings.setdefault(track, []).append(ray / length)
    supported = set()
    for track, rays in sightings.items():
        if len(rays) >= 3:
            rays = np.asarray(rays)
            if np.min(np.abs(rays @ rays.T)) <= np.cos(np.deg2rad(min_angle)):
                supported.add(track)
    return supported


def depth_bounds(points, pose, supported, shared_points):
    xyz = [p for track, p in points.items() if track in supported]
    if len(xyz) < 8:
        # The object is stationary. Other anchors still bound its camera-space Z.
        xyz = shared_points
    if len(xyz) < 3:
        raise ValueError("Not enough triangulated object tracks to bound stereo depth")
    depths = np.asarray(xyz) @ pose[2, :3] + pose[2, 3]
    depths = depths[np.isfinite(depths) & (depths > 0)]
    if len(depths) < 3:
        raise ValueError("Object tracks do not define a positive depth range")
    q1, median, q3 = np.percentile(depths, [25, 50, 75])
    spread = max(q3 - q1, median * 0.01)
    inliers = depths[(depths >= q1 - 3 * spread) & (depths <= q3 + 3 * spread)]
    lo, hi = inliers.min(), inliers.max()
    pad = max(0.15 * (hi - lo), 0.05 * median)
    return max(lo - pad, 0.5 * lo), hi + pad


def planar_depth_intervals(uv, depth, pixels):
    """Bound a search inside measured tracks, using corroborated inverse-depth planes."""
    from scipy.spatial import Delaunay, QhullError

    lower = np.full(len(pixels), np.inf, np.float32)
    upper = np.zeros(len(pixels), np.float32)
    seeds = np.full((len(pixels), 3), -1, np.int32)
    if len(uv) < 4:
        return lower, upper, seeds
    try:
        mesh = Delaunay(uv)
    except QhullError:
        return lower, upper, seeds
    tri = mesh.simplices
    transform = mesh.transform
    inverse_z = 1.0 / depth[tri]
    # In a calibrated pinhole image 1/Z is affine on a physical plane.
    slope = np.einsum("ni,nij->nj", inverse_z[:, :2]-inverse_z[:, 2:3], transform[:, :2])
    supported = np.zeros(len(tri), bool)
    for side in range(3):
        left = np.flatnonzero(mesh.neighbors[:, side] >= 0)
        right = mesh.neighbors[left, side]
        # Test both triangles against the other's independently measured vertices.
        # The shared edge by itself carries no evidence of a common surface.
        def agrees(src, dst):
            delta = uv[tri[dst]] - transform[src, None, 2]
            prediction = inverse_z[src, 2:3] + np.einsum("nij,nj->ni", delta, slope[src])
            return (np.abs(prediction * depth[tri[dst]] - 1) < .02).all(axis=1)
        supported[left] |= agrees(left, right) & agrees(right, left)
    simplex = mesh.find_simplex(pixels)
    rows = np.flatnonzero((simplex >= 0) & supported[simplex.clip(min=0)])
    faces = simplex[rows]
    inv = inverse_z[faces, 2] + np.einsum("ij,ij->i", pixels[rows]-transform[faces, 2], slope[faces])
    good = np.isfinite(inv) & (inv > 0)
    z = 1.0 / inv[good]
    lower[rows[good]], upper[rows[good]] = z / 1.08, z * 1.08
    seeds[rows[good]] = tri[faces[good]]
    return lower, upper, seeds


def regional_depth_bounds(points, pose, supported, camera, mask, regions=None, beyond=0.0):
    """Yield depth sweeps and local admissible intervals from observed SfM tracks."""
    from scipy.spatial import cKDTree

    track_ids = np.array([track for track in points if track in supported], np.int64)
    xyz = np.asarray([points[k] for k in track_ids]).reshape(-1, 3)
    cam = xyz @ pose[:, :3].T + pose[:, 3]
    front = np.isfinite(cam).all(axis=1) & (cam[:, 2] > 0)
    cam, track_ids = cam[front], track_ids[front]
    projected = cam @ camera.T
    uv = projected[:, :2] / projected[:, 2:]
    h, w = mask.shape
    on = (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)
    uv, depth = uv[on], cam[on, 2]
    x, y = np.rint(uv).astype(int).T
    keep = mask[y, x]
    uv, depth = uv[keep], depth[keep]
    track_ids = track_ids[on][keep]
    if len(depth) < 3:
        return
    y, x = np.nonzero(mask)
    pixels = np.column_stack((x, y))
    radius = max(4., min(h, w) / 10)
    # Overlap adjacent logarithmic bands. Near and far tracks never create
    # one continuous interval across the unobserved space between surfaces.
    bands = np.floor(np.log(depth) / np.log(1.5)).astype(int)
    for band in np.unique(bands):
        base = 1.5 ** float(band)
        if base * 1.5 * 1.1 * 1.08 <= beyond:
            continue
        in_band = (depth >= base / 1.1) & (depth <= base * 1.5 * 1.1)
        if in_band.sum() < 3:
            continue
        dist, idx = cKDTree(uv[in_band]).query(pixels, k=3, distance_upper_bound=radius)
        nearby = np.isfinite(dist[:, -1])
        anchors = depth[in_band][idx[nearby]]
        local_min = anchors.min(axis=1)
        local_max = anchors.max(axis=1)
        # Reject a lone outlier in a triple spanning substantially different depths.
        coherent = local_max <= 1.30 * local_min
        where = np.flatnonzero(nearby)[coherent]
        lower = np.full((h,w), np.inf, np.float32)
        upper = np.zeros((h,w), np.float32)
        seeds = np.full((h,w,3), -1, np.int64)
        region_extension = np.zeros((h,w), bool)
        band_ids = track_ids[in_band]
        seeds[y[where], x[where]] = band_ids[idx[where]]
        # Leave registered feature pixels under geometric control.
        direct = dist[where, 0] <= 2
        seeds[y[where[direct]], x[where[direct]]] = -1
        lower[y[where],x[where]] = local_min[coherent] / 1.08
        upper[y[where],x[where]] = local_max[coherent] * 1.08
        # Extend only into previously unsupported pixels inside a measured facet.
        missing = ~np.isfinite(lower[y, x])
        if missing.any():
            lo, hi, corners = planar_depth_intervals(uv[in_band], depth[in_band], pixels[missing])
            lower[y[missing], x[missing]] = lo
            upper[y[missing], x[missing]] = hi
            measured = np.flatnonzero(missing)[np.isfinite(lo)]
            seeds[y[measured], x[measured]] = band_ids[corners[np.isfinite(lo)]]
        if regions is not None:
            # Try a same-region triangulation where unrelated tracks broke the
            # original facet. Keep the same four-track plane test, and require
            # positive cross-view region evidence after GoMVS predicts its Z.
            band_uv, band_depth = uv[in_band], depth[in_band]
            sx, sy = np.rint(band_uv).astype(int).T
            labels = regions[sy, sx]
            remaining = mask & ~np.isfinite(lower)
            for label in np.unique(labels):
                members = labels == label
                if label == 0 or members.sum() < 4:
                    continue
                yy, xx = np.nonzero(remaining & (regions == label))
                if not len(xx):
                    continue
                lo, hi, corners = planar_depth_intervals(band_uv[members], band_depth[members],
                                                        np.column_stack((xx, yy)))
                usable = np.isfinite(lo)
                yy, xx = yy[usable], xx[usable]
                lower[yy, xx], upper[yy, xx] = lo[usable], hi[usable]
                seeds[yy, xx] = band_ids[members][corners[usable]]
                region_extension[yy, xx] = True
        lower = np.maximum(lower, np.nextafter(np.float32(beyond), np.float32(np.inf)))
        lower[upper <= lower] = np.inf
        if not np.isfinite(lower).any():
            continue
        yield float(lower.min()), float(upper.max()), lower, upper, seeds, region_extension


def infer_view(net, rgb, proj, normal, plans, mask, size, thresholds, guidance, frame, sources,
               audit=None, coverage=None):
    depth = np.zeros(mask.shape, np.float32)
    scores = np.zeros((3, *mask.shape), np.float32)
    best = np.full(mask.shape, -1., np.float32)
    # If two distinct layers both pass the photo tests, do not choose a layer
    # merely because its confidence score is slightly larger.
    strong_min = np.full(mask.shape, np.inf, np.float32)
    strong_max = np.zeros(mask.shape, np.float32)
    plausible_min = strong_min.copy()
    plausible_max = strong_max.copy()
    for band, (lo, hi, lower, upper, seeds, region_extension) in enumerate(plans):
        values = torch.linspace(lo, hi, 192, device=rgb.device)[None]
        out = net(rgb, proj, values, normal)
        z = out["depth"][0].cpu().numpy()
        confidence = np.stack([cv2.resize(out[f"stage{s}"]["photometric_confidence"][0].cpu().numpy(), size)
                               for s in (1, 2, 3)])
        del out
        valid = mask & np.isfinite(z) & np.isfinite(confidence).all(axis=0) & (z >= lower) & (z <= upper)
        if audit is not None:
            tested = mask & np.isfinite(lower) & (lower < upper)
            if coverage is not None:
                coverage |= tested
            range_ok = valid.copy()
        if guidance is not None:
            y, x = np.nonzero(valid & (seeds[:, :, 0] >= 0))
            for start in range(0, len(x), 16384):
                yy, xx = y[start:start+16384], x[start:start+16384]
                same, split = guidance.votes(frame, sources, np.column_stack((xx, yy)),
                                             z[yy, xx], seeds[yy, xx])
                crossed = ((split >= 2) & (split > same)) | (region_extension[yy, xx] &
                                                              ((same < 2) | (same <= split)))
                valid[yy[crossed], xx[crossed]] = False
        strong = valid & (confidence > thresholds[:, None, None]).all(axis=0)
        plausible = valid & (confidence[2] > thresholds[2])
        if audit is not None:
            np.savez_compressed(
                audit.parent / f"{audit.name}_{band}.npz", shape=mask.shape,
                pixel=np.flatnonzero(tested).astype(np.int32), depth=z[tested],
                lower=np.broadcast_to(lower, mask.shape)[tested],
                upper=np.broadcast_to(upper, mask.shape)[tested],
                range_ok=range_ok[tested], boundary_ok=valid[tested],
                stage3_ok=plausible[tested], all_stages_ok=strong[tested])
        plausible_min[plausible] = np.minimum(plausible_min[plausible], z[plausible])
        plausible_max[plausible] = np.maximum(plausible_max[plausible], z[plausible])
        strong_min[strong] = np.minimum(strong_min[strong], z[strong])
        strong_max[strong] = np.maximum(strong_max[strong], z[strong])
        # Normal fusion candidates outrank recovery-only and rejected candidates.
        rank = confidence.prod(axis=0) + (confidence[2] > thresholds[2]).astype(np.float32) + strong
        take = valid & (rank > best)
        depth[take], scores[:, take], best[take] = z[take], confidence[:, take], rank[take]
    accepted = (best >= 0) & (strong_max <= 1.03 * strong_min)
    accepted &= (strong_max > 0) | (plausible_max <= 1.03 * plausible_min)
    depth[~accepted] = 0
    scores[:, ~accepted] = 0
    return depth, scores, accepted


def tensor_image(rgb, device):
    return torch.from_numpy(rgb).permute(2, 0, 1).to(device, torch.float32).div_(255)


def hypothesis_support(i, x, y, z, layers, graph, poses, intrinsics, thresholds, check_space):
    """Count matching depths from different camera directions on the frozen maps."""
    p = poses[i]
    pixels = np.column_stack((x, y, np.ones(len(x))))
    world = ((pixels @ np.linalg.inv(intrinsics[i]).T)*z[:, None] - p[:, 3]) @ p[:, :3]
    ref_ray = -p[:, :3].T @ p[:, 3] - world
    ref_ray /= np.maximum(np.linalg.norm(ref_ray, axis=1, keepdims=True), 1e-12)
    cosine = np.cos(np.deg2rad(15))
    witnesses = [[], []]
    votes = np.zeros((2,len(x)), np.uint16)
    bits = np.zeros((2,(len(graph)+7)//8,len(x)), np.uint8)
    def record(kind, rows, view):
        ray = -q[:,:3].T @ q[:,3] - world[rows]
        ray /= np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-12)
        independent = np.abs((ray*ref_ray[rows]).sum(axis=1)) < cosine
        for prior in witnesses[kind]:
            independent &= np.abs((ray*prior[rows]).sum(axis=1)) < cosine
        if independent.any():
            selected = rows[independent]
            direction = np.zeros_like(ref_ray, dtype=np.float32)
            direction[selected] = ray[independent]
            witnesses[kind].append(direction)
            votes[kind,selected] += 1
            bits[kind,view//8,selected] |= np.uint8(1 << (view%8))
    for view, j in enumerate(graph):
        if j == i:
            continue
        q = poses[j]
        cam = world @ q[:, :3].T + q[:, 3]
        rows = np.flatnonzero((z > 0) & (cam[:, 2] > 0))
        projected = cam[rows] @ intrinsics[j].T
        u, v = np.rint(projected[:, :2]/projected[:, 2:]).astype(int).T
        h, w = layers[0][j][0].shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows, u, v = rows[inside], u[inside], v[inside]
        measured = np.zeros(len(rows))
        error = .01 * cam[rows,2]
        farther = np.zeros(len(rows), bool)
        blocked = farther.copy()
        for layer in layers:
            other, scores, valid = layer[j]
            observed = other[v,u]
            residual = np.abs(observed-cam[rows,2])
            better = valid[v,u] & (scores[2,v,u] > thresholds[2]) & (residual < error)
            measured[better], error[better] = observed[better], residual[better]
            if check_space:
                credible = valid[v,u] & (scores[2,v,u] > thresholds[2])
                blocked |= credible & (observed <= 1.03*cam[rows,2])
                farther |= (valid[v,u] & (scores[:,v,u] > thresholds[:,None]).all(axis=0)
                            & (observed > 1.03*cam[rows,2]))
        if check_space:
            record(1, rows[farther & ~blocked], view)
        match = measured > 0
        rows, u, v, measured = rows[match], u[match], v[match], measured[match]
        back = ((np.column_stack((u,v,np.ones(len(u)))) @ np.linalg.inv(intrinsics[j]).T)
                * measured[:,None] - q[:,3]) @ q[:,:3]
        proj = (back @ p[:,:3].T + p[:,3]) @ intrinsics[i].T
        match = np.abs(proj[:,2]-z[rows]) < .01*z[rows]
        match &= np.linalg.norm(proj[:,:2]/np.maximum(proj[:,2:],1e-12)-pixels[rows,:2],axis=1) < 2
        record(0, rows[match], view)
    return votes, bits


def select_scene_depth(i, baseline, distant, far_tested, graph, poses, intrinsics, thresholds, cache):
    near, near_scores, near_valid = baseline[i]
    far, far_scores, far_valid = distant[i]
    layers = (baseline, distant)
    candidates = (near_valid & (near_scores[2] > thresholds[2]),
                  far_valid & (far_scores[2] > thresholds[2]))
    counts = np.zeros((3,*near.shape), np.uint16)
    support = np.zeros((3,(len(graph)+7)//8,*near.shape), np.uint8)
    for layer, valid in enumerate(candidates):
        y, x = np.nonzero(valid)
        for start in range(0, len(y), 4096):
            yy, xx = y[start:start+4096], x[start:start+4096]
            z = layers[layer][i][0][yy,xx]
            votes, bits = hypothesis_support(i, xx, yy, z, layers, graph, poses, intrinsics,
                                            thresholds, check_space=layer == 0)
            counts[layer,yy,xx] = votes[0]
            support[layer][:,yy,xx] = bits[0]
            if layer == 0:
                counts[2,yy,xx] = votes[1]
                support[2][:,yy,xx] = bits[1]
    near_votes, far_votes, empty_votes = counts
    conflict = candidates[1] | (far_tested & (empty_votes > 0)) | (empty_votes >= 2)
    keep_near = near_valid & (~conflict | ((near_votes >= 2) & (near_votes > empty_votes)))
    far_ok = candidates[1] & (far_votes >= 2)
    choose_far = far_ok & (~keep_near | (far_votes > near_votes))
    tied = keep_near & far_ok & (near_votes == far_votes)
    keep_near &= ~choose_far & ~tied
    valid = keep_near | choose_far
    depth = np.where(choose_far, far, np.where(keep_near, near, 0))
    scores = np.where(choose_far, far_scores, np.where(keep_near, near_scores, 0))
    reason = np.zeros(near.shape, np.uint8)
    reason[near_valid & conflict] = 1
    reason[(empty_votes >= 2) & near_valid & ~keep_near] = 2
    reason[tied] = 3
    reason[keep_near & ~conflict] = 4
    reason[keep_near & conflict] = 5
    reason[choose_far] = 6
    far_reason = np.zeros(near.shape, np.uint8)
    far_reason[far_tested] = 1
    far_reason[far_valid] = 2
    far_reason[candidates[1]] = 3
    far_reason[far_ok] = 4
    far_reason[tied] = 5
    far_reason[choose_far] = 6
    np.savez_compressed(cache/f"{i:06d}_candidates.npz", near_depth=near, far_depth=far,
                        near_stage3_ok=candidates[0], far_stage3_ok=candidates[1],
                        far_tested=far_tested, view_ids=list(graph), witness_bits=support,
                        witness_counts=counts, witness_order=["near","far","near_free_space"],
                        bit_order="little", decision=reason, far_decision=far_reason,
                        far_labels=["no_local_range","range_boundary_or_band_conflict","stage3_failed",
                                    "insufficient_directions","near_better_supported","tie","selected"],
                        decision_labels=["no_eligible_depth","insufficient_near_support_in_far_range",
                                         "near_contradicted_by_free_space","ambiguous_equal_support",
                                         "baseline","confirmed_near","confirmed_far"])
    return depth, scores, valid


def normal_maps(graph, images, cache, device):
    sys.path[:0] = [str(ROOT / "omnidata_timm"), str(ROOT / "omnidata/omnidata_tools/torch")]
    from modules.midas.dpt_depth import DPTDepthModel
    from modules.midas.vit import activations

    model = DPTDepthModel(backbone="vitb_rn50_384", num_channels=3, pretrained_backbone=False)
    # Lightning stored its callback class as a metadata dictionary key. Only
    # the tensor state is needed for inference; do not import training code.
    class CheckpointMetadata:
        pass
    path = WEIGHTS / "omnidata_dpt_normal_v2.ckpt"
    if path.stat().st_size != 1947430960:
        raise ValueError(f"Omnidata 법선 가중치 파일이 불완전합니다: {path}")
    with torch.serialization.safe_globals([(CheckpointMetadata, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint")]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    del state, checkpoint
    model.eval().to(device)
    for index, frame in enumerate(graph, 1):
        image = images[frame]
        h, w = image.shape[:2]
        scale = 384 / max(h, w)
        sh, sw = max(1, round(h*scale)), max(1, round(w*scale))
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        left, top = (384-sw)//2, (384-sh)//2
        net_input = cv2.copyMakeBorder(small, top, 384-sh-top, left, 384-sw-left, cv2.BORDER_REPLICATE)
        result = model(tensor_image(net_input, device)[None]).clamp(0, 1)
        result = result[:, :, top:top+sh, left:left+sw] * 2 - 1
        normal = F.normalize(F.interpolate(result, (h,w), mode="bilinear", align_corners=False), dim=1)
        np.save(cache / f"{frame:06d}_normal.npy", normal[0].cpu().numpy())
        print(f"[Omnidata 법선] {index}/{len(graph)} frame {frame}", flush=True)
    activations.clear()


def projections(ids, poses, intrinsics, device):
    matrices = np.zeros((1,len(ids),2,4,4), np.float32)
    for i, frame in enumerate(ids):
        matrices[0,i,0,:3] = poses[frame]
        matrices[0,i,0,3,3] = 1
        matrices[0,i,1,:3,:3] = intrinsics[frame]
    stages = {}
    for stage, divisor in enumerate((4,2,1), start=1):
        scaled = matrices.copy()
        scaled[:,:,1,:2] /= divisor
        stages[f"stage{stage}"] = torch.from_numpy(scaled).to(device)
    return stages


def registered_views(graph, K, shape, load, size):
    h,w = shape
    images, masks, intrinsics, originals = {}, {}, {}, {}
    for i in graph:
        rgb, mask = load(i)
        originals[i] = mask
        # Give the object the available pixels. Keep real image context and
        # update each camera for both the crop and pixel-centred resizing.
        y, x = np.nonzero(mask)
        left, top, cw, ch = 0, 0, w, h
        if len(x):
            fraction = min(1.0, 1.25 * max((np.ptp(x)+1)/w, (np.ptp(y)+1)/h))
            cw, ch = max(1, round(w*fraction)), max(1, round(h*fraction))
            left = int(np.clip((x.min()+x.max()+1-cw)//2, 0, w-cw))
            top = int(np.clip((y.min()+y.max()+1-ch)//2, 0, h-ch))
        crop = np.s_[top:top+ch, left:left+cw]
        images[i] = cv2.resize(rgb[crop], size, interpolation=cv2.INTER_AREA)
        masks[i] = cv2.resize(mask[crop].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        ratios = np.asarray(size)/[cw,ch]
        camera = K.copy()
        camera[:2,2] -= [left,top]
        camera[:2] *= ratios[:,None]
        camera[:2,2] += (ratios-1)/2
        intrinsics[i] = camera
    return images, masks, intrinsics, originals


def verification_photos(graph, poses, K, shape, load, size, opts):
    """Read registered photographs without running depth inference for these views."""
    from functools import lru_cache
    from tracked_regions import registered_mask

    if not opts.get("tracking_run") or not (opts.get("sam2_fusion") or {}).get("enabled", True):
        return None
    with np.load(opts["tracking_registration"]) as reg:
        distortion = reg["distortion"]
    other = sorted(poses.keys() - graph.keys())
    held = set(other[::opts["validation_stride"]])

    @lru_cache(maxsize=8)
    def registered_photo(frame):
        images, masks, cameras, _ = registered_views([frame], K, shape, load, size)
        camera = cameras[frame]
        ids, regions, core = registered_mask(opts["tracking_run"], frame, camera, size[::-1],
                                             K, distortion, shape)
        core[~masks[frame]] = -1
        photo = cv2.cvtColor(images[frame], cv2.COLOR_RGB2GRAY), core, camera, None
        return photo, dict(zip(ids,np.packbits(regions,axis=2)))

    def get(frame):
        return registered_photo(frame)[0]

    def membership(frame, label):
        packed = registered_photo(frame)[1].get(label)
        if packed is None:
            return None
        return np.unpackbits(packed, axis=1, count=size[0])

    return sorted(poses.keys() - held), get, membership


@torch.inference_mode()
def _reconstruct(graph, objects, poses, K, shape, load, opts, cache):
    sys.path.insert(0, str(ROOT / "GoMVS"))
    from models.GoMVSNet import GoMVS

    device = torch.device("cuda", opts["gpu_index"])
    thresholds = np.asarray(opts["stage_confidence_thresholds"], dtype=np.float32)
    if thresholds.shape != (3,) or not np.all((thresholds >= 0) & (thresholds <= 1)):
        raise ValueError("stage_confidence_thresholds requires three probabilities in stage order")
    torch.cuda.set_device(device)
    scale = min(1, opts["max_image_size"]/max(shape))
    size = tuple(max(32, int(v*scale)//32*32) for v in reversed(shape))
    images, masks, intrinsics, originals = registered_views(graph, K, shape, load, size)
    guidance = None
    if opts.get("regional_depth"):
        from region_guidance import RegionGuidance
        guidance = RegionGuidance(images, cache.parent.parent / "sam2_regions", opts["region_model"],
                                  device, poses, intrinsics, objects)
        gc.collect()
        torch.cuda.empty_cache()
    normal_maps(graph, images, cache, device)
    torch.cuda.empty_cache()
    net = GoMVS(ndepths=[48,32,8], depth_interals_ratio=[4,1,0.25], mode="test")
    net.load_state_dict(torch.load(WEIGHTS/"gomvs_tnt.ckpt", map_location="cpu", weights_only=True)["model"])
    net.eval().to(device)
    regional = opts.get("regional_depth", False)
    # Far scene features have less parallax than close objects. Still require
    # three actual observations and a triangulation baseline.
    metric = opts.get("metric_scene", False)
    supported = supported_tracks(graph, objects, poses, min_angle=3 if metric else 15)
    shared = list({k:p for i in graph for k,p in objects[i].items() if k in supported}.values())
    far_tracks = supported_tracks(graph, objects, poses, min_angle=3) if regional else set()
    baseline, distant, far_tested = {}, {}, {}
    depths = {}
    reference_masks = {}
    final_stage = {}
    for index, (i, sources) in enumerate(graph.items(), 1):
        ids = [i,*sources]
        if metric:
            from metric_scene import capture_bounds
            lo, hi = capture_bounds(objects[i], poses[i], supported, opts["scene_depth_limit_m"])
        else:
            lo, hi = depth_bounds(objects[i], poses[i], supported, shared)
        plans = [(lo, hi, lo, hi, None, None)]
        rgb = torch.stack([tensor_image(images[j],device) for j in ids])[None]
        normal = torch.from_numpy(np.load(cache/f"{i:06d}_normal.npy")).to(device)[None]
        proj = projections(ids, poses, intrinsics, device)
        baseline[i] = infer_view(net, rgb, proj, normal, plans, masks[i], size, thresholds, None, i, sources,
                                 audit=cache/f"{i:06d}_near" if regional else None)
        if regional:
            plans = regional_depth_bounds(objects[i], poses[i], far_tracks, intrinsics[i], masks[i],
                                          guidance.maps[i], beyond=hi)
            far_tested[i] = np.zeros_like(masks[i])
            distant[i] = infer_view(net, rgb, proj, normal, plans, masks[i], size, thresholds, guidance, i, sources,
                                    audit=cache/f"{i:06d}_far", coverage=far_tested[i])
        print(f"[GoMVS 깊이] {index}/{len(graph)} frame {i}", flush=True)
    del net
    torch.cuda.empty_cache()
    for index, i in enumerate(graph, 1):
        if regional:
            z, scores, in_range = select_scene_depth(i, baseline, distant, far_tested[i], graph,
                                                     poses, intrinsics, thresholds, cache)
        else:
            z, scores, in_range = baseline[i]
        conf = scores.prod(axis=0)  # Preserve the legacy diagnostic field.
        photo = in_range & np.all(scores > thresholds[:, None, None], axis=0)
        np.savez(cache/f"{i:06d}.npz", depth=z, confidence=conf, stage_confidence=scores,
                 stage_thresholds=thresholds, in_range=in_range, photo_pass=photo,
                 K=intrinsics[i], pose=poses[i])
        # GoMVS applies the photo mask to the reference. A source contributes
        # a depth observation only after the existing geometric checks in fuse.
        depths[i] = np.where(in_range, z, 0)
        reference_masks[i] = photo
        final_stage[i] = in_range & (scores[2] > thresholds[2]) & np.isfinite(scores).all(axis=0)
        write_image(cache/f"{i:06d}_photo.png", photo.astype(np.uint8)*255)
        preview = np.zeros(z.shape, np.uint8)
        if in_range.any():
            valid_depth = z[in_range]
            preview[in_range] = ((valid_depth-valid_depth.min()) / max(float(np.ptp(valid_depth)), 1e-8)*255).astype(np.uint8)
        colored = cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
        colored[~in_range] = 0
        write_image(cache/f"{i:06d}_depth.png", colored)
        write_image(cache/f"{i:06d}_confidence.png", (np.nan_to_num(conf).clip(0,1)*255).astype(np.uint8))
        print(f"[GoMVS] {index}/{len(graph)} frame {i}: 신뢰도 통과 {photo.sum():,}/{in_range.sum():,}", flush=True)
    edges = region_paths = None
    if metric:
        from metric_scene import fuse_capture
        return fuse_capture(depths, reference_masks, final_stage, images, poses, intrinsics, graph,
                            cache, cache, objects, opts["scene_depth_limit_m"])
    if regional:
        from multiview_boundaries import confirmed_boundaries
        edges, region_paths = confirmed_boundaries(images,depths,final_stage,objects,poses,intrinsics,opts,cache)
    return fuse(depths, reference_masks, final_stage, images, poses, intrinsics, originals, K, cache, cache,
                opts.get("verify_fused_rescue", False), graph, edges, region_paths, objects,
                tracked=opts.get("tracking_run") is not None, sam2_opts=opts.get("sam2_fusion"),
                verification=verification_photos(graph, poses, K, shape, load, size, opts))


def fuse_cached(graph, poses, K, shape, load, opts, source, cache, objects):
    with np.load(source / f"{next(iter(graph)):06d}.npz") as first:
        size = first["depth"].shape[::-1]
    images, masks, intrinsics, originals = registered_views(graph, K, shape, load, size)
    thresholds = np.asarray(opts["stage_confidence_thresholds"], dtype=np.float32)
    depths, reference_masks, final_stage = {}, {}, {}
    for i in graph:
        with np.load(source / f"{i:06d}.npz") as data:
            z, scores = data["depth"], data["stage_confidence"]
            if (z.shape != size[::-1] or scores.shape != (3, *z.shape)
                    or not np.allclose(data["K"], intrinsics[i]) or not np.allclose(data["pose"], poses[i])):
                raise ValueError(f"프레임 {i}의 깊이 캐시와 현재 카메라가 일치하지 않습니다.")
            valid = masks[i] & data["in_range"] & np.isfinite(z) & (z > 0)
            depths[i] = np.where(valid, z, 0)
            reference_masks[i] = valid & (scores > thresholds[:,None,None]).all(axis=0)
            final_stage[i] = valid & (scores[2] > thresholds[2]) & np.isfinite(scores).all(axis=0)
    print(f"[GoMVS] 깊이·법선 캐시 재사용: {source.name}, {len(graph)}시점", flush=True)
    edges = region_paths = None
    if opts.get("metric_scene"):
        from metric_scene import fuse_capture
        return fuse_capture(depths, reference_masks, final_stage, images, poses, intrinsics, graph,
                            source, cache, objects, opts["scene_depth_limit_m"])
    if opts.get("regional_depth"):
        from multiview_boundaries import confirmed_boundaries
        edges, region_paths = confirmed_boundaries(images,depths,final_stage,objects,poses,intrinsics,opts,cache)
    return fuse(depths, reference_masks, final_stage, images, poses, intrinsics, originals, K, source, cache,
                opts.get("verify_fused_rescue", False), graph, edges, region_paths, objects,
                tracked=opts.get("tracking_run") is not None, sam2_opts=opts.get("sam2_fusion"),
                verification=verification_photos(graph, poses, K, shape, load, size, opts))


def reconstruct(graph, objects, poses, K, shape, load, opts, cache):
    # Use the same camera raster for every depth map in a run, including
    # after a memory retry. Geometric tolerances and view count stay fixed.
    requested = opts["max_image_size"]
    sizes = [requested, *(s for s in (448,384,320) if s < requested)]
    for side in sizes:
        try:
            return _reconstruct(graph, objects, poses, K, shape, load,
                                dict(opts, max_image_size=side), cache)
        except torch.cuda.OutOfMemoryError:
            if side == sizes[-1]:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[GoMVS] CUDA 메모리 부족 ({side}px). 다음 해상도로 점군 단계를 다시 시도합니다.", flush=True)


def silhouette_evidence(world, pose, K, mask, interior_background):
    projected = (world @ pose[:,:3].T + pose[:,3]) @ K.T
    front = np.flatnonzero(projected[:,2] > 0)
    uv = projected[front,:2] / projected[front,2:]
    inside = ((uv >= 0) & (uv <= [mask.shape[1]-1, mask.shape[0]-1])).all(axis=1)
    x, y = np.rint(uv[inside]).astype(np.int64).T
    indices = front[inside]
    foreground = np.zeros(len(world), bool)
    background = np.zeros(len(world), bool)
    foreground[indices] = mask[y,x]
    background[indices] = interior_background[y,x]
    return foreground, background


def fused_witnesses(i, candidates, reference_normals, raster, positions, normals, poses, intrinsics, centers):
    """Look up actual first-pass points, including recovered surfaces, in independent views."""
    confirmed = np.zeros(len(candidates), bool)
    if not len(candidates):
        return confirmed
    ref_pose = poses[i]
    ref_cam = candidates @ ref_pose[:, :3].T + ref_pose[:, 3]
    ref_proj = ref_cam @ intrinsics[i].T
    ref_uv = ref_proj[:, :2] / ref_proj[:, 2:]
    ref_ray = centers[i] - candidates
    angle_limit = np.cos(np.deg2rad(15))
    normal_limit = np.cos(np.deg2rad(10))
    # Try adjacent pixels as a sample may fall between pixel centres.
    offsets = ((0,0), (-1,0), (1,0), (0,-1), (0,1), (-1,-1), (1,-1), (-1,1), (1,1))
    for j, lookup in raster.items():
        if j == i or confirmed.all():
            continue
        rows = np.flatnonzero(~confirmed)
        ray = centers[j] - candidates[rows]
        separated = np.abs((ref_ray[rows]*ray).sum(axis=1)) < (
            angle_limit*np.linalg.norm(ref_ray[rows],axis=1)*np.linalg.norm(ray,axis=1))
        rows = rows[separated]
        pose = poses[j]
        camera = candidates[rows] @ pose[:, :3].T + pose[:, 3]
        front = camera[:, 2] > 0
        rows, camera = rows[front], camera[front]
        projected = camera @ intrinsics[j].T
        uv = projected[:, :2] / projected[:, 2:]
        pixels = np.rint(uv).astype(np.int64)
        for dx, dy in offsets:
            x, y = pixels[:, 0]+dx, pixels[:, 1]+dy
            inside = (~confirmed[rows] & (x>=0) & (y>=0) & (x<lookup.shape[1]) & (y<lookup.shape[0]))
            ix = np.flatnonzero(inside)
            witness = lookup[y[ix], x[ix]]
            found = witness >= 0
            ix, witness = ix[found], witness[found]
            if not len(ix):
                continue
            k = rows[ix]
            xyz = positions[j][witness]
            # Check both cameras using the fused XYZ (which can differ from raw depth).
            a, b = reference_normals[k], normals[j][witness]
            same = (a*b).sum(axis=1) > normal_limit*np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
            for view, expected_z, expected_uv in ((i, ref_cam[k,2], ref_uv[k]),
                                                   (j, camera[ix,2], uv[ix])):
                p = poses[view]
                cam = xyz @ p[:, :3].T + p[:, 3]
                pix = cam @ intrinsics[view].T
                same &= np.abs(cam[:,2]-expected_z) < 0.01 * expected_z
                same &= np.linalg.norm(pix[:,:2]/np.maximum(pix[:,2:],1e-12)-expected_uv,axis=1) < 2
            confirmed[k[same]] = True
    return confirmed


def surface_intervals(depths, final_stage):
    """Conservative free-space bound: the nearest valid depth in a complete 3x3 patch."""
    intervals = {}
    kernel = np.ones((3, 3), np.uint8)
    for i, depth in depths.items():
        valid = np.isfinite(depth) & (depth > 0)
        near = cv2.erode(np.where(valid, depth, 0), kernel, borderType=cv2.BORDER_CONSTANT,
                         borderValue=0)
        confident = cv2.dilate((valid & final_stage[i]).astype(np.uint8), kernel)
        intervals[i] = np.where(confident, near, 0)
    return intervals


def free_space_conflicts(i, points, intervals, depths, final_stage, raster, poses, intrinsics, centers):
    """Count angularly distinct surface agreements and unobstructed rays past each point."""
    # Compare independent directions per point; consecutive frames do not get extra votes.
    votes = []
    cosine = np.cos(np.deg2rad(15))
    for j in intervals:
        pose = poses[j]
        camera = points @ pose[:, :3].T + pose[:, 3]
        rows = np.flatnonzero(camera[:, 2] > 0)
        projected = camera[rows] @ intrinsics[j].T
        x, y = np.rint(projected[:, :2] / projected[:, 2:]).astype(int).T
        h, w = intervals[j].shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        rows, x, y = rows[inside], x[inside], y[inside]
        z = camera[rows, 2]
        ballot = np.zeros(len(points), np.int8)
        same = final_stage[j][y, x] & (np.abs(depths[j][y, x] - z) < .01*z)
        ballot[rows[same]] = 1
        strong = np.zeros(len(points), bool)
        if j != i:
            strong[rows[same]] = raster[j][y[same], x[same]] >= 0
            ballot[rows[intervals[j][y, x] > 1.03*z]] = -1
        # A nearer observed surface may hide the candidate. It casts no negative vote.
        ray = centers[j] - points
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
        for prior, direction, prior_strong in votes:
            shared = np.flatnonzero(strong & prior_strong)
            strong[shared[np.einsum("ij,ij->i", ray[shared], direction[shared]) > cosine]] = False
            overlap = np.flatnonzero((ballot != 0) & (prior == ballot))
            dot = np.einsum("ij,ij->i", ray[overlap], direction[overlap])
            ballot[overlap[dot > cosine]] = 0
        if ballot.any() or strong.any():
            votes.append((ballot, ray.astype(np.float32), strong))
    support = np.zeros(len(points), np.int32)
    contradict = np.zeros_like(support)
    for ballot, _, strong in votes:
        support += ballot > 0
        support += strong
        contradict += ballot < 0
    return (contradict >= 3) & (contradict > 2 * support)


def fuse(depths, reference_masks, final_stage, images, poses, intrinsics, originals, K, source, cache,
         verify_fused_rescue=False, graph=None, edges=None, region_paths=None, objects=None, tracked=False,
         sam2_opts=None, verification=None):
    inverse = {i:np.linalg.inv(k) for i,k in intrinsics.items()}
    xyz, colors, normals = [], [], []
    raster, rescued, positions_by_view, normals_by_view = {}, {}, {}, {}
    boundary_positions = {}
    sam2_cfg = None
    track_masks = {}
    transfers = {}
    ground = None
    excluded = {}
    fusion_stats = {}
    gate_xyz, gate_rgb = [], []
    if tracked and region_paths is not None:
        from sam2_fusion import options, TrackMasks, independent_add, write_candidates, export_regions
        cfg = options(sam2_opts)
        if cfg["enabled"]:
            sam2_cfg = cfg
            track_masks = {i: TrackMasks(region_paths[i]) for i in depths}
            if cfg['remove_ground']:
                from ground_plane import detect_ground
                ground = detect_ground(objects, poses, intrinsics, depths)
                if ground is not None:
                    excluded = {i: ground.mask(z, poses[i], intrinsics[i]) for i, z in depths.items()}
                    skipped = sum(int((mask & (reference_masks[i] | final_stage[i])).sum())
                                  for i, mask in excluded.items())
                    print(f"[지면] 융합 후보 {skipped:,}개 제외", flush=True)
                else:
                    print("[지면] 등록점과 깊이에서 공통 지면을 확정하지 못해 전체 장면 처리", flush=True)
            from tracked_depth import refine_depths
            transfers = refine_depths(depths, reference_masks, final_stage, track_masks,
                                      objects, intrinsics, poses, images, source, cache, planar_depth_intervals,
                                      verification, excluded=excluded)
            print("[SAM2 융합] 추적 ID와 깊이 근거를 실제 융합에 적용", flush=True)
    if edges is not None:
        from multiview_boundaries import crosses_boundary
        near_boundary, mixed_depth = {}, {}
        def distinct(a,b):
            return (a>0) & (b>0) & (np.abs(a-b)>.01*np.minimum(a,b))
        for i,(horizontal,vertical) in edges.items():
            z = depths[i]
            # A rounded source sample next to a confirmed step can select either layer.
            dx = horizontal[:,:-1] & distinct(z[:,:-1],z[:,1:])
            dy = vertical[:-1] & distinct(z[:-1],z[1:])
            mixed = np.zeros(z.shape,bool)
            mixed[:,:-1] |= dx
            mixed[:,1:] |= dx
            mixed[:-1] |= dy
            mixed[1:] |= dy
            mixed_depth[i] = mixed
            near_boundary[i] = cv2.dilate((horizontal|vertical).astype(np.uint8),
                                          np.ones((7,7),np.uint8)).astype(bool)
    centers = {i:-poses[i][:,:3].T @ poses[i][:,3] for i in depths}
    normal_maps = {i:np.load(source/f"{i:06d}_normal.npy", mmap_mode="r") for i in depths}
    cosine = np.cos(np.deg2rad(15))
    interiors = {i:cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) > 2
                 for i, mask in originals.items()}
    for index, (i, depth) in enumerate(depths.items(), 1):
        transferred = transfers[i][0] if transfers else np.zeros(depth.shape, bool)
        candidates = final_stage[i] | reference_masks[i]
        if excluded:
            candidates &= ~excluded[i]
        y,x = np.nonzero(candidates | transferred)
        if not len(x):
            write_image(cache/f"{i:06d}_fused.png", np.zeros(depth.shape, np.uint8))
            write_image(cache/f"{i:06d}_recovered.png", np.zeros(depth.shape, np.uint8))
            xyz.append(np.empty((0,3),np.float64))
            colors.append(np.empty((0,3),np.float64))
            normals.append(np.empty((0,3),np.float64))
            if verify_fused_rescue:
                raster[i] = np.full(depth.shape,-1,np.int32)
                rescued[i] = np.empty(0,bool)
                positions_by_view[i], normals_by_view[i] = xyz[-1],normals[-1]
            if edges is not None:
                boundary_positions[i] = np.empty(0,bool), np.empty((0,3),np.float64)
            continue
        z = depth[y,x]
        if sam2_cfg is not None:
            ref_labels = track_masks[i].core[y,x]
            fusion_stats[i] = {"reference_candidates":len(x), "geometry_matches":0,
                               "low_confidence_votes":0, "track_conflict_votes":0,
                               "strict_region_votes":0}
            baseline_count = np.zeros(len(x),np.int32)
            baseline_wide = np.zeros(len(x),bool)
            region_count = np.zeros(len(x),np.uint8)
            region_rays = np.zeros((len(x),sam2_cfg['region_min_independent_views'],3),np.float32)
        P = poses[i]
        pixels = np.column_stack((x,y,np.ones_like(x)))
        world = ((pixels @ inverse[i].T)*z[:,None]-P[:,3]) @ P[:,:3]
        verified_far = transferred[y,x]
        rescue = ~reference_masks[i][y,x] & ~verified_far
        ref_fg, _ = silhouette_evidence(world, P, K, originals[i], interiors[i])
        eligible = rescue & ref_fg
        independent = np.zeros(len(z), bool)
        witnesses = []
        ray = centers[i]-world
        n = normal_maps[i][:,y,x].T @ P[:,:3]
        if transfers:
            n[verified_far] = transfers[i][1]
        n[(ray*n).sum(1)<0] *= -1
        count = np.zeros(len(z),np.int32)
        position_sum = world.copy()
        if edges is not None:
            excluded_sum = np.zeros_like(world)
            excluded_count = np.zeros(len(world),np.int32)
        wide = np.zeros(len(z),bool)
        for j, other in depths.items():
            if j == i:
                continue
            Q = poses[j]
            source_fg, background = silhouette_evidence(world, Q, K, originals[j], interiors[j])
            eligible &= ~background
            t = world @ Q[:,:3].T + Q[:,3]
            positive = np.flatnonzero(t[:,2]>0)
            uv = t[positive] @ intrinsics[j].T
            u,v = np.rint(uv[:,:2]/uv[:,2:]).astype(np.int64).T
            inside = (u>=0)&(v>=0)&(u<other.shape[1])&(v<other.shape[0])
            k,u,v = positive[inside],u[inside],v[inside]
            measured = other[v,u]
            ok = (measured>0)&(np.abs(measured-t[k,2])<0.01*t[k,2])
            k,u,v,measured = k[ok],u[ok],v[ok],measured[ok]
            back_world = ((np.column_stack((u,v,np.ones_like(u)))@inverse[j].T)*measured[:,None]-Q[:,3])@Q[:,:3]
            back = (back_world@P[:,:3].T+P[:,3])@intrinsics[i].T
            good = (np.abs(back[:,2]-z[k])<0.01*z[k]) & (np.linalg.norm(back[:,:2]/np.maximum(back[:,2:],1e-12)-pixels[k,:2],axis=1)<2)
            src_n = normal_maps[j][:,v,u].T @ Q[:,:3]
            src_n[((centers[j]-back_world)*src_n).sum(1)<0] *= -1
            good &= (src_n*n[k]).sum(1) > np.cos(np.deg2rad(10))
            if sam2_cfg is not None:
                # Only stage-3 verified and region-compatible source observations
                # may move or support a point. Unknown track IDs are not rejected.
                rows = np.flatnonzero(good)
                fusion_stats[i]["geometry_matches"] += len(rows)
                supported = final_stage[j][v[rows],u[rows]]
                fusion_stats[i]["low_confidence_votes"] += int((~supported).sum())
                rows = rows[supported]
                base_rows = rows[track_masks[j].compatible(ref_labels[k[rows]],u[rows],v[rows])]
                bk = k[base_rows]
                baseline_count[bk] += 1
                br = centers[j]-world[bk]
                baseline_wide[bk] |= np.abs((br*ray[bk]).sum(1)) < cosine*np.linalg.norm(br,axis=1)*np.linalg.norm(ray[bk],axis=1)
                known = ref_labels[k[rows]]>=0
                matching = track_masks[j].matching_track(ref_labels[k[rows]],u[rows],v[rows])
                compatible = (matching | ~known) if sam2_cfg['region_strict'] else track_masks[j].compatible(ref_labels[k[rows]],u[rows],v[rows])
                fusion_stats[i]["track_conflict_votes"] += int((~compatible).sum())
                rk = k[rows[matching]]
                rray = centers[j]-world[rk]
                rray /= np.maximum(np.linalg.norm(rray,axis=1,keepdims=True),1e-12)
                independent_add(region_rays,region_count,rk,rray,cosine)
                fusion_stats[i]['strict_region_votes'] += len(rk)
                good[:] = False
                good[rows[compatible]] = True
            final_supported = final_stage[j][v[good],u[good]]
            k = k[good]
            position_sum[k] += back_world[good]
            count[k] += 1
            if edges is not None and len(k):
                blocked = mixed_depth[j][v[good],u[good]]
                adjacent = near_boundary[i][y[k],x[k]]
                if adjacent.any():
                    projected = back[good][adjacent]
                    target_uv = projected[:,:2]/projected[:,2:]
                    blocked[adjacent] |= crosses_boundary(edges[i],x[k[adjacent]],y[k[adjacent]],target_uv)
                excluded_sum[k[blocked]] += back_world[good][blocked]
                excluded_count[k[blocked]] += 1
            r = centers[j]-world[k]
            separated = np.abs((r*ray[k]).sum(1)) < cosine*np.linalg.norm(r,axis=1)*np.linalg.norm(ray[k],axis=1)
            wide[k] |= separated
            hits = k[separated & final_supported & source_fg[k] & eligible[k] & ~independent[k]]
            if hits.size:
                # Test actual rays at each point. Nearby frames cannot cast two votes.
                witnessed = np.zeros(len(z), bool)
                witnessed[hits] = True
                for previous, previous_hits in witnesses:
                    both = hits[previous_hits[hits] & ~independent[hits]]
                    a, b = centers[previous]-world[both], centers[j]-world[both]
                    independent[both] |= np.abs((a*b).sum(1)) < cosine*np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
                witnesses.append((j, witnessed))
        keep = wide & (count>=2) & np.isfinite(n).all(1) & (np.linalg.norm(n,axis=1)>0.5)
        keep &= ~rescue | (eligible & independent)
        if sam2_cfg is not None and sam2_cfg['region_strict']:
            # Known tracks must have mutually separated witnesses of the same mask.
            # Unknown reference pixels remain a separate diagnostic population.
            region_ok = (ref_labels<0) | (region_count>=sam2_cfg['region_min_independent_views'])
            old_gate = baseline_wide & (baseline_count>=2) & ~rescue & np.isfinite(n).all(1) & (np.linalg.norm(n,axis=1)>0.5)
            gate_drop = old_gate & ~verified_far & ~(keep & region_ok)
            gate_xyz.append(world[gate_drop])
            gate_rgb.append(images[i][y[gate_drop],x[gate_drop]]/255.)
            fusion_stats[i]['region_gate_rejected'] = int(gate_drop.sum())
            keep &= region_ok
        # A transferred surface has separate photographic witnesses at its fixed Z.
        # Network confidence belongs to the original Z and cannot score this sample.
        keep |= verified_far
        recovered = keep & rescue
        recovery_image = np.zeros(depth.shape, np.uint8)
        recovery_image[y[recovered],x[recovered]] = 255
        write_image(cache/f"{i:06d}_recovered.png", recovery_image)
        accepted = np.zeros(depth.shape,np.uint8)
        accepted[y[keep],x[keep]] = 255
        write_image(cache/f"{i:06d}_fused.png", accepted)
        print(f"[다방향 융합] {index}/{len(depths)} frame {i}: {keep.sum():,}점", flush=True)
        positions = position_sum[keep]/(count[keep,None]+1)
        positions[rescue[keep]] = world[recovered]  # Keep the exact mask-verified position.
        positions[verified_far[keep]] = world[verified_far]
        if sam2_cfg is not None and sam2_cfg['region_strict']:
            positions[ref_labels[keep]<0] = world[keep & (ref_labels<0)]
        if edges is not None:
            # Keep the original geometric support tests. Only change the average of
            # already accepted positions, after the baseline recovery check.
            change = keep & ~rescue & ~verified_far & (excluded_count>0)
            if sam2_cfg is not None and sam2_cfg['region_strict']:
                change &= ref_labels>=0
            corrected = (position_sum[change]-excluded_sum[change]) / (
                1+count[change,None]-excluded_count[change,None])
            boundary_positions[i] = change[keep],corrected
        xyz.append(positions)
        colors.append(images[i][y[keep],x[keep]]/255)
        normals.append(n[keep])
        if verify_fused_rescue:
            lookup = np.full(depth.shape, -1, np.int32)
            lookup[y[keep],x[keep]] = np.arange(len(positions), dtype=np.int32)
            raster[i], rescued[i] = lookup, rescue[keep]
            positions_by_view[i], normals_by_view[i] = positions, normals[-1]
    if verify_fused_rescue:
        intervals = None if tracked else surface_intervals({i: depths[i] for i in raster}, final_stage)
        witness_raster = raster
        if transfers:
            witness_raster = {i:np.where(transfers[i][0], -1, lookup) for i,lookup in raster.items()}
        # The witness maps stay frozen: later frames see the very same first pass.
        for index, (i, lookup) in enumerate(raster.items()):
            candidate = rescued[i]
            retain = ~candidate
            retain[candidate] = fused_witnesses(i, xyz[index][candidate], normals[index][candidate],
                                                witness_raster, positions_by_view, normals_by_view,
                                                poses, intrinsics, centers)
            survivors = np.flatnonzero(candidate & retain)
            # With tracked masks, defer free-space deletions to photo-verified witnesses.
            if intervals is not None:
                for start in range(0, len(survivors), 4096):
                    rows = survivors[start:start+4096]
                    conflict = free_space_conflicts(i, xyz[index][rows], intervals, depths, final_stage, raster,
                                                    poses, intrinsics, centers)
                    retain[rows[conflict]] = False
            y, x = np.nonzero(lookup >= 0)
            accepted = np.zeros(lookup.shape, np.uint8)
            accepted[y[retain], x[retain]] = 255
            write_image(cache/f"{i:06d}_fused.png", accepted)
            accepted[y[~candidate], x[~candidate]] = 0
            write_image(cache/f"{i:06d}_recovered.png", accepted)
            xyz[index], colors[index], normals[index] = xyz[index][retain], colors[index][retain], normals[index][retain]
            if edges is not None:
                change,corrected = boundary_positions.pop(i)
                xyz[index][change[retain]] = corrected[retain[change]]
            remaining = np.count_nonzero(candidate & retain)
            print(f"[복구점 재검증] frame {i}: {remaining:,}/{candidate.sum():,} / "
                  f"빈 공간 관측으로 제외 {len(survivors)-remaining:,}", flush=True)
        if graph is not None:
            from visibility_pruning import prune
            frame_ids = list(raster)
            del positions_by_view, normals_by_view, raster, witness_raster, rescued, intervals
            prune(xyz, colors, normals, depths, reference_masks, images, poses, intrinsics,
                  frame_ids, graph, cache, edges, region_paths, objects, tracked=tracked)
            if sam2_cfg is not None:
                from sam2_fusion import filter_fused
                audit = cache/'sam2_fusion'
                write_candidates(audit/'region_gate_rejected.ply',gate_xyz,gate_rgb)
                surfaces = filter_fused(xyz, colors, normals, depths, reference_masks, final_stage,
                                        poses, intrinsics, frame_ids, track_masks, cache, sam2_cfg,
                                        fusion_stats, graph)
                from supported_patch import recover_supported_patches
                recover_supported_patches(xyz, colors, normals, depths, poses, intrinsics, frame_ids,
                                          track_masks, source, cache, images, transfers, surfaces, sam2_cfg,
                                          graph=graph, excluded=excluded)
                from tracked_planes import recover_tracked_planes
                recover_tracked_planes(xyz, colors, normals, depths, poses, intrinsics, frame_ids,
                                       track_masks, cache, images, transfers, surfaces, sam2_cfg,
                                       excluded=excluded, objects=objects)
                if ground is not None:
                    from ground_plane import remove_residual_ground
                    remove_residual_ground(ground, xyz, colors, normals, frame_ids, centers, cache, skipped)
                export_regions(cache,frame_ids,xyz,track_masks)
    if not xyz or not any(len(p) for p in xyz):
        raise ValueError("GoMVS: no masked surface passed multi-direction depth verification")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.concatenate(xyz))
    cloud.colors = o3d.utility.Vector3dVector(np.concatenate(colors))
    cloud.normals = o3d.utility.Vector3dVector(np.concatenate(normals))
    return cloud
