"""Recover low-texture interiors from a frozen set of tracked surface observations."""
import json
from collections import defaultdict

import cv2
import numpy as np

from sam2_fusion import classify, diverse_views, independent_add, project
from supported_patch import _directions, append_samples
from track_surfaces import _fit_plane


def _interiors(rgb, core, fused):
    # Narrow strips, texture edges and gaps between parts cannot seed a fill.
    blur = cv2.GaussianBlur(rgb, (3, 3), .7)
    contrast = (cv2.dilate(blur, None) - cv2.erode(blur, None)).max(axis=2)
    ids = core.astype(np.float32)
    smooth = (core >= 0) & (contrast < 10) & (cv2.erode(ids, None) == cv2.dilate(ids, None))
    _, components, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), connectivity=4)
    missing = np.bincount(components[fused == 0], minlength=len(stats))
    area = stats[:, cv2.CC_STAT_AREA]
    use = (area >= max(128, core.size // 250)) & (missing >= area * .2)
    use[0] = False
    return use[components] & (fused == 0)


def _fit(samples, centers, cfg):
    if len(samples) < 3:
        return None
    points = np.concatenate([row[1] for row in samples])
    footprint = np.concatenate([row[2] for row in samples])
    origins = np.concatenate([np.full(len(p), i) for i, p, _ in samples])
    fit = _fit_plane(points, 1.5 * footprint, np.random.default_rng(0))
    if fit is None:
        return None
    normal, offset, center, basis, use = fit
    if use.sum() < max(48, .35 * len(points)):
        return None
    frames, counts = np.unique(origins[use], return_counts=True)
    views = frames[counts >= 8]
    if len(views) < 3:
        return None
    rays = _directions(np.array([centers[i] for i in views]), center)
    if (rays @ rays.T).min() >= np.cos(np.deg2rad(cfg['min_angle_deg'])):
        return None
    local = (points[use] - center) @ basis.T
    boundary = cv2.convexHull(local.astype(np.float32)).reshape(-1, 2)
    return normal, offset, center + boundary @ basis


def _intersections(plane, mask, pose, camera, center):
    normal, offset, boundary = plane
    pixels, depth = project(boundary, pose, camera)
    if np.any(depth <= 0):
        return None
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull, np.rint(pixels).astype(np.int32), 1)
    y, x = np.nonzero(mask & (hull > 0))
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera).T @ pose[:, :3]
    facing = normal * np.sign(center @ normal + offset)
    cosine = rays @ facing
    valid = cosine < -.25 * np.linalg.norm(rays, axis=1)
    z = -abs(center @ normal + offset) / cosine[valid]
    return np.column_stack((x[valid], y[valid])), center + rays[valid] * z[:, None], facing


def _verify(i, label, xy, points, normal, measured, images, tracks, centers, poses, cameras, cfg):
    """Require independent depth observations, even when reference Z is unreliable."""
    required = cfg['region_min_independent_views']
    cosine = np.cos(np.deg2rad(cfg['min_angle_deg']))
    slots = np.zeros((len(points), required, 3), np.float32)
    votes = np.zeros(len(points), np.uint8)
    reference = _directions(centers[i], points)
    rgb = images[i][xy[:, 1], xy[:, 0]].astype(np.int16)
    for j, track in tracks.items():
        if i == j or label not in track.index:
            continue
        rows = np.flatnonzero(votes < required)
        if not len(rows):
            break
        uv, z = project(points[rows], poses[j], cameras[j])
        h, w = track.core.shape
        inside = (z > 0) & (uv[:, 0] >= 1) & (uv[:, 0] <= w-2) & (uv[:, 1] >= 1) & (uv[:, 1] <= h-2)
        if not inside.any():
            continue
        x, y = np.rint(uv[inside]).astype(np.int32).T
        rows, z = rows[inside], z[inside]
        depth = measured[j]
        match = track.contains(label, x, y) & (track.core[y, x] >= 0)
        match &= abs(depth[y, x] - z) < .02*z
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            match &= abs(depth[y+dy, x+dx] - z) < .03*z
        match &= abs(rgb[rows] - images[j][y, x]).max(axis=1) < 24
        rows = rows[match]
        rays = _directions(centers[j], points[rows])
        dot = (rays * reference[rows]).sum(axis=1)
        use = (dot < np.cos(np.deg2rad(3))) & (dot > np.cos(np.deg2rad(80))) & (rays @ normal > .2)
        independent_add(slots, votes, rows[use], rays[use], cosine)
    return votes >= required


def _observed_rays(objects, poses, cameras, depths):
    """Only use features actually observed in each depth camera."""
    observations = []
    for i, depth in depths.items():
        if not objects[i]:
            continue
        uv, z = project(np.asarray(list(objects[i].values())), poses[i], cameras[i])
        h, w = depth.shape
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w-1) & (uv[:, 1] >= 0) & (uv[:, 1] < h-1)
        x, y = np.rint(uv[inside]).astype(np.int32).T
        far = np.zeros(depth.shape, np.float32)
        np.maximum.at(far, (y, x), z[inside])
        observations.append((cameras[i] @ poses[i], cv2.dilate(far, None)))
    return observations


def _sparse_visibility(points, observations, margin):
    """A registered feature seen through a proposed sheet contradicts that sheet."""
    keep = np.ones(len(points), bool)
    for projection, far in observations:
        h, w = far.shape
        u, v, d = projection[:, :3] @ points.T + projection[:, 3:]
        rows = np.flatnonzero((d > 0) & (u >= 0) & (u < (w-1)*d) & (v >= 0) & (v < (h-1)*d))
        x = np.rint(u[rows] / d[rows]).astype(np.int32)
        y = np.rint(v[rows] / d[rows]).astype(np.int32)
        keep[rows] &= far[y, x] <= d[rows] * (1 + margin)
    return keep


def recover_tracked_planes(xyz, colors, normals, depths, poses, cameras, frame_ids,
                           tracks, cache, images, transfers, surfaces, cfg, *, objects, excluded=None):
    centers = {i: -poses[i][:, :3].T @ poses[i][:, 3] for i in frame_ids}
    masks, candidates, measured = {}, {}, {}
    labels = set()
    for idx, i in enumerate(frame_ids):
        mask = cv2.imread(str(cache / f'{i:06d}_fused.png'), cv2.IMREAD_GRAYSCALE)
        if mask is None or np.count_nonzero(mask) != len(xyz[idx]):
            raise ValueError(f'Final point raster does not match frame {i}')
        masks[i] = mask
        pending = _interiors(images[i], tracks[i].core, mask)
        if cfg['target_track_ids']:
            y, x = np.nonzero(pending)
            pending[y, x] &= tracks[i].selected(cfg['target_track_ids'], x, y)
        z = depths[i].copy()
        if excluded:
            z[excluded[i]] = 0
        if transfers:
            z[transfers[i][0]] = 0
        removed = cache / 'free_space_deletions' / f'{i:06d}.npz'
        if removed.is_file():
            with np.load(removed) as data:
                x, y = data['origin_xy'].T
            z[y, x] = 0
        measured[i] = z
        candidates[i] = pending & (z > 0)
        labels.update(np.unique(tracks[i].core[candidates[i]]))

    # Use primary observations only. A nested part can support its enclosing
    # mask, but a newly interpolated point must never vote for another plane.
    samples = defaultdict(list)
    for idx, i in enumerate(frame_ids):
        track = tracks[i]
        y, x = np.nonzero(masks[i])
        recovered = cv2.imread(str(cache / f'{i:06d}_recovered.png'), cv2.IMREAD_GRAYSCALE)
        if recovered is None:
            raise OSError(f'Missing recovery mask for frame {i}')
        rows = np.flatnonzero((track.core[y, x] >= 0) & (recovered[y, x] == 0) & (measured[i][y, x] > 0))
        focal = np.sqrt(cameras[i][0, 0] * cameras[i][1, 1])
        for label in labels.intersection(track.index):
            hit = rows[track.contains(label, x[rows], y[rows])]
            if len(hit) < 8:
                continue
            # Bound each camera's influence when only one view has dense texture.
            if len(hit) > 1024:
                hit = hit[np.linspace(0, len(hit)-1, 1024, dtype=int)]
            samples[label].append((i, xyz[idx][hit], measured[i][y[hit], x[hit]] / focal))
    planes = {label: _fit(group, centers, cfg) for label, group in samples.items()}
    counts = {}
    observations = _observed_rays(objects, poses, cameras, depths) if any(planes.values()) else []
    vetoed = 0
    for idx, i in enumerate(frame_ids):
        core = tracks[i].core
        additions = []
        for label in np.unique(core[candidates[i]]):
            plane = planes.get(label)
            if plane is None:
                continue
            proposal = _intersections(plane, candidates[i] & (core == label), poses[i], cameras[i], centers[i])
            if proposal is None:
                continue
            xy, points, normal = proposal
            x, y = xy.T
            z = points @ poses[i][2, :3] + poses[i][2, 3]
            # Preserve closer objects and contradicting, reliable depth layers.
            observed = surfaces[i][1][y, x]
            possible = ((measured[i][y, x] >= .96*z) &
                        ((observed == 0) | (abs(observed-z) <= cfg['support_tolerance']*z)))
            xy, points = xy[possible], points[possible]
            good = _verify(i, label, xy, points, normal, measured, images, tracks, centers, poses, cameras, cfg)
            if not good.any():
                continue
            xy, points = xy[good], points[good]
            views = diverse_views(i, points, centers, cfg['max_validation_views'])
            _, neg, _, conflict = classify(points, np.full(len(points), label), i, views, poses,
                                           cameras, tracks, surfaces, centers, cfg)
            keep = (neg < cfg['min_negative_views']) & ~conflict
            if keep.any():
                additions.append((xy[keep], points[keep], np.broadcast_to(normal, (keep.sum(), 3))))
        if additions:
            xy, points, normal = map(np.concatenate, zip(*additions))
            visible = _sparse_visibility(points, observations, cfg['depth_margin'])
            vetoed += int((~visible).sum())
            if visible.any():
                append_samples(xyz, colors, normals, idx, i, cache, masks[i], images[i],
                               xy[visible], points[visible], normal[visible])
                counts[i] = int(visible.sum())
    report_path = cache / 'sam2_fusion' / 'summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report.update(tracked_plane_points=sum(counts.values()), tracked_plane_views=counts,
                  tracked_plane_sparse_conflicts=vetoed,
                  final_points=sum(map(len, xyz)))
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"[추적 평면 복구] {len(counts)}개 시점에서 {sum(counts.values()):,}점 추가", flush=True)
