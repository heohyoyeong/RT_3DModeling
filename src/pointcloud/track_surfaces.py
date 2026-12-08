"""Bounded plane hypotheses from registered sparse tracks inside SAM2 masks."""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from visibility_pruning import on_image, project


@dataclass
class Surface:
    label: int
    normal: np.ndarray
    offset: float
    origin: np.ndarray
    basis: np.ndarray
    outline: np.ndarray
    support_frames: tuple
    n_tracks: int
    residual: float
    masks: object


def _collect_tracks(objects, labels, cameras, poses, track_masks):
    groups = defaultdict(lambda: defaultdict(list))
    xyz = {}
    for frame, core in labels.items():
        ids = np.fromiter(objects[frame], dtype=np.int64)
        if not len(ids):
            continue
        points = np.asarray(list(objects[frame].values()))
        uv, depth = project(points, poses[frame], cameras[frame])
        visible = on_image(uv, depth, core.shape)
        ids, points, uv, depth = ids[visible], points[visible], uv[visible], depth[visible]
        x, y = np.rint(uv).astype(int).T
        xyz.update(zip(ids, points))
        focal = np.sqrt(cameras[frame][0, 0] * cameras[frame][1, 1])
        masks = track_masks[frame] if track_masks is not None else None
        # Interior IDs store the most specific mask. A track observed inside a
        # nested part can also support its parent; rims cannot seed a surface.
        for label in (masks.ids if masks is not None else np.unique(core[y, x])):
            if label < 0:
                continue
            if masks is None:
                inside = core[y, x] == label
            else:
                # A child boundary does not invalidate observations in the
                # interior of its parent. Exclude only this mask's own rim.
                bits = masks.bits[masks.index[int(label)]]
                mask = np.unpackbits(bits, axis=1, count=core.shape[1])
                interior = cv2.erode(mask, np.ones((3, 3), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
                inside = interior[y, x] != 0
            for key, pixel_width in zip(ids[inside], depth[inside] / focal):
                groups[int(label)][key].append((frame, pixel_width))
    return groups, xyz


def _fit_plane(points, tolerance, rng):
    """Score three-track hypotheses in units of each track's pixel footprint."""
    size = len(points)
    triples = rng.integers(size, size=(384, 3))
    a, b, c = points[triples].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    length = np.linalg.norm(normal, axis=1)
    good = length > np.median(tolerance)**2
    if not good.any():
        return None
    normal = normal[good] / length[good, None]
    offset = -(normal * a[good]).sum(axis=1)
    sample = rng.choice(size, min(2048, size), replace=False)
    error = abs(points[sample] @ normal.T + offset) / tolerance[sample, None]
    score = np.maximum(0., 1. - error**2).sum(axis=0)
    best = np.argmax(score)
    chosen = abs(points @ normal[best] + offset[best]) <= tolerance
    for _ in range(3):
        if chosen.sum() < 12:
            return None
        center = points[chosen].mean(axis=0)
        _, singular, axes = np.linalg.svd(points[chosen] - center, full_matrices=False)
        # Collinear features do not constrain a plane's roll.
        width = singular[1] / np.sqrt(chosen.sum())
        if width < 4*np.median(tolerance[chosen]):
            return None
        normal = axes[2]
        offset = -normal @ center
        chosen = abs(points @ normal + offset) <= tolerance
    return normal, offset, center, axes[:2], chosen


def build_surfaces(objects, labels, cameras, poses, track_masks=None):
    groups, xyz = _collect_tracks(objects, labels, cameras, poses, track_masks)
    centers = {i: -p[:, :3].T @ p[:, 3] for i, p in poses.items()}
    rng = np.random.default_rng(0)
    surfaces = []
    for label, tracks in sorted(groups.items()):
        keys = [k for k, seen in tracks.items() if len(seen) >= 2]
        if len(keys) < 12:
            continue
        points = np.asarray([xyz[k] for k in keys])
        footprints = np.asarray([np.median([s for _, s in tracks[k]]) for k in keys])
        # Repeated feature detections separated by a fraction of a pixel are
        # one spatial vote. The tolerances scale with the registered scene.
        cell = max(float(np.median(footprints)), np.finfo(float).eps)
        _, unique = np.unique(np.floor((points - points.min(0))/cell).astype(np.int64),
                              axis=0, return_index=True)
        unique.sort()
        minimum = max(12, int(np.ceil(.15*len(unique))))
        while len(unique) >= minimum:
            pts = points[unique]
            fit = _fit_plane(pts, 1.5*footprints[unique], rng)
            if fit is None:
                break
            normal, offset, center, basis, chosen = fit
            if chosen.sum() < minimum:
                break
            members = unique[chosen]
            unique = unique[~chosen]
            observations = defaultdict(int)
            for row in members:
                for frame, _ in tracks[keys[row]]:
                    observations[frame] += 1
            frames = tuple(sorted(frame for frame, count in observations.items() if count >= 3))
            if len(frames) < 2:
                continue
            rays = center - np.array([centers[f] for f in frames])
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            if np.min(np.abs(rays @ rays.T)) > np.cos(np.deg2rad(3)):
                continue
            xy = (points[members] - center) @ basis.T
            # Sparse Z can be uncertain along the triangulating rays. Extend
            # support only to observed tracks whose pixels admit a common point
            # on the fitted plane in multiple images. Keep the fit itself fixed.
            extension = []
            for row in np.flatnonzero(abs(points @ normal + offset) > 1.5*footprints):
                seen = tracks[keys[row]]
                X = points[row]
                # Intersect each observation ray with the plane, then test that
                # single intersection against the other original track sightings.
                frame_ids = [f for f, _ in seen]
                C = np.asarray([centers[f] for f in frame_ids])
                rays_to_x = X-C
                den = rays_to_x @ normal
                if not np.all(abs(den) > 1e-8):
                    continue
                fraction = -(C @ normal + offset)/den
                if not np.all((fraction > .95) & (fraction < 1.05)):
                    continue
                proposal = np.median(C+rays_to_x*fraction[:,None],axis=0)
                errors = []
                for f in frame_ids:
                    uv, depths = project(np.stack((X, proposal)), poses[f], cameras[f])
                    errors.append(np.linalg.norm(uv[1]-uv[0]) if min(depths)>0 else np.inf)
                if max(errors) <= 1.5:
                    extension.append((proposal-center) @ basis.T)
            if extension:
                xy = np.vstack((xy,extension))
            hull = ConvexHull(xy)
            residual = float(np.sqrt(np.mean((points[members] @ normal + offset)**2)))
            surfaces.append(Surface(label, normal, float(offset), center, basis, xy[hull.vertices],
                                    frames, len(members), residual, track_masks))
    return surfaces


def surface_candidates(model, i, labels, camera, pose, near, eligible):
    """Yield same-region ray intersections inside the measured world-space outline."""
    y, x = np.nonzero(eligible & (labels >= 0) & np.isfinite(near) & (near > 0))
    if not len(x):
        return
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera).T @ pose[:, :3]
    center = -pose[:, :3].T @ pose[:, 3]
    for surface in model:
        if surface.masks is None:
            same = labels[y, x] == surface.label
        else:
            masks = surface.masks[i]
            if surface.label not in masks.index:
                continue
            same = masks.contains(surface.label, x, y)
        rows = np.flatnonzero(same)
        if not len(rows):
            continue
        denom = rays[rows] @ surface.normal
        distance = np.divide(-(center @ surface.normal + surface.offset), denom,
                             out=np.zeros_like(denom), where=abs(denom) > 1e-6)
        forward = (distance >= .8 * near[y[rows], x[rows]])
        rows, distance = rows[forward], distance[forward]
        if not len(rows):
            continue
        local = (center - surface.origin + rays[rows]*distance[:, None]) @ surface.basis.T
        # Test the actual 3D support polygon; a projected bounding box would
        # extrapolate onto unsupported surfaces behind the tracked mask.
        h = surface.outline
        edge = np.roll(h, -1, axis=0) - h
        inside = np.ones(len(rows), bool)
        for start, delta in zip(h, edge):
            inside &= (local[:, 0] - start[0])*delta[1] <= (local[:, 1] - start[1])*delta[0]
        if inside.any():
            rows = rows[inside]
            normals = np.broadcast_to(surface.normal, (len(rows), 3)).astype(np.float32)
            yield surface, y[rows]*near.shape[1]+x[rows], distance[inside].astype(np.float32), normals
