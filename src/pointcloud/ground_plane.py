"""Conservative ground removal in the registered scene's coordinate system."""
import json
from dataclasses import dataclass

import cv2
import numpy as np

from track_surfaces import _fit_plane


@dataclass
class GroundPlane:
    normal: np.ndarray
    offset: float
    tolerance: float

    def contains(self, xyz, normals=None, center=None):
        height = xyz @ self.normal - self.offset
        near = np.abs(height) <= self.tolerance
        if normals is not None:
            # Vertical faces at ground level can belong to feet or wheels.
            aligned = np.abs(normals @ self.normal)
            length = np.linalg.norm(normals, axis=-1)
            near &= aligned > np.cos(np.deg2rad(25)) * length
            if center is not None:
                # A small tilt of the reconstructed floor accumulates positional
                # error with range. Extend only for closely aligned samples and
                # cap the upper band to protect elevated horizontal surfaces.
                distance = np.linalg.norm(xyz - center, axis=1)
                parallel = aligned > np.cos(np.deg2rad(15)) * length
                near |= parallel & (height < 2*self.tolerance) & (abs(height) < .025*distance)
        return near

    def mask(self, depth, pose, camera):
        """Exclude only measured ground interiors. Keep depth steps and contact rims."""
        center = -pose[:, :3].T @ pose[:, 3]
        a, b, c = np.linalg.inv(camera).T @ pose[:, :3] @ self.normal
        y, x = np.ogrid[:depth.shape[0], :depth.shape[1]]
        height = center @ self.normal - self.offset + depth * (a*x + b*y + c)
        ground = (depth > 0) & (np.abs(height) <= self.tolerance)
        return cv2.erode(ground.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def detect_ground(objects, poses, intrinsics, depths):
    """Require a broad lower support plane corroborated by multiple depth maps."""
    frames = sorted(depths)
    tracks = {key: p for i in frames for key, p in objects[i].items()}
    if len(frames) < 4 or len(tracks) < 60:
        return None
    points = np.asarray(list(tracks.values()))
    points = points[np.isfinite(points).all(axis=1)]
    sample = np.concatenate([depths[i][::8, ::8].ravel() for i in frames])
    sample = sample[np.isfinite(sample) & (sample > 0)]
    if len(points) < 60 or not len(sample):
        return None

    # The reconstruction has arbitrary scale. Fit in units of typical scene depth,
    # then express the exclusion band in units of camera height above the plane.
    tolerance = np.full(len(points), .006 * np.median(sample))
    fit = _fit_plane(points, tolerance, np.random.default_rng(0))
    if fit is None or fit[-1].mean() < .2:
        return None
    normal, _, origin, _, _ = fit
    views = np.stack([poses[i] for i in frames])
    centers = -np.einsum("nji,nj->ni", views[:, :, :3], views[:, :, 3])
    if np.median((centers - origin) @ normal) < 0:
        normal = -normal
    heights = (centers - origin) @ normal
    height = np.median(heights)
    # An upright camera's image y axis points down. Reject walls, ceilings,
    # planes between cameras and planes with substantial structure underneath.
    if height <= 0 or heights.min() < .25 * height or np.median(-views[:, 1, :3] @ normal) < .5:
        return None
    signed = (points - origin) @ normal
    if np.mean(signed < -.05 * height) > .05 or np.mean(signed > .08 * height) < .05:
        return None
    plane = GroundPlane(normal, float(origin @ normal), float(.015 * height))
    samples = np.linspace(0, len(frames)-1, min(12, len(frames)), dtype=int)
    confirmed = 0
    for index in samples:
        i = frames[index]
        ground = plane.mask(depths[i], poses[i], intrinsics[i])
        h, w = ground.shape
        bottom = ground[2*h//3:]
        if (bottom[:, :w//3].mean() > .25 and bottom[:, 2*w//3:].mean() > .25
                and bottom.mean() > ground[:h//3].mean() + .25):
            confirmed += 1
    return plane if confirmed > len(samples) / 2 else None


def remove_residual_ground(plane, xyz, colors, normals, frame_ids, centers, cache, skipped):
    """Check contact rims and reconstructed samples after positions are finalized."""
    removed = 0
    for idx, i in enumerate(frame_ids):
        keep = ~plane.contains(xyz[idx], normals[idx], centers[i])
        if keep.all():
            continue
        removed += int((~keep).sum())
        for name in ('fused', 'recovered'):
            path = cache / f'{i:06d}_{name}.png'
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise OSError(path)
            if name == 'fused':
                y, x = np.nonzero(image)
            image[y[~keep], x[~keep]] = 0
            if not cv2.imwrite(str(path), image):
                raise OSError(path)
        xyz[idx], colors[idx], normals[idx] = xyz[idx][keep], colors[idx][keep], normals[idx][keep]
    path = cache / 'sam2_fusion' / 'summary.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    report['ground_plane'] = dict(normal=plane.normal.tolist(), offset=plane.offset, tolerance=plane.tolerance,
                                  skipped_candidates=skipped, removed_points=removed)
    report['final_points'] = sum(map(len, xyz))
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
