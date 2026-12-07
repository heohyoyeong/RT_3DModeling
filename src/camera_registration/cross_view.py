"""Check the same sparse world points against distant masks before publishing SfM."""
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def read_mask(path, shape):
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise OSError(path)
    return cv2.resize(raw, shape[::-1], interpolation=cv2.INTER_NEAREST) > 127


def project(xyz, pose, K, dist):
    if not len(xyz):
        return np.empty((0, 2)), np.empty(0, bool)
    uv, _ = cv2.projectPoints(xyz, pose[:, :3], pose[:, 3], K, dist)
    uv = uv.reshape(-1, 2)
    front = (xyz @ pose[2, :3] + pose[2, 3] > 0) & np.isfinite(uv).all(axis=1)
    return uv, front


def validate(folder, frames, masks, image, model, objects, poses, K, dist, opts, video_key):
    dest = folder / "diagnostics" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    anchors = sorted(objects)
    n = len(frames)
    width = max(1, n // 6)
    spans = {"start": (0, width), "middle": ((n-width)//2, (n-width)//2+width),
             "end": (n-width, n)}
    groups = {name: [i for i in anchors if lo <= i < hi] for name, (lo, hi) in spans.items()}
    shape = image(anchors[0]).shape[:2]
    observed = {}
    for im in model.images.values():
        if im.has_pose:
            i = int(Path(im.name).stem)
            observed[i] = {p.point3D_id: np.asarray(p.xy)-0.5 for p in im.points2D if p.has_point3D()}

    pools = {}
    rows = []
    issues = []
    for name, group in groups.items():
        pool = {}
        for i in group:
            mask = read_mask(masks[i], shape)
            y = np.where(mask.any(axis=1))[0]
            if not len(y):
                continue
            # Same lower 37% proxy used in the baseline diagnostic.
            cutoff = y.min() + 0.63*(y.max()-y.min())
            for pid, point in objects[i].items():
                if observed[i][pid][1] >= cutoff:
                    pool[pid] = point
        pools[name] = pool

    minimum = opts["cross_view_min_points"]
    threshold = opts["cross_view_min_inside_fraction"]
    for target, group in groups.items():
        if not group:
            issues.append(f"{target}: no registered anchor in window")
            continue
        picks = np.unique(np.linspace(0, len(group)-1, min(3, len(group))).round().astype(int))
        rates = {source: [] for source in pools}
        for idx in picks:
            i = group[idx]
            original = image(i)
            mask = read_mask(masks[i], shape)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            tolerant = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
            panels = [original]
            for source, pool in pools.items():
                ids = list(pool)
                xyz = np.asarray(list(pool.values()), dtype=np.float64).reshape(-1, 3)
                uv, front = project(xyz, poses[i], K, dist)
                h, w = shape
                on = front & (uv[:, 0] >= -0.49999) & (uv[:, 0] < w-0.5) & (uv[:, 1] >= -0.49999) & (uv[:, 1] < h-0.5)
                xy = np.rint(uv[on]).astype(int)
                x, y = xy.T
                hit = mask[y, x]
                near = tolerant[y, x]
                errors = [np.linalg.norm(uv[j]-observed[i][pid]) for j, pid in enumerate(ids)
                          if pid in observed[i] and front[j]]
                count = len(xy)
                fraction = near.mean() if count else None
                if count >= minimum and mask.any():
                    rates[source].append(float(fraction))
                rows.append(dict(source=source, target=target, frame=i, unique_points=len(ids),
                                 behind_or_invalid=int((~front).sum()), offscreen=int((front & ~on).sum()),
                                 in_image=count, inside=int(hit.sum()), outside=int(count-hit.sum()),
                                 inside_fraction=float(hit.mean()) if count else None,
                                 inside_2px_fraction=fraction, matching_observations=len(errors),
                                 median_observation_error_px=float(np.median(errors)) if errors else None))
                panel = original.copy()
                cv2.drawContours(panel, contours, -1, (255, 255, 0), 1)
                for pt, ok in zip(xy, hit):
                    color = (0, 230, 0) if ok else (0, 0, 255)
                    cv2.circle(panel, tuple(pt), 3, color, -1)
                cv2.putText(panel, f"{source} -> {i}: {hit.sum()}/{count}", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                panels.append(panel)
            path = dest / f"{target}_{i:06d}.jpg"
            if not cv2.imwrite(str(path), np.hstack(panels)):
                raise OSError(path)
        for source, values in rates.items():
            if source == target:
                continue
            if len(values) < min(2, len(picks)):
                issues.append(f"{source}->{target}: insufficient in-image evidence")
            elif np.median(values) < threshold:
                issues.append(f"{source}->{target}: median inside (2px) = {np.median(values):.3f}")
    if rows:
        with (dest / "cross_view.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    report = dict(video_key=video_key, accepted=not issues, reasons=issues, source_anchors=groups,
                  source_point_ids={k: list(map(int, v)) for k, v in pools.items()},
                  attempted_frames=n, registered_frames=len(poses), missing_frames=sorted(set(range(n))-poses.keys()),
                  mask_lower_fraction=0.37, tolerance_px=2, settings=opts)
    (dest / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if issues:
        raise ValueError(f"구간 간 희소점 검증 실패: {', '.join(issues)}. 결과: {dest}")
    print(f"[정합 검증] {dest}", flush=True)

