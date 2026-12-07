"""Automatic image regions for checking transfers of sparse depth evidence."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch


POLICY = "sam2_region_votes_v1"


def automatic_regions(images, folder, model_id, device):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf

    folder.mkdir(parents=True, exist_ok=True)
    maps = {}
    generator = None
    misses = 0
    for frame, rgb in images.items():
        digest = hashlib.sha256(f"{POLICY}|{model_id}|{rgb.shape}".encode())
        digest.update(np.ascontiguousarray(rgb))
        path = folder / f"{frame:06d}_{digest.hexdigest()}.png"
        labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        if labels is None or labels.shape != rgb.shape[:2] or labels.dtype != np.uint16:
            if generator is None:
                model = build_sam2_hf(model_id, device=str(device)).eval()
                generator = SAM2AutomaticMaskGenerator(model, points_per_batch=16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                proposals = generator.generate(rgb)
            labels = np.zeros(rgb.shape[:2], np.uint16)
            # Preserve nested parts within larger proposals. Zero means unknown.
            for label, proposal in enumerate(sorted(proposals, key=lambda p: -p["area"]), 1):
                labels[proposal["segmentation"]] = label
            del proposals
            with NamedTemporaryFile(dir=folder, suffix=".png", delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                if not cv2.imwrite(str(pending), labels):
                    raise OSError(pending)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
            misses += 1
        # Pixels directly on an unstable contour cast no vote.
        kernel = np.ones((3, 3), np.uint8)
        rim = cv2.erode(labels, kernel) != cv2.dilate(labels, kernel)
        labels[rim] = 0
        maps[frame] = labels
    print(f"[SAM2 자동 영역] 생성 {misses}, 캐시 {len(images)-misses}", flush=True)
    return maps


def sample_labels(world, pose, camera, labels):
    h, w = labels.shape
    cam = world @ pose[:, :3].T + pose[:, 3]
    pix = cam @ camera.T
    uv = pix[:, :2] / np.maximum(cam[:, 2:], 1e-12)
    valid = (cam[:, 2] > 0) & (uv >= 0).all(axis=1) & (uv <= [w-1, h-1]).all(axis=1)
    x, y = np.rint(uv[valid]).astype(int).T
    result = np.zeros(len(world), np.uint16)
    result[valid] = labels[y, x]
    return result


class RegionGuidance:
    def __init__(self, images, folder, model_id, device, poses, intrinsics, objects):
        self.maps = automatic_regions(images, folder, model_id, device)
        self.poses = poses
        self.intrinsics = intrinsics
        self.centers = {}
        self.tracks = {}
        for i, labels in self.maps.items():
            pose = poses[i]
            self.centers[i] = -pose[:, :3].T @ pose[:, 3]
            ids = np.array(sorted(objects[i]), dtype=np.int64)
            xyz = np.array([objects[i][k] for k in ids]).reshape(-1, 3)
            self.tracks[i] = ids, sample_labels(xyz, pose, intrinsics[i], labels)

    def votes(self, i, views, pixels, depths, anchors):
        """Test the proposed depth against its own three observed supporting tracks."""
        pose = self.poses[i]
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(self.intrinsics[i]).T
        world = (rays * depths[:, None] - pose[:, 3]) @ pose[:, :3]
        same = np.zeros(len(world), np.int16)
        split = np.zeros_like(same)
        prior = []
        for j in (i, *views):
            ids, labels = self.tracks[j]
            if not len(ids):
                continue
            idx = np.minimum(np.searchsorted(ids, anchors), len(ids)-1)
            observed = (ids[idx] == anchors).all(axis=1)
            a = labels[idx]
            rows = np.flatnonzero(observed & (a[:, 0] != 0) & (a == a[:, :1]).all(axis=1))
            label = sample_labels(world[rows], self.poses[j], self.intrinsics[j], self.maps[j])
            vote = np.zeros(len(world), np.int8)
            known = label != 0
            vote[rows[known]] = np.where(label[known] == a[rows[known], 0], 1, -1)
            ray = self.centers[j] - world
            ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-10)
            for prev, direction in prior:
                overlap = np.flatnonzero((vote != 0) & (vote == prev))
                dot = np.einsum("ij,ij->i", ray[overlap], direction[overlap])
                vote[overlap[dot > np.cos(np.deg2rad(15))]] = 0
            if vote.any():
                prior.append((vote, ray.astype(np.float32)))
                same += vote > 0
                split += vote < 0
        return same, split
