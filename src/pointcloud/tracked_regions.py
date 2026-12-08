"""Map saved SAM2 video tracks from raw frames to registered depth pixels."""
import json
from pathlib import Path

import cv2
import numpy as np


def completed_run(output, video_key, frame_count, model_id):
    root = output / "segmentation" / "auto_tracking"
    name = json.loads((root / "latest.json").read_text(encoding="utf-8"))["run"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("SAM2 추적 결과 경로가 올바르지 않습니다")
    run = root / name
    meta = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if (meta.get("video_key"), meta.get("frame_count"), meta.get("model_id")) != (
            video_key, frame_count, model_id):
        raise ValueError("SAM2 추적 결과와 현재 입력 영상·모델이 일치하지 않습니다")
    return run


def interior_ids(masks, ids, shape):
    """Use the most specific nested mask; abstain at rims and conflicting overlaps."""
    owner = np.full(shape, -1, np.int32)
    uncertain = np.zeros(shape, bool)
    kernel = np.ones((5, 5), np.uint8)
    regions = dict(zip(ids, masks))
    for obj, mask in sorted(regions.items(), key=lambda item: cv2.countNonZero(item[1]), reverse=True):
        area = cv2.countNonZero(mask)
        if not area:
            continue
        inside = mask != 0
        for parent in np.unique(owner[inside]):
            if parent >= 0 and np.count_nonzero(mask & regions[parent]) < .95 * area:
                uncertain |= inside & (owner == parent)
        owner[inside] = obj
        rim = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel,
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
        uncertain |= rim != 0
    owner[uncertain] = -1
    return owner


def registered_mask(run, frame, camera, shape, K, dist, reg_shape):
    h, w = shape
    reg_h, reg_w = reg_shape
    source = run / "masks" / f"{frame:06d}.npz"
    with np.load(source, allow_pickle=False) as data:
        raw_h, raw_w = map(int, data["shape"])
        ids, packed = data["ids"], data["masks"]
    if (min(raw_h, raw_w) < 1 or packed.shape != (len(ids), raw_h, (raw_w + 7)//8)
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError(f"SAM2 추적 마스크 형식 오류: {source}")
    # K maps the resized distorted input; camera includes the GoMVS crop and scale.
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, camera, (w, h), cv2.CV_32FC1)
    mx = (mx + .5) * (raw_w / reg_w) - .5
    my = (my + .5) * (raw_h / reg_h) - .5
    masks = np.empty((len(ids), h, w), np.uint8)
    for row, bits in enumerate(packed):
        raw = np.unpackbits(bits, axis=1, count=raw_w)
        masks[row] = cv2.remap(raw, mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return ids, masks, interior_ids(masks, ids, shape)


def registered_regions(run, registration, cameras, depths, folder):
    folder.mkdir(exist_ok=True)
    with np.load(registration) as reg:
        K, dist = reg["K"], reg["distortion"]
        reg_shape = tuple(map(int, reg["image_hw"]))
    paths = {}
    for frame, camera in cameras.items():
        shape = depths[frame].shape
        ids, masks, core = registered_mask(run, frame, camera, shape, K, dist, reg_shape)
        paths[frame] = folder / f"{frame:06d}.npz"
        np.savez_compressed(paths[frame], ids=ids, masks=np.packbits(masks, axis=2),
                            core_ids=core, shape=shape)
    return paths
