"""GoMVS depth + Omnidata normal inference and metric multi-view cache builder."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gc
import os
from pathlib import Path
import sys
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from common.progress import StageProgress

warnings.filterwarnings("ignore", message=".*torch\\.meshgrid.*")
WEIGHTS = ROOT.parents[1] / "input" / "weights"
REVISION = "3ff3c51603480247e39889496c6a2caaaa00fe95"


def supported_tracks(graph, objects, poses, min_angle=3):
    """Collect SfM track IDs seen across >= 3 views with triangulation parallax."""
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
    cos_limit = np.cos(np.deg2rad(min_angle))
    for track, rays in sightings.items():
        if len(rays) >= 3:
            rays = np.asarray(rays)
            if np.min(np.abs(rays @ rays.T)) <= cos_limit:
                supported.add(track)
    return supported


def tensor_image(rgb, device):
    return torch.from_numpy(rgb).permute(2, 0, 1).to(device, torch.float32).div_(255)


def normal_maps(graph, images, cache, device, batch_size=8, progress=None):
    """Run batched Omnidata DPT surface normal inference and return/save normals."""
    for p in (str(ROOT / "omnidata_timm"), str(ROOT / "omnidata/omnidata_tools/torch")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from modules.midas.dpt_depth import DPTDepthModel
    from modules.midas.vit import activations

    model = DPTDepthModel(backbone="vitb_rn50_384", num_channels=3, pretrained_backbone=False)

    class CheckpointMetadata:
        pass

    path = WEIGHTS / "omnidata_dpt_normal_v2.ckpt"
    if path.stat().st_size != 1947430960:
        raise ValueError(f"Omnidata 법선 가중치 파일이 불완전합니다: {path}")
    with torch.serialization.safe_globals(
        [(CheckpointMetadata, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint")]
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    del state, checkpoint
    model.eval().to(device)

    frames = list(graph)
    normals_mem = {}
    if not frames:
        activations.clear()
        return normals_mem

    h, w = images[frames[0]].shape[:2]
    scale = 384 / max(h, w)
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    left, top = (384 - sw) // 2, (384 - sh) // 2
    pad_b, pad_r = 384 - sh - top, 384 - sw - left

    def prep_one(frame):
        small = cv2.resize(images[frame], (sw, sh), interpolation=cv2.INTER_AREA)
        net_input = cv2.copyMakeBorder(small, top, pad_b, left, pad_r, cv2.BORDER_REPLICATE)
        return torch.from_numpy(net_input).permute(2, 0, 1).float().div_(255.0)

    def save_one(frame, arr16):
        np.save(cache / f"{frame:06d}_normal.npy", arr16)

    workers = min(8, os.cpu_count() or 4)
    bs = batch_size
    idx = 0
    save_pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while idx < len(frames):
            chunk_frames = frames[idx:idx + bs]
            batch = torch.stack([prep_one(f) for f in chunk_frames]).to(device, non_blocking=True)
            try:
                out = model(batch).clamp(0, 1)
                out = out[:, :, top:top + sh, left:left + sw] * 2.0 - 1.0
                norm = F.normalize(F.interpolate(out, (h, w), mode="bilinear", align_corners=False), dim=1)
                arrs = norm.cpu().numpy()
                del out, norm, batch
            except torch.cuda.OutOfMemoryError:
                del batch
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                continue
            for f, arr in zip(chunk_frames, arrs):
                arr16 = arr.astype(np.float16)
                normals_mem[f] = arr16
                save_pending.append(pool.submit(save_one, f, arr16))
                if len(save_pending) >= 16:
                    save_pending.pop(0).result()
            idx += len(chunk_frames)
            if progress is not None:
                progress.update(10.0 + 10.0 * idx / len(frames), f"Omnidata 법선 {idx}/{len(frames)}")
        for fut in save_pending:
            fut.result()
    activations.clear()
    return normals_mem


def projections(ids, poses, intrinsics, device):
    matrices = np.zeros((1, len(ids), 2, 4, 4), np.float32)
    for i, frame in enumerate(ids):
        matrices[0, i, 0, :3] = poses[frame]
        matrices[0, i, 0, 3, 3] = 1
        matrices[0, i, 1, :3, :3] = intrinsics[frame]
    stages = {}
    for stage, divisor in enumerate((4, 2, 1), start=1):
        scaled = matrices.copy()
        scaled[:, :, 1, :2] /= divisor
        stages[f"stage{stage}"] = torch.from_numpy(scaled).to(device)
    return stages


def registered_views(graph, K, shape, load, size):
    """Load, rectify, and resize registered views in parallel."""
    h, w = shape

    def one(i):
        rgb, mask = load(i)
        y, x = np.nonzero(mask)
        left, top, cw, ch = 0, 0, w, h
        if len(x):
            fraction = min(1.0, 1.25 * max((np.ptp(x) + 1) / w, (np.ptp(y) + 1) / h))
            cw, ch = max(1, round(w * fraction)), max(1, round(h * fraction))
            left = int(np.clip((x.min() + x.max() + 1 - cw) // 2, 0, w - cw))
            top = int(np.clip((y.min() + y.max() + 1 - ch) // 2, 0, h - ch))
        crop = np.s_[top:top + ch, left:left + cw]
        im = cv2.resize(rgb[crop], size, interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mask[crop].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        ratios = np.asarray(size) / [cw, ch]
        camera = K.copy()
        camera[:2, 2] -= [left, top]
        camera[:2] *= ratios[:, None]
        camera[:2, 2] += (ratios - 1) / 2
        return i, im, mk, camera, mask

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, list(graph)))

    images, masks, intrinsics, originals = {}, {}, {}, {}
    for i, im, mk, cam, orig in results:
        images[i], masks[i], intrinsics[i], originals[i] = im, mk, cam, orig
    return images, masks, intrinsics, originals


def infer_view(net, rgb, proj, normal, lo, hi, mask, size, features=None):
    values = torch.linspace(lo, hi, 192, device=normal.device)[None]
    out = net(rgb, proj, values, normal, features=features)
    target_hw = (size[1], size[0])
    conf_stages = []
    for s in (1, 2, 3):
        c = out[f"stage{s}"]["photometric_confidence"]
        if tuple(c.shape[-2:]) != target_hw:
            c = F.interpolate(c[:, None], size=target_hw, mode="bilinear", align_corners=False)[:, 0]
        conf_stages.append(c[0])
    z = out["depth"][0].cpu().numpy()
    confidence = torch.stack(conf_stages, dim=0).cpu().numpy()
    del out, conf_stages
    valid = mask & np.isfinite(z) & np.isfinite(confidence).all(axis=0) & (z >= lo) & (z <= hi)
    depth = np.where(valid, z, np.float32(0.0))
    scores = np.where(valid, confidence, np.float32(0.0))
    return depth, scores, valid


@torch.inference_mode()
def _reconstruct(graph, objects, poses, K, shape, load, opts, cache):
    gomvs_root = str(ROOT / "GoMVS")
    if gomvs_root not in sys.path:
        sys.path.insert(0, gomvs_root)
    from models.GoMVSNet import GoMVS
    from pointcloud.metric_scene import capture_bounds, fuse_capture

    prog = StageProgress("pointcloud")
    prog.update(0.0, f"영상 {len(graph)}장 준비", force=True)

    device = torch.device("cuda", opts["gpu_index"])
    thresholds = np.asarray(opts["stage_confidence_thresholds"], dtype=np.float32)
    if thresholds.shape != (3,) or not np.all((thresholds >= 0) & (thresholds <= 1)):
        raise ValueError("stage_confidence_thresholds requires three probabilities in stage order")
    torch.cuda.set_device(device)
    scale = min(1, opts["max_image_size"] / max(shape))
    size = tuple(max(32, int(v * scale) // 32 * 32) for v in reversed(shape))
    images, masks, intrinsics, _ = registered_views(graph, K, shape, load, size)
    prog.update(10.0, "Omnidata 법선 추론", force=True)

    normals_mem = normal_maps(graph, images, cache, device, progress=prog)
    torch.cuda.empty_cache()

    net = GoMVS(ndepths=[48, 32, 8], depth_interals_ratio=[4, 1, 0.25], mode="test")
    net.load_state_dict(torch.load(WEIGHTS / "gomvs_tnt.ckpt", map_location="cpu", weights_only=True)["model"])
    net.eval().to(device)

    # Neighboring depth jobs share source frames. Reuse exact FP32 features
    # within this run only, with space reserved for the stereo cost volumes.
    free_bytes, _ = torch.cuda.mem_get_info(device)
    feature_bytes = size[0] * size[1] * (8 + 16 // 4 + 32 // 16) * 4
    capacity = min(16, max(0, free_bytes - 6_000_000_000) // feature_bytes)

    @lru_cache(maxsize=capacity)
    def features_for(j):
        return net.feature(tensor_image(images[j], device).contiguous()[None])

    def save_depth(i, z, scores, in_range):
        conf = scores.prod(axis=0)
        photo = in_range & np.all(scores > thresholds[:, None, None], axis=0)
        np.savez(
            cache / f"{i:06d}.npz",
            depth=z,
            confidence=conf,
            stage_confidence=scores,
            stage_thresholds=thresholds,
            in_range=in_range,
            photo_pass=photo,
            K=intrinsics[i],
            pose=poses[i],
        )
        d = np.where(in_range, z, np.float32(0.0))
        fs = in_range & (scores[2] > thresholds[2]) & np.isfinite(scores).all(axis=0)
        return i, d, photo, fs

    supported = supported_tracks(graph, objects, poses, min_angle=3)
    depths, reference_masks, final_stage = {}, {}, {}
    pending = []
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as save_pool:
        for index, (i, sources) in enumerate(graph.items(), 1):
            ids = [i, *sources]
            lo, hi = capture_bounds(objects[i], poses[i], supported, opts["scene_depth_limit_m"])
            features = [features_for(j) for j in ids]
            normal = torch.from_numpy(normals_mem[i]).to(device, dtype=torch.float32)[None]
            proj = projections(ids, poses, intrinsics, device)
            z_i, scores_i, range_i = infer_view(net, None, proj, normal, lo, hi, masks[i], size, features)
            del features, normal, proj
            pending.append(save_pool.submit(save_depth, i, z_i, scores_i, range_i))
            if len(pending) >= 8:
                fi, d, photo, fs = pending.pop(0).result()
                depths[fi], reference_masks[fi], final_stage[fi] = d, photo, fs
            prog.update(20.0 + 45.0 * index / len(graph), f"GoMVS 깊이 {index}/{len(graph)}")
        for fut in pending:
            fi, d, photo, fs = fut.result()
            depths[fi], reference_masks[fi], final_stage[fi] = d, photo, fs

    features_for.cache_clear()
    del net, features_for
    torch.cuda.empty_cache()

    cloud = fuse_capture(
        depths, reference_masks, final_stage, images, poses, intrinsics, graph,
        cache, cache, objects, opts["scene_depth_limit_m"],
        progress=prog, normals_mem=normals_mem,
    )
    prog.done(f"{len(cloud.points):,}점")
    return cloud


def fuse_cached(graph, poses, K, shape, load, opts, source, cache, objects):
    """Reuse cached GoMVS depths and Omnidata normals and re-run metric fusion."""
    from pointcloud.metric_scene import fuse_capture

    prog = StageProgress("pointcloud", cached_depth=True)
    prog.update(0.0, f"캐시 재사용 ({source.name}, {len(graph)}시점)", force=True)

    with np.load(source / f"{next(iter(graph)):06d}.npz") as first:
        size = first["depth"].shape[::-1]
    images, masks, intrinsics, _ = registered_views(graph, K, shape, load, size)
    thresholds = np.asarray(opts["stage_confidence_thresholds"], dtype=np.float32)

    def load_cached(i):
        with np.load(source / f"{i:06d}.npz") as data:
            z, scores = data["depth"], data["stage_confidence"]
            if (z.shape != size[::-1] or scores.shape != (3, *z.shape)
                    or not np.allclose(data["K"], intrinsics[i]) or not np.allclose(data["pose"], poses[i])):
                raise ValueError(f"프레임 {i}의 깊이 캐시와 현재 카메라가 일치하지 않습니다.")
            valid = masks[i] & data["in_range"] & np.isfinite(z) & (z > 0)
            d = np.where(valid, z, np.float32(0.0))
            rm = valid & (scores > thresholds[:, None, None]).all(axis=0)
            fs = valid & (scores[2] > thresholds[2]) & np.isfinite(scores).all(axis=0)
        return i, d, rm, fs

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = list(pool.map(load_cached, list(graph)))

    depths, reference_masks, final_stage = {}, {}, {}
    for i, d, rm, fs in loaded:
        depths[i], reference_masks[i], final_stage[i] = d, rm, fs
    cloud = fuse_capture(
        depths, reference_masks, final_stage, images, poses, intrinsics, graph,
        source, cache, objects, opts["scene_depth_limit_m"], progress=prog,
    )
    prog.done(f"{len(cloud.points):,}점")
    return cloud


def reconstruct(graph, objects, poses, K, shape, load, opts, cache):
    # Use the same camera raster for every depth map in a run, including
    # after a memory retry. Geometric tolerances and view count stay fixed.
    requested = opts["max_image_size"]
    sizes = [requested, *(s for s in (1024, 896, 768, 640, 512, 448, 384, 320) if s < requested)]
    for side in sizes:
        try:
            return _reconstruct(
                graph, objects, poses, K, shape, load, dict(opts, max_image_size=side), cache
            )
        except torch.cuda.OutOfMemoryError:
            if side == sizes[-1]:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[GoMVS] CUDA 메모리 부족 ({side}px). 다음 해상도로 점군 단계를 다시 시도합니다.", flush=True)
