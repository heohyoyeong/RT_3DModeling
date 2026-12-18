"""Cross-session multi-view depth recovery and harmonization for merged TSDF."""
from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

from pointcloud.metric_scene import erode_depth_edges, sky_mask


def encode_mm(depth_m):
    """Quantize metric depth (m) to uint16 millimeters to bound RAM across large merges."""
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    out = np.zeros(depth_m.shape, dtype=np.uint16)
    out[valid] = np.rint(np.clip(depth_m[valid], 0.0, 65.535) * 1000.0).astype(np.uint16)
    return out


def decode_mm(depth_u16):
    """Convert uint16 millimeter depth map back to float32 meters."""
    return depth_u16.astype(np.float32) * np.float32(1e-3)


def select_neighbors(poses, session_ids, max_neighbors=16, max_dist=6.0):
    """Select diverse multi-session and same-session neighbor views with baseline and overlap."""
    n = len(poses)
    centers = np.array([-poses[k][:, :3].T @ poses[k][:, 3] for k in range(n)], dtype=np.float64)
    forwards = np.array([poses[k][2, :3] for k in range(n)], dtype=np.float64)
    session_ids = np.asarray(session_ids)
    neighbors = []
    cross_quota = max_neighbors // 2
    for k in range(n):
        dists = np.linalg.norm(centers - centers[k], axis=1)
        cos_ang = forwards @ forwards[k]
        valid = (np.arange(n) != k) & (dists > 0.20) & (dists < max_dist) & (cos_ang > 0.35)
        cand = np.flatnonzero(valid)
        if not len(cand):
            neighbors.append([])
            continue
        # Score favors frontal alignment and a practical 0.4–3.5 m triangulation baseline.
        baseline_score = np.exp(-0.5 * ((dists[cand] - 1.4) / 1.4) ** 2)
        score = cos_ang[cand] * (0.4 + 0.6 * baseline_score)
        is_cross = session_ids[cand] != session_ids[k]
        cross_idx = cand[is_cross][np.argsort(-score[is_cross])]
        same_idx = cand[~is_cross][np.argsort(-score[~is_cross])]
        picked = list(cross_idx[:cross_quota])
        need_same = max_neighbors - len(picked)
        picked.extend(same_idx[:need_same])
        if len(picked) < max_neighbors and len(cross_idx) > cross_quota:
            extra = max_neighbors - len(picked)
            picked.extend(cross_idx[cross_quota:cross_quota + extra])
        neighbors.append([int(j) for j in picked])
    return neighbors


@torch.inference_mode()
def recover_and_harmonize(poses, K_list, verified_mm, raw_cand_mm, session_ids, skies=None,
                          max_depth_m=9.5, log_every=200, progress=None):
    """Recover corroborated raw-depth gaps and harmonize small cross-session offsets."""
    n = len(poses)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    neighbors = select_neighbors(poses, session_ids)
    session_arr = np.asarray(session_ids)
    ray_cache = {}

    same_shape = n > 0 and len({v.shape for v in verified_mm}) == 1
    gpu_resident = False
    ver_gpu = raw_gpu = None
    if device.type == "cuda" and same_shape:
        h0, w0 = verified_mm[0].shape
        bytes_needed = 2 * n * h0 * w0 * 2
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes > bytes_needed + 3_000_000_000:
            ver_gpu = torch.empty((n, 1, h0, w0), device=device, dtype=torch.float16)
            raw_gpu = torch.empty((n, 1, h0, w0), device=device, dtype=torch.float16)
            for s in range(0, n, 64):
                e = min(s + 64, n)
                ver_gpu[s:e, 0] = torch.as_tensor(
                    np.stack([decode_mm(v) for v in verified_mm[s:e]]), device=device, dtype=torch.float16
                )
                raw_gpu[s:e, 0] = torch.as_tensor(
                    np.stack([decode_mm(r) for r in raw_cand_mm[s:e]]), device=device, dtype=torch.float16
                )
            gpu_resident = True
            if progress is None:
                print(f"[Depth Recovery] GPU-resident ({n}x{h0}x{w0}, {bytes_needed / 1e6:.0f} MB VRAM)", flush=True)

    def get_rays(shape, K):
        key = (shape, K.tobytes())
        if key not in ray_cache:
            h, w = shape
            yy, xx = np.indices((h, w), dtype=np.float32)
            pts = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
            rays = pts @ np.linalg.inv(K).astype(np.float32).T
            ray_cache[key] = torch.as_tensor(rays, device=device, dtype=torch.float32)
        return ray_cache[key]

    merged_mm = []
    verified_before = 0
    recovered_total = 0
    harmonized_total = 0
    verified_after = 0

    for k in range(n):
        if gpu_resident:
            ver_k = ver_gpu[k, 0].float()
            raw_k = raw_gpu[k, 0].float()
        else:
            ver_k = torch.as_tensor(decode_mm(verified_mm[k]), device=device, dtype=torch.float32)
            raw_k = torch.as_tensor(decode_mm(raw_cand_mm[k]), device=device, dtype=torch.float32)

        h, w = ver_k.shape
        ver_mask = ver_k > 0.0
        has_ver = bool(ver_mask.any().item())
        verified_before += int(ver_mask.sum().item())

        neigh = neighbors[k]
        cand_mask = (~ver_mask) & (raw_k > 0.0)
        has_cand = bool(cand_mask.any().item())

        if not neigh or not (has_ver or has_cand):
            final_np = ver_k.cpu().numpy()
            if skies is not None and skies[k] is not None:
                final_np = erode_depth_edges(final_np, sky=skies[k])
            merged_mm.append(encode_mm(final_np))
            verified_after += int((final_np > 0.0).sum())
            continue

        query_flat = torch.where(ver_mask, ver_k, raw_k).reshape(-1)
        rays = get_rays((h, w), K_list[k])
        pose = poses[k]

        if gpu_resident:
            by_shape = {(h, w): neigh}
        else:
            by_shape = {}
            for j in neigh:
                by_shape.setdefault(verified_mm[j].shape, []).append(j)

        z_list, dirz_list, verj_list, rawj_list = [], [], [], []
        trans_list, along_list, cross_list = [], [], []
        for shape_j, group in by_shape.items():
            hj, wj = shape_j
            src = np.stack([poses[j] for j in group])
            rot = src[:, :, :3] @ pose[:, :3].T
            shift = src[:, :, 3] - rot @ pose[:, 3]
            rotation = torch.as_tensor(rot, device=device, dtype=torch.float32)
            translation = torch.as_tensor(shift, device=device, dtype=torch.float32)[:, None, :]
            direction = rays @ rotation.transpose(1, 2)
            points = direction * query_flat.reshape(1, -1, 1) + translation
            K_j = torch.as_tensor(np.stack([K_list[j].T for j in group]), device=device, dtype=torch.float32)
            projected = points @ K_j
            z_j = projected[:, :, 2]
            uv = projected[:, :, :2] / z_j.clamp_min(0.01).unsqueeze(2)
            grid = torch.stack(
                [(uv[:, :, 0] + 0.5) * (2.0 / wj) - 1.0, (uv[:, :, 1] + 0.5) * (2.0 / hj) - 1.0],
                dim=-1,
            ).reshape(len(group), h, w, 2)

            if gpu_resident:
                maps = torch.cat([ver_gpu[group], raw_gpu[group]], dim=1).float()
            else:
                maps = torch.as_tensor(
                    np.stack([np.stack([decode_mm(verified_mm[j]), decode_mm(raw_cand_mm[j])]) for j in group]),
                    device=device,
                    dtype=torch.float32,
                )
            sampled = grid_sample(maps, grid, mode="nearest", padding_mode="zeros", align_corners=False)

            unit = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
            axial = (translation * unit).sum(-1)
            transverse = ((translation ** 2).sum(-1) - axial ** 2).clamp_min(0.0).sqrt()
            along = (points * unit).sum(-1)

            z_list.append(z_j)
            dirz_list.append(direction[:, :, 2])
            verj_list.append(sampled[:, 0].flatten(1))
            rawj_list.append(sampled[:, 1].flatten(1))
            trans_list.append(transverse)
            along_list.append(along)
            cross_list.append(torch.as_tensor(session_arr[group] != session_arr[k], device=device, dtype=torch.bool))

        z_j = torch.cat(z_list, dim=0)
        dir_z = torch.cat(dirz_list, dim=0).clamp_min(0.0)
        ver_j = torch.cat(verj_list, dim=0)
        raw_j = torch.cat(rawj_list, dim=0)
        transverse = torch.cat(trans_list, dim=0)
        along = torch.cat(along_list, dim=0)
        is_cross = torch.cat(cross_list, dim=0)[:, None]

        out = ver_k.clone()

        # Part A: recover gap pixels (verified == 0, raw_cand > 0) with multi-view parallax and no free-space conflict.
        if has_cand:
            cand_flat = cand_mask.reshape(-1)
            usable = (z_j > 0.15) & (transverse > along * 0.012)
            tol = 0.035 * z_j + 0.03
            ag_ver = usable & (ver_j > 0.0) & ((ver_j - z_j).abs() <= tol)
            ag_raw = usable & (raw_j > 0.0) & ((raw_j - z_j).abs() <= tol)
            ag_any = ag_ver | ag_raw
            conflict = usable & (ver_j > z_j + 0.05 * z_j + 0.06)

            sup_ver = ag_ver.sum(0)
            sup_any = ag_any.sum(0)
            conf_cnt = conflict.sum(0)
            has_parallax = (ag_any & (transverse > along * 0.025)).any(0)

            accept = (
                cand_flat
                & has_parallax
                & (conf_cnt <= 1)
                & (sup_any >= 2 * conf_cnt)
                & (((sup_ver >= 1) & (sup_any >= 2)) | (sup_any >= 3))
            )
            if accept.any():
                neigh_depth = torch.where(ag_ver, ver_j, raw_j)
                delta = ((neigh_depth - z_j) * dir_z * ag_any).sum(0) / (sup_any + 1.0)
                delta = delta.clamp(-0.04 * query_flat, 0.04 * query_flat)
                rec = torch.where(accept, (query_flat + delta).clamp(0.30, max_depth_m), 0.0).reshape(h, w)
                rec_np = rec.cpu().numpy()
                neighbors_3x3 = cv2.boxFilter((rec_np > 0.0).astype(np.uint8), -1, (3, 3), normalize=False)
                rec_np[neighbors_3x3 < 4] = 0.0
                rec_mask = rec_np > 0.0
                if rec_mask.any():
                    recovered_total += int(rec_mask.sum())
                    rec_t = torch.as_tensor(rec_np, device=device, dtype=torch.float32)
                    out = torch.where(rec_t > 0.0, rec_t, out)

        # Part B: gently pull already-verified pixels toward agreeing cross-session verified surfaces.
        if has_ver and is_cross.any():
            ver_flat = ver_mask.reshape(-1)
            cross_usable = is_cross & (z_j > 0.15) & (transverse > along * 0.010) & (ver_j > 0.0)
            cross_ag = cross_usable & ((ver_j - z_j).abs() <= 0.04 * z_j + 0.05)
            c_cnt = cross_ag.sum(0)
            has_cross = ver_flat & (c_cnt > 0)
            if has_cross.any():
                c_delta = 0.4 * ((ver_j - z_j) * dir_z * cross_ag).sum(0) / c_cnt.clamp_min(1)
                c_delta = torch.where(has_cross, c_delta.clamp(-0.08, 0.08), 0.0).reshape(h, w)
                out = torch.where(ver_mask, (out + c_delta).clamp_min(0.10), out)
                harmonized_total += int(has_cross.sum().item())

        final_np = out.cpu().numpy()
        if skies is not None and skies[k] is not None:
            final_np = erode_depth_edges(final_np, sky=skies[k])
        merged_mm.append(encode_mm(final_np))
        verified_after += int((final_np > 0.0).sum())

        if progress is not None:
            progress.update(25.0 + 10.0 * (k + 1) / n, f"깊이 복구 {k + 1}/{n}")
        elif log_every and ((k + 1) % log_every == 0 or k + 1 == n):
            print(
                f"[Depth Recovery] {k + 1}/{n} recovered +{recovered_total:,}px, harmonized {harmonized_total:,}px",
                flush=True,
            )

    if gpu_resident:
        del ver_gpu, raw_gpu
        torch.cuda.empty_cache()

    stats = dict(
        verified_before=int(verified_before),
        recovered_pixels=int(recovered_total),
        harmonized_pixels=int(harmonized_total),
        verified_after=int(verified_after),
        max_depth_m=float(max_depth_m),
        gpu_resident=gpu_resident,
    )
    return merged_mm, stats


def prepare_merged_depths(poses, frames, scale, raster=None, max_depth_m=9.5, progress=None):
    """Load cached per-session depths in parallel, mask sky/edges, and run GPU recovery."""
    session_map = {}
    session_ids = []
    for w, _ in frames:
        if w.name not in session_map:
            session_map[w.name] = len(session_map)
        session_ids.append(session_map[w.name])

    def load_frame(k):
        w, i = frames[k]
        with np.load(w.depths / f"{i:06d}.npz") as source:
            K = source["K"].copy()
            if not np.allclose(source["pose"], w.P[np.searchsorted(w.ids, i)]):
                raise ValueError("Depth map and registered camera differ")
            raw_depth = source["depth"] * scale[k]
            in_range = source["in_range"].astype(bool)
            stage_conf = source["stage_confidence"]
        ver = (np.load(w.verified / f"{i:06d}.npy") * scale[k]).astype(np.float32)
        cand_ok = (
            in_range
            & np.isfinite(raw_depth)
            & (raw_depth > 0.30)
            & (raw_depth < max_depth_m)
            & (stage_conf[2] >= 0.15)
            & (stage_conf.min(axis=0) >= 0.08)
        )
        raw_cand = np.where(cand_ok, raw_depth, 0.0).astype(np.float32)
        sky = None
        if raster is not None:
            rgb, valid_mask = raster(w, i, ver.shape, K)
            sky = sky_mask(rgb, K, poses[k], dilate_px=1) | (~valid_mask)
            ver = np.where(sky, np.float32(0.0), ver)
            raw_cand = erode_depth_edges(raw_cand, sky=sky)
        return K, encode_mm(ver), encode_mm(raw_cand), sky

    workers = min(8, os.cpu_count() or 4)
    start = 5 if len(session_map) == 1 else 22
    loaded = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(load_frame, range(len(frames))):
            loaded.append(item)
            if progress is not None:
                progress.update(start + (25 - start) * len(loaded) / len(frames),
                                f"깊이·영상 로드 {len(loaded)}/{len(frames)}")

    K_list = [item[0] for item in loaded]
    verified_mm = [item[1] for item in loaded]
    raw_cand_mm = [item[2] for item in loaded]
    skies = [item[3] for item in loaded] if raster is not None else None
    del loaded

    merged_mm, stats = recover_and_harmonize(
        poses, K_list, verified_mm, raw_cand_mm, session_ids, skies=skies,
        max_depth_m=max_depth_m, progress=progress,
    )
    if raster is not None:
        from mesh.ai_depth_refine import smooth_depths_with_normals

        merged_mm, smooth_stats = smooth_depths_with_normals(
            frames, K_list, merged_mm, skies=skies, progress=progress
        )
        stats["normal_smooth"] = smooth_stats
        stats["verified_after"] = int(sum(int(np.count_nonzero(m)) for m in merged_mm))
    return merged_mm, K_list, stats
