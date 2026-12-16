"""Omnidata AI surface-normal-guided depth smoothing on verified/recovered depth maps."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pointcloud.metric_scene import erode_depth_edges


@torch.inference_mode()
def normal_guided_depth_smooth(
    depths_mm,
    normal_paths,
    K_list,
    ai_masks=None,
    skies=None,
    iters=16,
    angle_deg=22.0,
    lam_val=0.45,
    max_drift_m=0.025,
    progress=None,
):
    """Refine per-frame depth maps on GPU using Omnidata surface normals while preserving sharp edges."""
    from mesh.depth_recovery import decode_mm, encode_mm

    n = len(depths_mm)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    cos_cut = float(np.cos(np.deg2rad(angle_deg)))

    offsets = [
        (0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
        (0, 2, 0.7), (0, -2, 0.7), (2, 0, 0.7), (-2, 0, 0.7),
        (0, 3, 0.45), (0, -3, 0.45), (3, 0, 0.45), (-3, 0, 0.45),
    ]
    max_pad = 3
    ray_cache = {}

    def get_rays_grid(shape, K):
        key = (shape, K.tobytes())
        if key not in ray_cache:
            h, w = shape
            yy, xx = np.indices((h, w), dtype=np.float32)
            r = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=0)
            ray_cache[key] = torch.as_tensor(r, device=device, dtype=torch.float32)
        return ray_cache[key]

    out_mm = list(depths_mm)
    smoothed_frames = 0
    groups = {}
    for k in range(n):
        p = normal_paths[k]
        if p is not None and Path(p).is_file():
            groups.setdefault(depths_mm[k].shape, []).append(k)

    done = 0
    total_todo = sum(len(v) for v in groups.values())
    for shape, idxs in groups.items():
        h, w = shape
        bs = 8 if h * w > 450_000 else 16
        for start in range(0, len(idxs), bs):
            batch_idx = idxs[start:start + bs]
            b = len(batch_idx)
            z0_np = np.stack([decode_mm(depths_mm[k]) for k in batch_idx])
            with ThreadPoolExecutor(max_workers=min(8, b)) as pool:
                nrm_np = np.stack(list(pool.map(lambda k: np.load(normal_paths[k]), batch_idx)))

            z0 = torch.as_tensor(z0_np, device=device, dtype=torch.float32)
            nrm = torch.as_tensor(nrm_np, device=device, dtype=torch.float32)
            nrm = nrm / torch.linalg.vector_norm(nrm, dim=1, keepdim=True).clamp_min(1e-6)
            rays = torch.stack([get_rays_grid(shape, K_list[k]) for k in batch_idx])

            valid = z0 > 0.25
            denom = (nrm * rays).sum(dim=1)
            safe_den = torch.where(denom.abs() > 0.15, denom, torch.where(denom >= 0, 0.15, -0.15))
            sigma_z = 0.03 * z0 + 0.025
            inv_2sz2 = 1.0 / (2.0 * sigma_z * sigma_z)

            if ai_masks is not None:
                ai_b = torch.as_tensor(np.stack([ai_masks[k] for k in batch_idx]), device=device, dtype=torch.bool)
                lam = torch.where(ai_b, 0.20, float(lam_val))
                z_lo = torch.where(ai_b, z0 - 0.06, z0 - float(max_drift_m)).clamp_min(0.25)
                z_hi = torch.where(ai_b, z0 + 0.06, z0 + float(max_drift_m))
            else:
                lam = torch.full_like(z0, float(lam_val))
                z_lo = (z0 - float(max_drift_m)).clamp_min(0.25)
                z_hi = z0 + float(max_drift_m)

            z = z0.clone()
            v_pad = F.pad(valid.float(), (max_pad, max_pad, max_pad, max_pad), value=0.0) > 0.5
            n_pad = F.pad(nrm, (max_pad, max_pad, max_pad, max_pad), value=0.0)
            r_pad = F.pad(rays, (max_pad, max_pad, max_pad, max_pad), value=0.0)

            nbr_data = []
            for dy, dx, wb in offsets:
                ys = max_pad + dy
                xs = max_pad + dx
                nq = n_pad[:, :, ys:ys + h, xs:xs + w]
                rq = r_pad[:, :, ys:ys + h, xs:xs + w]
                vq = v_pad[:, ys:ys + h, xs:xs + w]
                ndot = (nrm * nq).sum(dim=1)
                ratio = ((nrm * rq).sum(dim=1) / safe_den).clamp(0.65, 1.35)
                ok_geom = valid & vq & (denom.abs() > 0.15) & (ndot > cos_cut)
                nbr_data.append((dy, dx, wb, ok_geom, ratio))

            for _ in range(iters):
                z_pad = F.pad(z, (max_pad, max_pad, max_pad, max_pad), value=0.0)
                num = lam * z0
                den = torch.where(valid, lam, torch.ones_like(lam))
                for dy, dx, wb, ok_geom, ratio in nbr_data:
                    ys = max_pad + dy
                    xs = max_pad + dx
                    zq = z_pad[:, ys:ys + h, xs:xs + w]
                    z_pred = zq * ratio
                    dz = z_pred - z
                    ok = ok_geom & ((zq - z).abs() < 0.20 * z + 0.08)
                    w_ij = torch.where(ok, wb * torch.exp(-(dz * dz) * inv_2sz2), torch.zeros_like(z))
                    num = num + w_ij * z_pred
                    den = den + w_ij
                z_next = num / den
                z = torch.where(valid, z_next.clamp(z_lo, z_hi), torch.zeros_like(z))

            z_res = z.cpu().numpy()
            for bi, k in enumerate(batch_idx):
                arr = z_res[bi]
                if skies is not None and skies[k] is not None:
                    arr = erode_depth_edges(arr, rel_thresh=0.05, abs_thresh=0.08, sky=skies[k])
                out_mm[k] = encode_mm(arr)
                smoothed_frames += 1

            done += b
            if progress is not None:
                progress.update(35.0 + 9.0 * done / max(total_todo, 1), f"법선 기반 깊이 평탄화 {done}/{total_todo}")

    return out_mm, dict(smoothed_frames=int(smoothed_frames), max_drift_m=float(max_drift_m))


def smooth_depths_with_normals(frames, K_list, merged_mm, skies=None, progress=None):
    """Apply Omnidata normal-guided smoothing to all cached frames."""
    normal_paths = [w.depths / f"{int(i):06d}_normal.npy" for w, i in frames]
    return normal_guided_depth_smooth(merged_mm, normal_paths, K_list, skies=skies, progress=progress)
