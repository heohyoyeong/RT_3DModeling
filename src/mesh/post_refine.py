"""Post-mesh geometric refinement: edge-preserving denoise, plane snap, hole fill, and QA."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import grid_sample

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _face_adjacency(faces, num_verts):
    """Return bidirectional (fa, fb) arrays of edge-adjacent triangles."""
    if not len(faces):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    f_id = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    keys = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * num_verts + np.maximum(e[:, 0], e[:, 1])
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    sf = f_id[order]
    same = sk[:-1] == sk[1:]
    a = sf[:-1][same]
    b = sf[1:][same]
    ok = a != b
    a, b = a[ok], b[ok]
    return np.concatenate([a, b]), np.concatenate([b, a])


def _extract_boundary_loops(faces, num_verts):
    """Extract closed boundary vertex loops and all undirected edge keys."""
    if not len(faces) or not num_verts:
        return [], np.empty(0, dtype=np.int64), 0
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    keys = np.minimum(directed[:, 0], directed[:, 1]).astype(np.int64) * num_verts + np.maximum(
        directed[:, 0], directed[:, 1]
    )
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    n = len(sk)
    is_unique = np.ones(n, dtype=bool)
    is_unique[:-1] &= sk[:-1] != sk[1:]
    is_unique[1:] &= sk[:-1] != sk[1:]
    open_edges = directed[order[is_unique]]
    all_keys = sk[np.r_[True, sk[1:] != sk[:-1]]]
    if not len(open_edges):
        return [], all_keys, 0

    verts, inv = np.unique(open_edges, return_inverse=True)
    inv = inv.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(open_edges), dtype=np.int8), inv.T), shape=(len(verts), len(verts)))
    n_comp, labels = connected_components(graph, directed=False)

    out_deg = np.bincount(inv[:, 0], minlength=len(verts))
    in_deg = np.bincount(inv[:, 1], minlength=len(verts))

    comp_order = np.argsort(labels, kind="mergesort")
    counts = np.bincount(labels, minlength=n_comp)
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]

    # Build fast CSR-style outgoing edge lookup for degree-1 / general components.
    edge_comp = labels[inv[:, 0]]
    edge_order = np.argsort(edge_comp, kind="mergesort")
    edge_counts = np.bincount(edge_comp, minlength=n_comp)
    edge_ends = np.cumsum(edge_counts)
    edge_starts = np.r_[0, edge_ends[:-1]]
    ordered_edges = open_edges[edge_order]

    succ = {}
    loops = []
    for c in range(n_comp):
        c_local = comp_order[starts[c]:ends[c]]
        c_edges = ordered_edges[edge_starts[c]:edge_ends[c]]
        if len(c_local) < 3 or len(c_edges) < 3:
            continue
        loc_v = np.unique(c_edges)
        if (out_deg[c_local] == 1).all() and (in_deg[c_local] == 1).all():
            succ.clear()
            for u, v in c_edges.tolist():
                succ[u] = v
            start = int(c_edges[0, 0])
            loop = [start]
            cur = succ.get(start, -1)
            while cur != -1 and cur != start and len(loop) <= len(c_local):
                loop.append(cur)
                cur = succ.get(cur, -1)
            if cur == start and len(loop) >= 3:
                loops.append(np.asarray(loop, dtype=np.int64))
        elif len(loc_v) <= 300:
            # Handle pinch-vertex boundary components by extracting non-overlapping cycles.
            adj = {}
            for idx_e, (u, v) in enumerate(c_edges.tolist()):
                adj.setdefault(u, []).append((v, idx_e))
            used = set()
            for idx_e, (u0, v0) in enumerate(c_edges.tolist()):
                if idx_e in used:
                    continue
                trail = [u0]
                trail_edges = [idx_e]
                pos = {u0: 0}
                cur = v0
                while True:
                    if cur in pos:
                        cyc = trail[pos[cur]:]
                        if len(cyc) >= 3:
                            loops.append(np.asarray(cyc, dtype=np.int64))
                        used.update(trail_edges[pos[cur]:])
                        break
                    nxt_list = [item for item in adj.get(cur, ()) if item[1] not in used]
                    if not nxt_list:
                        used.update(trail_edges)
                        break
                    pos[cur] = len(trail)
                    trail.append(cur)
                    cur, ne = nxt_list[0]
                    trail_edges.append(ne)

    return loops, all_keys, int(len(open_edges))


def mesh_quality_metrics(mesh, sample_n=20000):
    """Measure surface roughness (local plane RMS) and interior holes by size."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if len(vertices) < 50 or not len(faces):
        return dict(
            vertices=int(len(vertices)),
            faces=int(len(faces)),
            roughness_mm_median=0.0,
            roughness_mm_p75=0.0,
            roughness_mm_p90=0.0,
            boundary_edges=0,
            boundary_loops=0,
            holes_small=0,
            holes_mid=0,
            holes_large=0,
        )

    rng = np.random.default_rng(0)
    k = min(40, len(vertices))
    idx = rng.choice(len(vertices), min(sample_n, len(vertices)), replace=False)
    tree = cKDTree(vertices)
    _, nn = tree.query(vertices[idx], k=k)
    pts = vertices[nn]
    pts = pts - pts.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", pts, pts)
    _, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    rough_m = np.sqrt(np.mean(np.einsum("nki,ni->nk", pts, normals) ** 2, axis=1))

    loops, _, n_edges = _extract_boundary_loops(faces, len(vertices))
    spans = sorted((float(np.ptp(vertices[lp], axis=0).max()) for lp in loops), reverse=True)
    interior = spans[1:] if len(spans) > 1 else []
    return dict(
        vertices=int(len(vertices)),
        faces=int(len(faces)),
        roughness_mm_median=round(float(np.median(rough_m) * 1000.0), 2),
        roughness_mm_p75=round(float(np.percentile(rough_m, 75) * 1000.0), 2),
        roughness_mm_p90=round(float(np.percentile(rough_m, 90) * 1000.0), 2),
        boundary_edges=n_edges,
        boundary_loops=len(loops),
        holes_small=sum(s <= 0.30 for s in interior),
        holes_mid=sum(0.30 < s <= 1.00 for s in interior),
        holes_large=sum(s > 1.00 for s in interior),
    )


@torch.inference_mode()
def bilateral_normal_denoise(
    mesh,
    normal_iters=(30, 22, 16),
    vertex_iters=(22, 16, 12),
    sigma_n=(0.55, 0.35, 0.25),
    angle_cutoff_deg=(58.0, 42.0, 32.0),
    sigma_s_mult=(3.0, 2.2, 1.6),
    max_disp=0.042,
    damping=0.55,
):
    """Smooth flat/curved surfaces while preserving sharp 90-degree edges (GPU)."""
    verts_np = np.asarray(mesh.vertices, dtype=np.float32)
    faces_np = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts_np) < 4 or not len(faces_np):
        return
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    fa_np, fb_np = _face_adjacency(faces_np, len(verts_np))
    if not len(fa_np):
        return

    verts = torch.as_tensor(verts_np, device=device, dtype=torch.float32).clone()
    verts_orig = verts.clone()
    faces = torch.as_tensor(faces_np, device=device, dtype=torch.long)
    fa = torch.as_tensor(fa_np, device=device, dtype=torch.long)
    fb = torch.as_tensor(fb_np, device=device, dtype=torch.long)

    f_corner = torch.arange(len(faces), device=device, dtype=torch.long).repeat(3)
    v_corner = torch.cat([faces[:, 0], faces[:, 1], faces[:, 2]])

    def _seq(val, n):
        return tuple(val) if isinstance(val, (list, tuple)) else (val,) * n

    n_passes = len(normal_iters)
    sn_list = _seq(sigma_n, n_passes)
    ang_list = _seq(angle_cutoff_deg, n_passes)
    ss_list = _seq(sigma_s_mult, n_passes)

    for n_it, v_it, sn_val, ang_val, ss_mult in zip(normal_iters, vertex_iters, sn_list, ang_list, ss_list):
        cos_cut = float(np.cos(np.deg2rad(ang_val)))
        inv_2sn2 = 1.0 / (2.0 * float(sn_val) ** 2)
        p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        cross = torch.linalg.cross(p1 - p0, p2 - p0, dim=1)
        double_area = torch.linalg.vector_norm(cross, dim=1)
        areas = (0.5 * double_area).clamp_min(1e-12)
        normals = cross / double_area.clamp_min(1e-12).unsqueeze(1)
        centroids = (p0 + p1 + p2) * (1.0 / 3.0)

        edges_len = torch.cat([
            torch.linalg.vector_norm(p1 - p0, dim=1),
            torch.linalg.vector_norm(p2 - p1, dim=1),
            torch.linalg.vector_norm(p0 - p2, dim=1),
        ])
        sigma_s = max(float(edges_len.mean().item()) * float(ss_mult), 1e-4)
        inv_2ss2 = 1.0 / (2.0 * sigma_s * sigma_s)
        d2_sp = ((centroids[fa] - centroids[fb]) ** 2).sum(dim=1)
        w_sp = areas[fb] * torch.exp(-d2_sp * inv_2ss2)

        n_hat = normals.clone()
        for _ in range(n_it):
            dot = (n_hat[fa] * n_hat[fb]).sum(dim=1)
            d2_n = (2.0 - 2.0 * dot).clamp_min(0.0)
            w = torch.where(dot > cos_cut, w_sp * torch.exp(-d2_n * inv_2sn2), torch.zeros_like(dot))
            acc = areas.unsqueeze(1) * n_hat
            acc.index_add_(0, fa, w.unsqueeze(1) * n_hat[fb])
            n_hat = acc / torch.linalg.vector_norm(acc, dim=1, keepdim=True).clamp_min(1e-12)

        area_v = torch.zeros(len(verts), device=device, dtype=torch.float32)
        area_v.index_add_(0, v_corner, areas[f_corner])
        area_v.clamp_min_(1e-12)

        for _ in range(v_it):
            c_cur = verts[faces].mean(dim=1)
            dist = (n_hat[f_corner] * (c_cur[f_corner] - verts[v_corner])).sum(dim=1, keepdim=True)
            contrib = areas[f_corner].unsqueeze(1) * dist * n_hat[f_corner]
            delta = torch.zeros_like(verts)
            delta.index_add_(0, v_corner, contrib)
            verts = verts + (damping * delta) / area_v.unsqueeze(1)
            diff = verts - verts_orig
            dnorm = torch.linalg.vector_norm(diff, dim=1, keepdim=True)
            scale = torch.clamp(max_disp / dnorm.clamp_min(1e-12), max=1.0)
            verts = verts_orig + diff * scale

    mesh.vertices = o3d.utility.Vector3dVector(np.ascontiguousarray(verts.cpu().numpy(), dtype=np.float64))
    del verts, verts_orig, faces, fa, fb, f_corner, v_corner
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()


def snap_major_planes(
    mesh,
    angle_deg=20.0,
    dist_thresh=0.040,
    min_area_m2=0.20,
    alpha=0.80,
    max_disp=0.042,
    orig_vertices=None,
):
    """Snap interior/majority vertices of planar regions without touching creases/corners."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) < 4 or not len(faces):
        return dict(major_planes=0, snapped_vertices=0)
    mesh.compute_triangle_normals()
    n_f = np.asarray(mesh.triangle_normals, dtype=np.float64)
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    c_f = (p0 + p1 + p2) * (1.0 / 3.0)

    fa, fb = _face_adjacency(faces, len(verts))
    if not len(fa):
        return dict(major_planes=0, snapped_vertices=0)
    dot = np.sum(n_f[fa] * n_f[fb], axis=1)
    step = np.abs(np.sum(n_f[fa] * (c_f[fb] - c_f[fa]), axis=1))
    ok = (dot > np.cos(np.deg2rad(angle_deg))) & (step < dist_thresh)
    if not ok.any():
        return dict(major_planes=0, snapped_vertices=0)

    graph = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (fa[ok], fb[ok])), shape=(len(faces), len(faces)))
    n_comp, labels = connected_components(graph, directed=False)

    # Identify vertices with >=75% of incident faces in one dominant planar component.
    flat_v = faces.ravel()
    flat_f = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    flat_l = np.repeat(labels, 3)
    deg = np.bincount(flat_v, minlength=len(verts))

    pair_order = np.lexsort((flat_l, flat_v))
    sv = flat_v[pair_order]
    sl = flat_l[pair_order]
    run_start = np.r_[True, (sv[1:] != sv[:-1]) | (sl[1:] != sl[:-1])]
    run_idx = np.flatnonzero(run_start)
    run_len = np.diff(np.r_[run_idx, len(sv)])
    run_v = sv[run_idx]
    run_l = sl[run_idx]
    ro = np.argsort(run_len, kind="mergesort")
    dom_l = np.full(len(verts), -1, dtype=np.int64)
    dom_cnt = np.zeros(len(verts), dtype=np.int32)
    dom_l[run_v[ro]] = run_l[ro]
    dom_cnt[run_v[ro]] = run_len[ro]
    maj_ok = (deg > 0) & (deg <= 24) & (dom_cnt >= 0.75 * deg)

    fv_order = np.argsort(flat_v, kind="mergesort")
    f_sorted = flat_f[fv_order]
    inc_start = np.r_[0, np.cumsum(deg)[:-1]]

    comp_areas = np.bincount(labels, weights=areas, minlength=n_comp)
    large_comps = np.flatnonzero(comp_areas >= min_area_m2)
    if not len(large_comps):
        return dict(major_planes=0, snapped_vertices=0)

    f_order = np.argsort(labels, kind="mergesort")
    f_counts = np.bincount(labels, minlength=n_comp)
    f_ends = np.cumsum(f_counts)
    f_starts = np.r_[0, f_ends[:-1]]

    cand_l = np.where(maj_ok, dom_l, -1)
    v_order = np.argsort(cand_l, kind="mergesort")
    sorted_l = cand_l[v_order]
    cos_crease = float(np.cos(np.deg2rad(35.0)))
    snapped = 0
    for c in large_comps:
        f_idx = f_order[f_starts[c]:f_ends[c]]
        w = areas[f_idx]
        w_sum = float(w.sum())
        if w_sum <= 1e-9:
            continue
        pts_c = c_f[f_idx]
        center_p = np.sum(w[:, None] * pts_c, axis=0) / w_sum
        d = pts_c - center_p
        cov = (d * w[:, None]).T @ d
        _, vecs = np.linalg.eigh(cov)
        n_p = vecs[:, 0]
        mean_nf = np.sum(w[:, None] * n_f[f_idx], axis=0)
        if np.dot(n_p, mean_nf) < 0:
            n_p = -n_p

        lo = int(np.searchsorted(sorted_l, c, side="left"))
        hi = int(np.searchsorted(sorted_l, c, side="right"))
        if hi <= lo:
            continue
        v_idx = v_order[lo:hi]
        # Crease guard: ALL incident faces of v must lie within 35 deg of plane normal n_p.
        d_sub = deg[v_idx]
        max_d = int(d_sub.max())
        offs = np.arange(max_d, dtype=np.int64)[None, :]
        valid_slot = offs < d_sub[:, None]
        gather_idx = np.minimum(inc_start[v_idx][:, None] + offs, len(f_sorted) - 1)
        inc_dots = n_f[f_sorted[gather_idx]] @ n_p
        inc_dots = np.where(valid_slot, inc_dots, 1.0)
        no_crease = inc_dots.min(axis=1) > cos_crease
        v_idx = v_idx[no_crease]
        if not len(v_idx):
            continue

        signed = (verts[v_idx] - center_p) @ n_p
        within = np.abs(signed) <= dist_thresh
        v_move = v_idx[within]
        if not len(v_move):
            continue
        verts[v_move] -= (alpha * signed[within])[:, None] * n_p
        if orig_vertices is not None:
            delta = verts[v_move] - orig_vertices[v_move]
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            verts[v_move] = orig_vertices[v_move] + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1e-12))
        snapped += len(v_move)

    mesh.vertices = o3d.utility.Vector3dVector(np.ascontiguousarray(verts, dtype=np.float64))
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return dict(major_planes=int(len(large_comps)), snapped_vertices=int(snapped))


@torch.inference_mode()
def _free_space_veto(
    tri_centroids,
    patch_ids,
    poses,
    frames,
    scale,
    views,
    depths_mm=None,
    K_list=None,
):
    """Veto candidate triangles only where cameras clearly saw empty space behind them."""
    n_tris = len(tri_centroids)
    if not n_tris or poses is None or frames is None or not views:
        return np.ones(n_tris, dtype=bool)

    sel = list(views)
    if len(sel) > 160:
        idx = np.linspace(0, len(sel) - 1, 160, dtype=int)
        sel = [sel[j] for j in idx]

    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def load_view_depth(k):
        if depths_mm is not None and K_list is not None:
            return depths_mm[k].astype(np.float32) * np.float32(1e-3), K_list[k].astype(np.float32)
        walk, i = frames[k]
        with np.load(walk.depths / f"{i:06d}.npz") as data:
            K = data["K"].astype(np.float32)
        d = np.load(walk.verified / f"{i:06d}.npy").astype(np.float32) * np.float32(scale[k])
        return d, K

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        loaded = list(pool.map(load_view_depth, sel))

    d_stack = np.stack([d for d, _ in loaded])
    projs = np.stack([K @ poses[k].astype(np.float32) for k, (_, K) in zip(sel, loaded)])
    h, w = d_stack.shape[-2:]

    obs = torch.as_tensor(d_stack, device=device, dtype=torch.float32)[:, None]
    P = torch.as_tensor(projs, device=device, dtype=torch.float32)
    pts = torch.as_tensor(tri_centroids, device=device, dtype=torch.float32)

    free_cnt = np.zeros(n_tris, dtype=np.int32)
    supp_cnt = np.zeros(n_tris, dtype=np.int32)
    for start in range(0, n_tris, 32768):
        chunk = pts[start:start + 32768]
        uvz = P[:, :, :3] @ chunk.T + P[:, :, 3:]
        z = uvz[:, 2]
        uv = uvz[:, :2] / z[:, None].clamp_min(0.05)
        uv[:, 0].add_(0.5).mul_(2.0 / w).sub_(1.0)
        uv[:, 1].add_(0.5).mul_(2.0 / h).sub_(1.0)
        sampled = grid_sample(obs, uv.transpose(1, 2)[:, :, None, :], mode="nearest", align_corners=False)[:, 0, :, 0]
        tol = 0.06 + 0.045 * z
        valid = (z > 0.25) & (z < 10.0) & (sampled > 0.0)
        free = valid & (sampled > z + tol)
        supp = valid & (torch.abs(sampled - z) <= tol)
        free_cnt[start:start + len(chunk)] = free.sum(dim=0).cpu().numpy()
        supp_cnt[start:start + len(chunk)] = supp.sum(dim=0).cpu().numpy()
        del chunk, uvz, z, uv, sampled, valid, free, supp
    del obs, P, pts
    if device.type == "cuda":
        torch.cuda.empty_cache()

    blocked = (free_cnt >= 2) & (free_cnt > supp_cnt + 1)
    keep = ~blocked
    if len(patch_ids):
        max_pid = int(patch_ids.max()) + 1
        tot_p = np.bincount(patch_ids, minlength=max_pid)
        blk_p = np.bincount(patch_ids, weights=blocked.astype(np.int32), minlength=max_pid)
        bad_patch = (blk_p / np.maximum(tot_p, 1)) > 0.40
        keep &= ~bad_patch[patch_ids]
    return keep


def poisson_surface_seal(
    mesh,
    poses=None,
    frames=None,
    scale=None,
    views=None,
    depths_mm=None,
    K_list=None,
    depth=10,
    max_bridge_dist=0.50,
    min_comp_faces=200,
):
    """Seal holes via Screened Poisson, strip backside balloons, and carve camera free space."""
    mesh.compute_vertex_normals()
    v_all = np.asarray(mesh.vertices, dtype=np.float64)
    n_all = np.asarray(mesh.vertex_normals, dtype=np.float64)
    c_all = (
        np.asarray(mesh.vertex_colors, dtype=np.float64)
        if len(mesh.vertex_colors) == len(v_all)
        else np.full((len(v_all), 3), 0.5, dtype=np.float64)
    )
    ok = np.isfinite(v_all).all(axis=1) & np.isfinite(n_all).all(axis=1) & (np.linalg.norm(n_all, axis=1) > 0.1)
    v0 = v_all[ok]
    n0 = n_all[ok]
    c0 = c_all[ok]
    if len(v0) < 50:
        return dict(
            poisson_depth=0,
            max_bridge_dist_m=float(max_bridge_dist),
            bridge_faces_kept=0,
            free_space_vetoed_faces=0,
            large_holes_remaining=0,
        ), [], []
    n0 = n0 / np.linalg.norm(n0, axis=1, keepdims=True).clip(min=1e-6)

    eff_depth = min(int(depth), 8) if len(v0) < 30000 else int(depth)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(v0, dtype=np.float64))
    pcd.normals = o3d.utility.Vector3dVector(np.ascontiguousarray(n0, dtype=np.float64))

    pm, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=eff_depth, width=0, scale=1.05, linear_fit=False
    )
    if not pm.has_triangles():
        return dict(
            poisson_depth=eff_depth,
            max_bridge_dist_m=float(max_bridge_dist),
            bridge_faces_kept=0,
            free_space_vetoed_faces=0,
            large_holes_remaining=0,
        ), [], []

    pm.compute_vertex_normals()
    pv = np.asarray(pm.vertices, dtype=np.float64)
    pn = np.asarray(pm.vertex_normals, dtype=np.float64)
    pn = pn / np.linalg.norm(pn, axis=1, keepdims=True).clip(min=1e-6)

    tree0 = cKDTree(v0)
    dists, nn = tree0.query(pv, workers=-1)
    ndot = np.sum(pn * n0[nn], axis=1)
    # Trim distant outer bubbles AND backside wrap-around envelopes while sparing 90-deg corners.
    trim_mask = (dists > float(max_bridge_dist)) | ((dists > 0.08) & (ndot < -0.15))
    pm.remove_vertices_by_mask(trim_mask)
    pm.remove_unreferenced_vertices()

    vetoed = 0
    bridge_kept = 0
    filled_centers = []
    if pm.has_triangles():
        pv_cur = np.asarray(pm.vertices, dtype=np.float64)
        pf_cur = np.asarray(pm.triangles, dtype=np.int64)
        tri_c = pv_cur[pf_cur].mean(axis=1)
        tri_dists, _ = tree0.query(tri_c, workers=-1)
        bridge_idx = np.flatnonzero(tri_dists > 0.045)
        if len(bridge_idx) and poses is not None and frames is not None and views:
            keep_bridge = _free_space_veto(
                tri_c[bridge_idx].astype(np.float32),
                np.empty(0, dtype=np.int32),
                poses,
                frames,
                scale,
                views,
                depths_mm=depths_mm,
                K_list=K_list,
            )
            veto_mask = np.zeros(len(pf_cur), dtype=bool)
            veto_mask[bridge_idx[~keep_bridge]] = True
            vetoed = int(veto_mask.sum())
            if vetoed:
                pm.remove_triangles_by_mask(veto_mask)
                pm.remove_unreferenced_vertices()

    if pm.has_triangles():
        min_keep = min(int(min_comp_faces), max(10, len(pm.triangles) // 20))
        lab, cnts, _ = pm.cluster_connected_triangles()
        pm.remove_triangles_by_mask(np.asarray(cnts)[np.asarray(lab)] < min_keep)
        pm.remove_unreferenced_vertices()

    large_holes = []
    if pm.has_triangles():
        pv_fin = np.asarray(pm.vertices, dtype=np.float64)
        pf_fin = np.asarray(pm.triangles, dtype=np.int64)
        # Recompute kept bridge triangles & sample centers for QA top-down visualization.
        tri_c_fin = pv_fin[pf_fin].mean(axis=1)
        tri_d_fin, _ = tree0.query(tri_c_fin, workers=-1)
        kept_b = np.flatnonzero(tri_d_fin > 0.06)
        bridge_kept = int(len(kept_b))
        if bridge_kept:
            pick = kept_b if bridge_kept <= 2500 else kept_b[np.linspace(0, bridge_kept - 1, 2500, dtype=int)]
            filled_centers = tri_c_fin[pick].tolist()

        # Inverse-distance weighted vertex color transfer from original TSDF surface colors.
        k_col = min(6, len(v0))
        d_c, idx_c = tree0.query(pv_fin, k=k_col, workers=-1)
        if k_col == 1:
            col_fin = c0[idx_c]
        else:
            w_c = 1.0 / (d_c + 1e-3)
            w_c /= w_c.sum(axis=1, keepdims=True)
            col_fin = np.sum(c0[idx_c] * w_c[:, :, None], axis=1)
        pm.vertex_colors = o3d.utility.Vector3dVector(np.ascontiguousarray(np.clip(col_fin, 0.0, 1.0), dtype=np.float64))
        pm.compute_vertex_normals()
        pm.compute_triangle_normals()

        loops, _, _ = _extract_boundary_loops(pf_fin, len(pv_fin))
        if len(loops) > 1:
            spans = [float(np.ptp(pv_fin[lp], axis=0).max()) for lp in loops]
            outer_idx = int(np.argmax(spans))
            for idx_lp, lp in enumerate(loops):
                if idx_lp != outer_idx and spans[idx_lp] > 1.00:
                    ctr = pv_fin[lp].mean(axis=0)
                    large_holes.append(dict(
                        center_xyz=[round(float(x), 3) for x in ctr],
                        span_m=round(spans[idx_lp], 3),
                        verts=int(len(lp)),
                    ))

        mesh.vertices = pm.vertices
        mesh.triangles = pm.triangles
        mesh.vertex_colors = pm.vertex_colors
        mesh.vertex_normals = pm.vertex_normals
        mesh.triangle_normals = pm.triangle_normals

    stats = dict(
        poisson_depth=int(eff_depth),
        max_bridge_dist_m=float(max_bridge_dist),
        bridge_faces_kept=bridge_kept,
        free_space_vetoed_faces=vetoed,
        large_holes_remaining=len(large_holes),
    )
    return stats, filled_centers, large_holes


def save_hole_qa_report(mesh, dest, filled_centers, large_holes, report):
    """Save JSON QA metrics and a top-down visualization of filled and unphotographed gaps."""
    dest = Path(dest)
    (dest / "qa_holes.json").write_text(
        json.dumps(dict(summary=report, large_unphotographed_holes=large_holes), indent=2),
        encoding="utf-8",
    )

    verts = np.asarray(mesh.vertices)
    if len(verts) < 10:
        return
    cols = np.asarray(mesh.vertex_colors)
    lo = verts[:, :2].min(axis=0) - 0.5
    hi = verts[:, :2].max(axis=0) + 0.5
    span = np.maximum(hi - lo, 1.0)
    scale_px = min(1200.0 / span[0], 1200.0 / span[1])
    w = max(256, int(np.ceil(span[0] * scale_px)))
    h = max(256, int(np.ceil(span[1] * scale_px)))

    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    px = np.clip(np.rint((verts[:, 0] - lo[0]) * scale_px).astype(int), 0, w - 1)
    py = np.clip(h - 1 - np.rint((verts[:, 1] - lo[1]) * scale_px).astype(int), 0, h - 1)
    # Paint higher Z last so upper surfaces appear on top.
    z_order = np.argsort(verts[:, 2])
    if len(cols) == len(verts):
        bgr = np.clip(np.rint(cols[z_order][:, ::-1] * 255.0), 0, 255).astype(np.uint8)
    else:
        bgr = np.full((len(verts), 3), 180, dtype=np.uint8)
    canvas[py[z_order], px[z_order]] = bgr

    for cx, cy, _ in filled_centers:
        ix = int(np.clip(round((cx - lo[0]) * scale_px), 0, w - 1))
        iy = int(np.clip(h - 1 - round((cy - lo[1]) * scale_px), 0, h - 1))
        cv2.circle(canvas, (ix, iy), 3, (80, 230, 80), -1)

    for idx_h, item in enumerate(sorted(large_holes, key=lambda d: -d["span_m"])[:30], 1):
        cx, cy, _ = item["center_xyz"]
        ix = int(np.clip(round((cx - lo[0]) * scale_px), 0, w - 1))
        iy = int(np.clip(h - 1 - round((cy - lo[1]) * scale_px), 0, h - 1))
        rad = max(8, int(round(0.5 * item["span_m"] * scale_px)))
        cv2.circle(canvas, (ix, iy), rad, (60, 60, 255), 2)
        cv2.putText(
            canvas,
            f"#{idx_h} ({item['span_m']:.1f}m)",
            (min(w - 90, ix + rad + 4), max(16, iy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (100, 140, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(dest / "qa_holes_topdown.png"), canvas)


def refine_mesh(
    mesh,
    poses=None,
    frames=None,
    scale=None,
    views=None,
    depths_mm=None,
    K_list=None,
    dest=None,
    options=None,
    progress=None,
):
    """Run Stage 1 post-mesh refinement: edge-preserving denoise, plane snap, hole fill, QA."""
    options = options or {}
    before = mesh_quality_metrics(mesh)
    orig_vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()

    if progress is not None:
        progress.update(77.5, "후가공: 모서리 보존 평탄화", force=True)
    bilateral_normal_denoise(
        mesh,
        normal_iters=tuple(options.get("normal_iters", (20, 14))),
        vertex_iters=tuple(options.get("vertex_iters", (14, 10))),
        sigma_n=options.get("sigma_n", (0.55, 0.32)),
        angle_cutoff_deg=options.get("angle_cutoff_deg", (58.0, 40.0)),
        sigma_s_mult=options.get("sigma_s_mult", (3.0, 2.0)),
        max_disp=float(options.get("max_disp", 0.038)),
    )

    if progress is not None:
        progress.update(78.5, "후가공: 주요 평면 정돈", force=True)
    plane_stats = snap_major_planes(
        mesh,
        angle_deg=float(options.get("plane_angle_deg", 20.0)),
        dist_thresh=float(options.get("plane_dist_thresh", 0.040)),
        min_area_m2=float(options.get("plane_min_area_m2", 0.20)),
        alpha=float(options.get("plane_alpha", 0.80)),
        max_disp=float(options.get("max_disp", 0.040)),
        orig_vertices=orig_vertices,
    )

    if progress is not None:
        progress.update(79.2, "후가공: Poisson 표면 봉합 및 자유공간 정리", force=True)
    hole_stats, filled_centers, large_holes = poisson_surface_seal(
        mesh,
        poses=poses,
        frames=frames,
        scale=scale,
        views=views,
        depths_mm=depths_mm,
        K_list=K_list,
        depth=int(options.get("poisson_depth", 10)),
        max_bridge_dist=float(options.get("max_bridge_dist", 0.50)),
        min_comp_faces=int(options.get("min_comp_faces", 200)),
    )

    if progress is not None:
        progress.update(79.8, "후가공: 모서리 다듬기", force=True)
    bilateral_normal_denoise(
        mesh,
        normal_iters=(12,),
        vertex_iters=(8,),
        sigma_n=(0.30,),
        angle_cutoff_deg=(38.0,),
        sigma_s_mult=(1.8,),
        max_disp=0.025,
    )

    after = mesh_quality_metrics(mesh)
    report = dict(before=before, after=after, planes=plane_stats, holes=hole_stats)
    if dest is not None:
        save_hole_qa_report(mesh, dest, filled_centers, large_holes, report)
    return report


def _main():
    """Apply Stage 1 geometric refinement directly to an existing mesh output folder."""
    if len(sys.argv) < 2:
        print("사용법: python src/mesh/post_refine.py <mesh_output_dir>")
        sys.exit(1)

    mesh_dir = Path(sys.argv[1]).resolve()
    surface_ply = mesh_dir / "surface.ply"
    align_json = mesh_dir / "alignment.json"
    if not surface_ply.is_file() or not align_json.is_file():
        raise FileNotFoundError(f"surface.ply 또는 alignment.json이 없습니다: {mesh_dir}")

    from camera_registration.multisession import Walk
    from merge_sessions import make_cameras, raster, single_cameras, texture_views
    from mesh.texture import save_textured_mesh

    align_info = json.loads(align_json.read_text(encoding="utf-8"))
    sessions = align_info["sessions"]
    require_gps = len(sessions) >= 2
    walks = []
    for s in sessions:
        walks.append(Walk(s, walks[0].origin if walks else None, require_gps=require_gps))

    out_dir = mesh_dir / "refined"
    out_dir.mkdir(exist_ok=True)
    if len(walks) >= 2:
        poses, frames, scale = make_cameras(walks, mesh_dir)
    else:
        poses, frames, scale = single_cameras(walks[0], out_dir)
    views = texture_views(poses, frames, 240)
    chosen_set = set(views)
    rest = [k for k in range(len(frames)) if k not in chosen_set]
    extra_views = [rest[j] for j in np.linspace(0, len(rest) - 1, min(240, len(rest)), dtype=int)] if rest else []

    mesh = o3d.io.read_triangle_mesh(str(surface_ply))
    report = refine_mesh(mesh, poses=poses, frames=frames, scale=scale, views=views, dest=out_dir)

    o3d.io.write_triangle_mesh(str(out_dir / "surface.ply"), mesh)
    target = walks[0]

    def load(k):
        walk, i = frames[k]
        return raster(walk, i, target.shape, target.K)

    tex_faces, tot_faces = save_textured_mesh(
        mesh, poses, target.K, views, load, out_dir / "surface_textured.glb", z_up=True, extra_views=extra_views
    )
    report["textured_faces"] = tex_faces
    report["total_faces"] = tot_faces
    report["textured_pct"] = round(100.0 * tex_faces / max(tot_faces, 1), 2)
    report["timestamp"] = datetime.now().isoformat(timespec="seconds")
    (out_dir / "refine_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    b, a = report["before"], report["after"]
    print(f"[후가공 완료] 저장 위치: {out_dir}")
    print(f"  거칠기(mm)  : 중앙 {b['roughness_mm_median']} -> {a['roughness_mm_median']} | p90 {b['roughness_mm_p90']} -> {a['roughness_mm_p90']}")
    print(f"  내부 구멍   : 소(<=30cm) {b['holes_small']} -> {a['holes_small']} | 중(0.3~1m) {b['holes_mid']} -> {a['holes_mid']} | 대(>1m) {b['holes_large']} -> {a['holes_large']}")
    print(f"  Poisson 봉합: depth={report['holes']['poisson_depth']} | 메운 면 {report['holes']['bridge_faces_kept']:,}개 | 자유공간 제거 {report['holes']['free_space_vetoed_faces']:,}면")
    print(f"  텍스처 적용 : {tex_faces:,}/{tot_faces:,}면 ({report['textured_pct']:.1f}%)")


if __name__ == "__main__":
    _main()
