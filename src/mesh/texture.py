"""Assign visible registered photographs to the existing triangles and export GLB."""
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix


def project(vertices, pose, K):
    camera = vertices @ pose[:, :3].T + pose[:, 3]
    projected = camera @ K.T
    uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-10)
    return uv, camera[:, 2]


def choose_sources(scores, adjacency, normals):
    """Minimize view changes across shared edges, among visible views only."""
    left, right = adjacency.T
    alignment = np.einsum("ij,ij->i", normals[left], normals[right])
    weights = np.clip((alignment - 0.5) / 0.5, 0, 1).astype(np.float32)
    graph = csr_matrix((np.tile(weights, 2), (np.r_[left, right], np.r_[right, left])),
                       shape=(len(normals), len(normals)))
    graph.eliminate_zeros()
    # Only visible faces can switch to a given photo. Keep one sparse list
    # per photo instead of scanning a dense faces x views matrix on every pass.
    strength = np.zeros(len(normals), np.float32)
    labels = np.full(len(normals), -1, np.int32)
    for k, (ids, values) in enumerate(scores):
        better = values > strength[ids]
        chosen = ids[better]
        labels[chosen] = k
        strength[chosen] = values[better]
    for ids, values in scores:
        values /= np.maximum(strength[ids], np.finfo(np.float32).tiny)
    current = np.ones_like(strength)
    min_change = max(10, int(0.0005 * len(labels)))
    for _ in range(8):
        changed = 0
        for k, (ids, values) in enumerate(scores):
            use = (values > 0) & (labels[ids] != k)
            candidates = ids[use]
            if not len(candidates):
                continue
            neighbours = graph[candidates].tocoo()
            other = labels[neighbours.col]
            gain = np.bincount(neighbours.row, weights=neighbours.data * (
                (other == k).astype(np.int8) - (other == labels[candidates][neighbours.row])),
                minlength=len(candidates))
            proposed = values[use]
            improve = proposed - current[candidates] + 0.55 * gain
            switch = improve > 1e-5
            selected = candidates[switch]
            labels[selected] = k
            current[selected] = proposed[switch]
            changed += len(selected)
        if changed < min_change:
            break
    return labels


def seam_offsets(vertices, colors, edges, adjacency, labels, poses, K, load):
    """Measure local luminance disagreement at identical 3D edge midpoints."""
    pairs = labels[adjacency]
    seam = pairs[:, 0] != pairs[:, 1]
    pairs, edges = pairs[seam], edges[seam]
    mid = vertices[edges].mean(axis=1)
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    brightness = np.repeat((colors[edges].mean(axis=1) @ luma)[:, None], 2, axis=1)
    samples = {}
    for i in np.unique(pairs[pairs >= 0]):
        row, side = np.where(pairs == i)
        uv, _ = project(mid[row], poses[i], K)
        rgb, mask = load(int(i))
        weights = mask.astype(np.float32)
        smooth = cv2.GaussianBlur((rgb @ luma) * weights, (0, 0), 2)
        smooth /= np.maximum(cv2.GaussianBlur(weights, (0, 0), 2), 1e-5)
        x, y = np.rint(uv).astype(int).T
        brightness[row, side] = smooth[y, x]
        samples[i] = (row, side, x, y)
    offsets = {}
    for i, (row, side, x, y) in samples.items():
        delta = brightness[row, 1 - side] - brightness[row, side]
        # Two photos meet halfway. At a vertex-color boundary the photo takes
        # the full correction because the fallback material is unchanged.
        delta *= np.where(pairs[row, 1 - side] < 0, 1.0, 0.5)
        offsets[i] = (x, y, np.clip(delta, -48, 48))
    return offsets


def corrected_photo(rgb, near, samples):
    if samples is not None:
        x, y, delta = samples
        total = np.zeros(rgb.shape[:2], np.float32)
        count = np.zeros_like(total)
        np.add.at(total, (y, x), delta)
        np.add.at(count, (y, x), 1)
        total /= np.maximum(count, 1)
        influence = (count > 0).astype(np.float32)
        smooth = cv2.GaussianBlur(total, (0, 0), 4)
        weight = cv2.GaussianBlur(influence, (0, 0), 4)
        # Modify only low-frequency brightness; keep the original photo detail.
        offset = smooth / np.maximum(weight, 0.005)
        rgb = np.clip(np.rint(rgb + offset[:, :, None]), 0, 255).astype(np.uint8)
    # Extend foreground color into the sampling margin for mipmapping.
    # Never use photographed background pixels in the exported texture.
    return rgb[near[0], near[1]]


def _score_view_faces(pose, K, mask, mask_cache, vertices, faces, centers, face_normals, scene, face_subset=None):
    """Score visible triangles from a single camera pose (shared by primary and fallback passes)."""
    mkey = mask.tobytes()
    cached_mask = mask_cache.get(mkey)
    if cached_mask is None:
        safe = cv2.erode(
            mask.astype(np.uint8),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        clearance = cv2.distanceTransform(safe, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        cached_mask = (safe, clearance)
        mask_cache[mkey] = cached_mask
    safe, clearance = cached_mask

    h, w = mask.shape
    uv, z = project(vertices, pose, K)
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    pixels = np.rint(uv[inside]).astype(int)
    inside[inside] = safe[pixels[:, 1], pixels[:, 0]] != 0

    candidates = np.flatnonzero(inside[faces].all(axis=1))
    if not len(candidates):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    origin = -pose[:, :3].T @ pose[:, 3]
    out_ids, out_scores = [], []
    for start in range(0, len(candidates), 65536):
        ids = candidates[start:start + 65536]
        corners = uv[faces[ids]]
        mid = np.rint(corners.mean(axis=1)).astype(int)
        radius = np.linalg.norm(corners - mid[:, None, :], axis=2).max(axis=1)
        if face_subset is not None:
            ids = face_subset[ids]
        ids = ids[clearance[mid[:, 1], mid[:, 0]] > radius + 0.75]
        if not len(ids):
            continue
        direction = centers[ids] - origin
        distance = np.linalg.norm(direction, axis=1)
        score = np.abs(np.einsum("ij,ij->i", direction, face_normals[ids])) / np.maximum(distance, 1e-10) ** 3
        rays = np.column_stack((np.broadcast_to(origin, direction.shape), direction)).astype(np.float32)
        ray_hit = scene.cast_rays(o3d.core.Tensor(rays))
        hits = ray_hit["primitive_ids"].numpy()
        t_hit = ray_hit["t_hit"].numpy()
        visible = (hits == ids) | (t_hit >= 0.992)
        if visible.any():
            out_ids.append(ids[visible])
            out_scores.append(score[visible])
    if not out_ids:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return np.concatenate(out_ids), np.concatenate(out_scores).astype(np.float32)


def save_textured_mesh(mesh, poses, K, views, load, destination, z_up=False, progress=None, extra_views=None):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)
    colors = np.rint(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    centers = vertices[faces].mean(axis=1)
    mesh.compute_triangle_normals()
    face_normals = np.asarray(mesh.triangle_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    if not views:
        raise ValueError("텍스처에 사용할 등록 시점이 없습니다.")
    unique_views = [int(v) for v in views]
    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        photos = dict(zip(unique_views, pool.map(load, unique_views)))
    def get_photo(i):
        return photos[int(i)]

    mask_cache = {}
    scores = []
    for column, i in enumerate(views):
        _, mask = get_photo(i)
        vis_ids, vis_scores = _score_view_faces(
            poses[i], K, mask, mask_cache, vertices, faces, centers, face_normals, scene
        )
        scores.append((vis_ids, vis_scores))
        if progress is not None:
            progress.update(80.0 + 12.0 * (column + 1) / len(views), f"텍스처 시점 점수 {column + 1}/{len(views)}")

    if progress is not None:
        progress.update(93.0, "텍스처 그래프 및 타일 생성", force=True)

    adjacency, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
    columns = choose_sources(scores, adjacency, face_normals)
    source = np.where(columns >= 0, np.asarray(views)[columns], -1)
    del scores

    if progress is not None:
        progress.update(95, "미할당 면의 추가 시점 검색", force=True)
    missing_faces = np.flatnonzero(source < 0)
    if extra_views is not None and len(missing_faces):
        extra = [int(v) for v in extra_views if int(v) not in photos]
        if len(extra) > 240:
            extra = [extra[j] for j in np.linspace(0, len(extra) - 1, 240, dtype=int)]
        if extra:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                photos.update(zip(extra, pool.map(load, extra)))
            best_score = np.zeros(len(faces), dtype=np.float32)
            best_view = np.full(len(faces), -1, dtype=np.int32)
            used = np.unique(faces[missing_faces])
            local_faces = np.searchsorted(used, faces[missing_faces])
            local_vertices = vertices[used]
            for index, v_id in enumerate(extra):
                if progress is not None:
                    progress.update(95 + 2 * index / len(extra), f"추가 시점 {index + 1}/{len(extra)}")
                _, mask = photos[v_id]
                vis_ids, vis_scores = _score_view_faces(
                    poses[v_id], K, mask, mask_cache, local_vertices, local_faces, centers, face_normals, scene,
                    face_subset=missing_faces,
                )
                if not len(vis_ids):
                    continue
                better = vis_scores > best_score[vis_ids]
                if better.any():
                    upd = vis_ids[better]
                    best_score[upd] = vis_scores[better]
                    best_view[upd] = v_id
            recovered = best_view[missing_faces] >= 0
            if recovered.any():
                rec_faces = missing_faces[recovered]
                source[rec_faces] = best_view[rec_faces]
            used_set = set(np.unique(source).tolist())
            for v_id in extra:
                if v_id not in used_set:
                    photos.pop(v_id, None)

    if not (source >= 0).any():
        raise ValueError("원본 사진에서 가시성이 확인된 삼각형이 없습니다.")
    if progress is not None:
        progress.update(97, "텍스처 경계 보정 및 타일 생성", force=True)
    model = trimesh.Scene()
    corrections = seam_offsets(vertices, colors, edges, adjacency, source, poses, K, get_photo)
    # Rectification maps are shared by frames with the same camera.
    borders = {}
    for rgb, mask in photos.values():
        if id(mask) not in borders:
            borders[id(mask)] = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    def build_part(i):
        subset = faces[source == i]
        used, local = np.unique(subset.ravel(), return_inverse=True)
        part = trimesh.Trimesh(vertices=vertices[used], faces=local.reshape(-1, 3),
                               vertex_normals=normals[used], process=False)
        if i < 0:
            part.visual.vertex_colors = colors[used]
        else:
            rgb, mask = get_photo(i)
            uv, _ = project(vertices[used], poses[i], K)
            # Crop unused pixels; the GLB embeds the object texture only.
            x, y = np.floor(uv.min(axis=0)).astype(int)
            right, bottom = np.ceil(uv.max(axis=0)).astype(int) + 1
            photo = corrected_photo(rgb, borders[id(mask)], corrections.get(i))
            tile = photo[y:bottom, x:right].copy()
            height, width = tile.shape[:2]
            uv = (uv - [x, y] + 0.5) / [width, height]
            uv[:, 1] = 1 - uv[:, 1]
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(tile), metallicFactor=0, roughnessFactor=1,
                doubleSided=True)
            part.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        return i, part

    unique_sources = [int(i) for i in np.unique(source)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(build_part, unique_sources))
    for i, part in parts:
        model.add_geometry(part, geom_name=f"frame_{i}")
    del photos
    if z_up:
        # glTF viewers use +Y for up. Keep the PLY and camera data Z-up.
        model.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, [1,0,0]))
    if progress is not None:
        progress.update(99, "GLB 저장", force=True)
    payload = model.export(file_type="glb")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_bytes(payload)
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)
    if progress is None:
        print(f"[텍스처] 사진 적용 {np.count_nonzero(source >= 0):,}/{len(faces):,}면 / {destination}", flush=True)
    return int(np.count_nonzero(source >= 0)), int(len(faces))
