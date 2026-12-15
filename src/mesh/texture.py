"""Assign visible registered photographs to the existing triangles and export GLB."""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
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
                       shape=(len(scores), len(scores)))
    graph.eliminate_zeros()
    strength = scores.max(axis=1)
    scores /= np.maximum(strength[:, None], np.finfo(scores.dtype).tiny)
    labels = scores.argmax(axis=1).astype(np.int32)
    labels[strength == 0] = -1
    # A patch can only expand into a triangle that passed that photo's checks.
    # Switching adjacent triangles to one label together never adds a cut between them.
    rows = np.arange(len(labels))
    for _ in range(8):
        changed = 0
        for k in range(scores.shape[1]):
            candidates = rows[(scores[:, k] > 0) & (labels != k)]
            if not len(candidates):
                continue
            neighbours = graph[candidates].tocoo()
            other = labels[neighbours.col]
            gain = np.bincount(neighbours.row, weights=neighbours.data * (
                (other == k).astype(np.int8) - (other == labels[candidates][neighbours.row])),
                minlength=len(candidates))
            improve = scores[candidates, k] - scores[candidates, labels[candidates]] + 0.55 * gain
            switches = candidates[improve > 1e-5]
            labels[switches] = k
            changed += len(switches)
        if not changed:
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


def corrected_photo(rgb, mask, samples):
    if samples is not None:
        x, y, delta = samples
        total = np.zeros(mask.shape, np.float32)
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
    near = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return rgb[near[0], near[1]]


def save_textured_mesh(mesh, poses, K, views, load, destination, z_up=False):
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
    scores = np.zeros((len(faces), len(views)), dtype=np.float32)
    for column, i in enumerate(views):
        pose = poses[i]
        _, mask = load(i)
        safe = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        clearance = cv2.distanceTransform(safe, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        h, w = mask.shape
        uv, z = project(vertices, pose, K)
        inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
        pixels = np.rint(uv[inside]).astype(int)
        inside[inside] = safe[pixels[:, 1], pixels[:, 0]] != 0
        candidates = np.flatnonzero(inside[faces].all(axis=1))
        origin = -pose[:, :3].T @ pose[:, 3]
        for start in range(0, len(candidates), 65536):
            ids = candidates[start:start + 65536]
            corners = uv[faces[ids]]
            mid = np.rint(corners.mean(axis=1)).astype(int)
            radius = np.linalg.norm(corners - mid[:, None, :], axis=2).max(axis=1)
            # All three vertices may be foreground while the face spans a mask hole.
            ids = ids[clearance[mid[:, 1], mid[:, 0]] > radius + 0.75]
            if not len(ids):
                continue
            direction = centers[ids] - origin
            distance = np.linalg.norm(direction, axis=1)
            # Prefer near, frontal views (high projected sampling density).
            score = np.abs(np.einsum("ij,ij->i", direction, face_normals[ids])) / np.maximum(distance, 1e-10)**3
            # A ray aimed exactly at the centroid must hit this triangle first.
            rays = np.column_stack((np.broadcast_to(origin, direction.shape), direction)).astype(np.float32)
            ray_hit = scene.cast_rays(o3d.core.Tensor(rays))
            hits = ray_hit["primitive_ids"].numpy()
            t_hit = ray_hit["t_hit"].numpy()
            visible = (hits == ids) | (t_hit >= 0.992)
            scores[ids[visible], column] = score[visible]

    adjacency, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
    columns = choose_sources(scores, adjacency, face_normals)
    source = np.where(columns >= 0, np.asarray(views)[columns], -1)
    del scores
    if not (source >= 0).any():
        raise ValueError("원본 사진에서 가시성이 확인된 삼각형이 없습니다.")
    model = trimesh.Scene()
    corrections = seam_offsets(vertices, colors, edges, adjacency, source, poses, K, load)
    for i in np.unique(source):
        subset = faces[source == i]
        used, local = np.unique(subset.ravel(), return_inverse=True)
        part = trimesh.Trimesh(vertices=vertices[used], faces=local.reshape(-1, 3),
                               vertex_normals=normals[used], process=False)
        if i < 0:
            part.visual.vertex_colors = colors[used]
        else:
            rgb, mask = load(int(i))
            uv, _ = project(vertices[used], poses[i], K)
            # Crop unused pixels; the GLB embeds the object texture only.
            x, y = np.floor(uv.min(axis=0)).astype(int)
            right, bottom = np.ceil(uv.max(axis=0)).astype(int) + 1
            photo = corrected_photo(rgb, mask, corrections.get(i))
            tile = photo[y:bottom, x:right].copy()
            height, width = tile.shape[:2]
            uv = (uv - [x, y] + 0.5) / [width, height]
            uv[:, 1] = 1 - uv[:, 1]
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(tile), metallicFactor=0, roughnessFactor=1,
                doubleSided=True)
            part.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        model.add_geometry(part, geom_name=f"frame_{i}")
    if z_up:
        # glTF viewers use +Y for up. Keep the PLY and camera data Z-up.
        model.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, [1,0,0]))
    payload = model.export(file_type="glb")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_bytes(payload)
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)
    print(f"[텍스처] 사진 적용 {np.count_nonzero(source >= 0):,}/{len(faces):,}면 / {destination}", flush=True)
