"""Screened Poisson reconstruction and same-camera silhouette comparisons."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data_io import input_signature, load_context, settings, sha256
from texture import save_textured_mesh


def cloud_view(xyz, colors, pose, K, shape):
    h, w = shape
    camera = xyz @ pose[:, :3].T + pose[:, 3]
    ids = np.flatnonzero(np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0))
    pixels = camera[ids] @ K.T
    uv = np.rint(pixels[:, :2] / pixels[:, 2:3])
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    x, y = uv[inside].astype(int).T
    ids = ids[inside]
    order = np.argsort(camera[ids, 2])
    _, first = np.unique((y*w + x)[order], return_index=True)
    visible = order[first]
    rendered = np.zeros((h, w, 3), np.uint8)
    occupied = np.zeros(shape, bool)
    rendered[y[visible], x[visible]] = colors[ids[visible]]
    occupied[y[visible], x[visible]] = True
    return rendered, occupied


def panel(image, mask, label):
    pic = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pic, contours, -1, (80, 255, 80), 1)
    cv2.putText(pic, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 120), 1, cv2.LINE_AA)
    return pic


def compare(folder, mesh, cloud, indices, poses, K, shape, load):
    folder.mkdir()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    faces = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)
    xyz = np.asarray(cloud.points)
    cloud_rgb = np.rint(np.asarray(cloud.colors)*255).astype(np.uint8)
    y, x = np.indices(shape)
    directions = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(K).T
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "mask_px", "cloud_inside_px", "cloud_outside_px",
                         "mesh_inside_px", "mesh_outside_px", "mesh_missing_px", "mesh_iou"])
        for i in indices:
            rgb, mask = load(i)
            pose = poses[i]
            rot = pose[:, :3]
            origin = np.broadcast_to(-rot.T @ pose[:, 3], directions.shape)
            rays = np.concatenate((origin, directions @ rot), axis=-1).astype(np.float32)
            hits = scene.cast_rays(o3d.core.Tensor(rays))
            visible = np.isfinite(hits["t_hit"].numpy())
            mesh_rgb = np.zeros_like(rgb)
            if visible.any():
                tris = faces[hits["primitive_ids"].numpy()[visible]]
                uv = hits["primitive_uvs"].numpy()[visible]
                weights = np.column_stack((1 - uv.sum(axis=1), uv))
                mesh_rgb[visible] = np.clip((weights[:, :, None] * colors[tris]).sum(axis=1)*255, 0, 255)
            points_rgb, occupied = cloud_view(xyz, cloud_rgb, pose, K, shape)
            comparison = np.hstack([panel(rgb, mask, f"{i:06d}  RGB + mask"),
                                    panel(points_rgb, mask, "RGB points"),
                                    panel(mesh_rgb, mask, "Poisson mesh")])
            path = folder / f"{i:06d}.png"
            if not cv2.imwrite(str(path), comparison):
                raise OSError(path)
            intersection = np.count_nonzero(visible & mask)
            writer.writerow([i, mask.sum(), (occupied & mask).sum(), (occupied & ~mask).sum(),
                             intersection, (visible & ~mask).sum(), (mask & ~visible).sum(),
                             intersection/max(1, (visible | mask).sum())])


def separated_views(poses, center, excluded):
    """Select at most one vote per 15-degree neighbourhood on the viewing sphere."""
    ids = sorted(set(poses) - set(excluded))
    directions = np.array([-poses[i][:, :3].T @ poses[i][:, 3] - center for i in ids])
    if not ids:
        return []
    lengths = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(lengths) & (lengths > 0)
    directions = directions[valid] / lengths[valid, None]
    ids = np.asarray(ids)[valid]
    selected = []
    nearest_cosine = np.full(len(ids), -1.0)
    while len(ids) and nearest_cosine.min() < np.cos(np.deg2rad(15)):
        j = int(nearest_cosine.argmin())
        selected.append(int(ids[j]))
        nearest_cosine = np.maximum(nearest_cosine, directions @ directions[j])
    return selected


def trim_unsupported_faces(mesh, cloud, poses, K, dist, shape, mask_at, excluded):
    xyz = np.asarray(cloud.points)
    tree = cKDTree(xyz)
    # The sixth neighbour measures sampling density in local world units.
    spacing = tree.query(xyz, k=[7])[0][:, 0]
    typical = spacing[np.isfinite(spacing) & (spacing > 0)]
    if not len(typical):
        raise ValueError("Insufficient distinct samples for mesh support.")
    radius = 2 * np.clip(spacing, np.percentile(typical, 10), np.percentile(typical, 95))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    centers = vertices[faces].mean(axis=1)
    distance, closest = tree.query(centers)
    weak = np.flatnonzero(distance > radius[closest])
    samples = centers[weak]
    outside = np.zeros(len(weak), dtype=np.int32)
    observed = np.zeros_like(outside)
    views = separated_views(poses, np.median(xyz, axis=0), excluded)
    h, w = shape
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    valid_pixel = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1)
    # Ignore small contour discrepancies and the artificial black rectification border.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i in views:
        mask = mask_at(i)
        if not mask.any():
            continue
        foreground = cv2.dilate(mask, kernel)
        camera = samples @ poses[i][:, :3].T + poses[i][:, 3]
        front = np.flatnonzero(camera[:, 2] > 0)
        uvz = camera[front] @ K.T
        uv = np.rint(uvz[:, :2] / uvz[:, 2:3])
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        x, y = uv[inside].astype(int).T
        valid = valid_pixel[y, x]
        rows = front[inside][valid]
        observed[rows] += 1
        outside[rows] += foreground[y[valid], x[valid]] == 0
    # Many foreground projections can occur through occlusion. Repeated clear
    # background still rules out occupancy, even when some views overlap the object.
    rejected = weak[(outside >= 3) & (outside * 4 >= observed)]
    stats = dict(input_triangles=len(faces), weak_support_triangles=len(weak),
                 removed_triangles=len(rejected), mask_frames=views)
    mesh.remove_triangles_by_index(rejected.tolist())
    mesh.remove_unreferenced_vertices()
    if not mesh.has_triangles():
        raise ValueError("No triangles survived multi-view support trimming.")
    mesh.compute_vertex_normals()
    return stats


def main():
    cfg, output = settings()
    frames, masks, key, reg, poses, K, dist, shape, _, mask_at, load = load_context(output)
    folder = output / "pointcloud"
    record = json.loads((folder / "depth_cache" / "manifest.json").read_text(encoding="utf-8"))
    cloud_path = folder / "object_points.ply"
    signature = input_signature(frames, masks, key, reg, shape, cfg)
    if record["input_signature"] != signature or record["pointcloud_sha256"] != sha256(cloud_path):
        raise ValueError("현재 정합·마스크·설정과 점군이 일치하지 않습니다. pointcloud 단계를 실행하세요.")
    opts = cfg["mesh"]
    # Texture the exact approved geometry when the reconstruction inputs match.
    for marker in sorted((output / "mesh").glob("*/result.json"), reverse=True):
        previous = json.loads(marker.read_text(encoding="utf-8"))
        surface = marker.parent / "surface.ply"
        if (previous.get("status") == "complete" and previous.get("trimming")
                and previous.get("input_signature") == signature and previous.get("settings") == opts
                and previous.get("pointcloud_sha256") == record["pointcloud_sha256"] and surface.is_file()):
            mesh = o3d.io.read_triangle_mesh(str(surface))
            save_textured_mesh(mesh, poses, K, previous["trimming"]["mask_frames"], load,
                               surface.with_name("surface_textured.glb"))
            return
    dest = output / "mesh" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    surface = dest / "surface.ply"
    cloud = o3d.io.read_point_cloud(str(cloud_path))
    if not cloud.has_colors() or not cloud.has_normals():
        raise ValueError("RGB and oriented normals are required for Screened Poisson.")
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=opts["depth"])
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise ValueError("Open3D Poisson produced no colored surface.")
    trimming = trim_unsupported_faces(mesh, cloud, poses, K, dist, shape, mask_at, record["held_out"])
    if not o3d.io.write_triangle_mesh(str(surface), mesh):
        raise OSError(surface)
    indices = record["held_out"] or record["anchors"][::cfg["pointcloud"]["validation_stride"]]
    compare(dest / "comparisons", mesh, cloud, indices, poses, K, shape, load)
    result = dict(status="complete", method="Open3D Screened Poisson", input_signature=signature,
                  pointcloud_sha256=record["pointcloud_sha256"], settings=opts, comparison_frames=indices,
                  independent_of_mvs=bool(record["held_out"]), triangles=len(mesh.triangles), trimming=trimming)
    (dest / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_textured_mesh(mesh, poses, K, trimming["mask_frames"], load, dest / "surface_textured.glb")
    print(f"[메시] {surface} / 비교 이미지 {len(indices)}장", flush=True)


if __name__ == "__main__":
    main()
