"""Mesh the saved multiview point observations and compare in registered cameras."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data_io import input_signature, load_context, settings, sha256
from depth_surface import build_mesh
from observed_surface import build_mesh as observed_mesh, join_surface
from texture import save_textured_mesh

BASE_METHOD = "OpenCV multibaseline stereo + Open3D scalable TSDF v1"
METHOD = BASE_METHOD + " + multiview gap repair v1"
CAPTURE_METHOD = "Sensor-scaled GoMVS + verified depth TSDF v1"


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
    depth = np.full(shape, np.nan, np.float32)
    depth[y[visible], x[visible]] = camera[ids[visible], 2]
    return rendered, occupied, depth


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
                         "mesh_inside_px", "mesh_outside_px", "mesh_missing_px", "mesh_iou",
                         "cloud_depth_match_2pct_px", "mesh_front_of_cloud_2pct_px",
                         "mesh_behind_cloud_2pct_px", "cloud_without_mesh_px"])
        for i in indices:
            rgb, mask = load(i)
            pose = poses[i]
            rot = pose[:, :3]
            origin = np.broadcast_to(-rot.T @ pose[:, 3], directions.shape)
            rays = np.concatenate((origin, directions @ rot), axis=-1).astype(np.float32)
            hits = scene.cast_rays(o3d.core.Tensor(rays))
            mesh_z = hits["t_hit"].numpy()
            visible = np.isfinite(mesh_z)
            mesh_rgb = np.zeros_like(rgb)
            if visible.any():
                tris = faces[hits["primitive_ids"].numpy()[visible]]
                uv = hits["primitive_uvs"].numpy()[visible]
                weights = np.column_stack((1 - uv.sum(axis=1), uv))
                mesh_rgb[visible] = np.clip((weights[:, :, None] * colors[tris]).sum(axis=1)*255, 0, 255)
            points_rgb, occupied, point_z = cloud_view(xyz, cloud_rgb, pose, K, shape)
            comparison = np.hstack([panel(rgb, mask, f"{i:06d}  RGB + mask"),
                                    panel(points_rgb, mask, "RGB points"),
                                    panel(mesh_rgb, mask, "Multiview mesh")])
            path = folder / f"{i:06d}.png"
            if not cv2.imwrite(str(path), comparison):
                raise OSError(path)
            intersection = np.count_nonzero(visible & mask)
            writer.writerow([i, mask.sum(), (occupied & mask).sum(), (occupied & ~mask).sum(),
                             intersection, (visible & ~mask).sum(), (mask & ~visible).sum(),
                             intersection/max(1, (visible | mask).sum()),
                             np.count_nonzero(occupied & visible & (np.abs(mesh_z-point_z) <= .02*point_z)),
                             np.count_nonzero(occupied & visible & (mesh_z < .98*point_z)),
                             np.count_nonzero(occupied & visible & (mesh_z > 1.02*point_z)),
                             np.count_nonzero(occupied & ~visible)])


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


def route_views(frames, poses):
    """Cover both forward translation and pans around a fixed position."""
    keep = []
    for i in frames:
        pose = poses[i]
        center = -pose[:,:3].T @ pose[:,3]
        if not keep or np.linalg.norm(center-last) >= .65 or pose[2,:3]@axis < np.cos(np.deg2rad(14)):
            keep.append(i)
            last, axis = center, pose[2,:3]
    if keep and keep[-1] != frames[-1]:
        keep.append(frames[-1])
    return keep


def main():
    cfg, output = settings()
    frames, masks, key, reg, poses, K, _, shape, _, _, load = load_context(output)
    folder = output / "pointcloud"
    cache = folder / "depth_cache"
    record = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    capture = bool(record.get("verified_depths"))
    method = CAPTURE_METHOD if capture else METHOD
    cloud_path = folder / "object_points.ply"
    signature = input_signature(frames, masks, key, reg, shape, cfg)
    cloud_hash = sha256(cloud_path)
    if record["input_signature"] != signature or record["pointcloud_sha256"] != cloud_hash:
        raise ValueError("현재 설정·등록 영상이 저장된 점군과 일치하는지 확인하세요.")
    mesh_dir = output / "mesh"
    base_marker = None
    for marker in sorted(mesh_dir.glob("*/result.json"), reverse=True):
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if (previous.get("status") != "complete"
                or previous.get("pointcloud_workspace") != record["workspace"]
                or previous.get("input_signature") != signature or previous.get("pointcloud_sha256") != cloud_hash
                or not (marker.parent / "surface.ply").is_file()):
            continue
        if previous.get("method") == BASE_METHOD and base_marker is None:
            base_marker = marker
        if previous.get("method") == method:
            textured = marker.parent / "surface_textured.glb"
            if not textured.is_file():
                mesh = o3d.io.read_triangle_mesh(str(marker.parent / "surface.ply"))
                save_textured_mesh(mesh, poses, K, previous["texture_frames"], load, textured, z_up=capture)
            print(f"[메시] 기존 결과: {marker.parent}", flush=True)
            return

    cloud = o3d.io.read_point_cloud(str(cloud_path))
    print(f"[메시] 기존 RGB 점군 {len(cloud.points):,}점 / 다시점 깊이 융합", flush=True)
    if base_marker is None:
        mesh, stats = build_mesh(cloud, cache, record, poses, K, shape, load)
    else:
        mesh = o3d.io.read_triangle_mesh(str(base_marker.parent / "surface.ply"))
        stats = json.loads(base_marker.read_text(encoding="utf-8"))["observations"]
        print(f"[메시] 저장된 깊이 메시 재사용: {base_marker.parent.name}",flush=True)
    fusion = cache / record["workspace"]
    depths = cache / record.get("depth_workspace", record["workspace"])
    if not capture:
        patch, repair = observed_mesh(cloud, fusion/"sam2_fusion"/"point_regions.npz",
                                      depths, poses, fused_root=fusion, base_mesh=mesh)
        mesh, repair["joined_vertices"] = join_surface(mesh, patch, stats["voxel_size"])
        stats["gap_repair"] = repair
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise ValueError("여러 시점에서 지지된 색상 삼각형이 없습니다.")
    dest = mesh_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    surface = dest / "surface.ply"
    if not o3d.io.write_triangle_mesh(str(surface), mesh):
        raise OSError(surface)
    print(f"[메시] {len(mesh.triangles):,}면 / {surface}", flush=True)
    held = record["held_out"]
    indices = held or record["anchors"][::cfg["pointcloud"]["validation_stride"]]
    compare(dest / "comparisons", mesh, cloud, indices, poses, K, shape, load)
    views = (route_views(record["anchors"],poses) if capture else
             separated_views(poses, np.median(np.asarray(cloud.points), axis=0), held))
    print(f"[텍스처] {len(views)} views",flush=True)
    save_textured_mesh(mesh, poses, K, views, load, dest / "surface_textured.glb", z_up=capture)
    result = dict(status="complete", method=method, input_signature=signature,
                  pointcloud_sha256=cloud_hash, pointcloud_workspace=record["workspace"],
                  comparison_frames=indices, independent_of_mvs=bool(held), texture_frames=views,
                  triangles=len(mesh.triangles), observations=stats)
    (dest / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
