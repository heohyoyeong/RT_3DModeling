"""View the current reconstruction. Press 1 for the point cloud or 2 for the mesh."""
import json

import open3d as o3d

from common.data_io import settings


def latest_mesh(output):
    manifest = output / "pointcloud" / "depth_cache" / "manifest.json"
    current = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    for marker in sorted((output / "mesh").glob("*/result.json"), reverse=True):
        try:
            result = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        surface = marker.parent / "surface.ply"
        if result.get("status") != "complete" or not surface.is_file():
            continue
        if current and any(result.get(k) != current.get(k) for k in ("pointcloud_sha256", "input_signature")):
            continue
        return surface
    raise FileNotFoundError("현재 점군에 해당하는 완성된 메시가 없습니다.")


def main():
    cfg, output = settings()
    options = cfg.get("viewer", {})
    path = output / "pointcloud" / "object_points.ply"
    cloud = o3d.io.read_point_cloud(str(path))
    if cloud.is_empty():
        raise ValueError(f"점군을 열 수 없습니다: {path}")

    viewer = o3d.visualization.VisualizerWithKeyCallback()
    if not viewer.create_window("1 Point cloud  |  2 Mesh", options.get("width", 1400), options.get("height", 850)):
        raise RuntimeError("뷰어 창을 열 수 없습니다.")
    active = cloud
    mesh = None

    def show(geometry):
        nonlocal active
        if geometry is not active and viewer.add_geometry(geometry, reset_bounding_box=False):
            viewer.remove_geometry(active, reset_bounding_box=False)
            active = geometry
        return False

    def show_mesh(_):
        nonlocal mesh
        if mesh is None:
            try:
                surface = latest_mesh(output)
                candidate = o3d.io.read_triangle_mesh(str(surface))
                if not candidate.has_triangles():
                    raise ValueError(f"삼각형이 없는 메시입니다: {surface}")
                if not candidate.has_vertex_normals():
                    candidate.compute_vertex_normals()
                mesh = candidate
            except (OSError, ValueError, RuntimeError) as error:
                print(error)
                return False
        return show(mesh)

    try:
        viewer.add_geometry(cloud)
        render = viewer.get_render_option()
        render.point_size = options.get("point_size", 2.5)
        render.background_color = options.get("background_color", [0.10, 0.11, 0.13])
        render.mesh_show_back_face = True
        viewer.register_key_callback(ord("1"), lambda _: show(cloud))
        viewer.register_key_callback(ord("2"), show_mesh)
        viewer.run()
    finally:
        viewer.destroy_window()


if __name__ == "__main__":
    main()
