"""View the current reconstruction. Press 1 for the point cloud or 2 for the mesh."""
import json
from pathlib import Path

import open3d as o3d

from common.data_io import merged_root, session_names, settings


def merged_model(cfg):
    names = session_names(cfg)
    if not names:
        return None
    root = merged_root(cfg)
    run = cfg.get("viewer", {}).get("merged_run", "latest")
    if run == "latest":
        markers = sorted(root.glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    elif isinstance(run, str) and run and Path(run).name == run and run not in (".", ".."):
        markers = [root / run / "result.json"]
    else:
        raise ValueError("viewer.merged_run에 latest 또는 통합 결과 폴더 이름을 지정하세요.")
    for marker in markers:
        try:
            report = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (report.get("status") == "complete" and report.get("alignment", {}).get("sessions") == names
                and (marker.parent / "surface_points.ply").is_file()
                and (marker.parent / "surface.ply").is_file()):
            return marker.parent
    raise FileNotFoundError(f"설정한 촬영 목록에 맞는 통합 결과가 없습니다. {root} / {run}")


def single_mesh_dir(output):
    for marker in sorted((output / "mesh").glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            report = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (report.get("status") == "complete"
                and (marker.parent / "surface_points.ply").is_file()
                and (marker.parent / "surface.ply").is_file()):
            return marker.parent
    return None


def main():
    cfg, output = settings()
    options = cfg.get("viewer", {})
    merged = merged_model(cfg)
    single_dir = None if merged else single_mesh_dir(output)
    mesh_dir = merged or single_dir
    if merged:
        print(f"[통합 모델] {merged}", flush=True)
        path = merged / "surface_points.ply"
    elif single_dir:
        print(f"[단일 모델] {single_dir}", flush=True)
        path = single_dir / "surface_points.ply"
    else:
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
            if not mesh_dir:
                print("생성된 메시가 없습니다. mesh 단계를 실행하세요.")
                return False
            try:
                surface = mesh_dir / "surface.ply"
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
