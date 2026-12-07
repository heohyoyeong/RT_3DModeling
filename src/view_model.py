#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive 3D result viewer + inspection report (no command-line arguments).

Run from anywhere: python src/view_model.py
Settings come from src/config.json. Requires trimesh and open3d.

PLY mesh and PLY point clouds are both supported. Also supports OBJ and GLB.
This viewer checks file structure, not geometric reconstruction accuracy.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import traceback

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
MODEL_EXTENSIONS = {".ply", ".obj", ".glb"}
DEFAULT_VIEWER = {
    "file": "", "point_size": 2.5, "show_coordinate_frame": True,
    "show_wireframe": False, "background_color": [0.10, 0.11, 0.13],
    "width": 1400, "height": 850,
}


def read_settings():
    config_path = ROOT / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"프로젝트 루트에 config.json이 없습니다: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("config.json: JSON 객체가 필요합니다")
    options = {**DEFAULT_VIEWER, **cfg.get("viewer", {})}
    if not isinstance(options["file"], str):
        raise ValueError("viewer.file에는 문자열을 지정하세요")
    if not (0.5 <= float(options["point_size"]) <= 20):
        raise ValueError("viewer.point_size는 0.5~20이어야 합니다")
    output = Path(cfg.get("output_dir", "output"))
    if not output.is_absolute():
        output = ROOT / output
    return cfg, options, output.resolve()


def resolve_model_path(spec: str, output_dir: Path):
    """viewer.file can be absolute, root-relative, output-relative, or empty."""
    spec = spec.strip()
    if spec.strip():
        raw = Path(spec.strip())
        if raw.is_absolute():
            file = raw
        elif (ROOT / raw).is_file():
            file = ROOT / raw
        else:
            file = output_dir / raw
        file = file.resolve()
        if not file.is_file():
            raise FileNotFoundError(f"설정된 3D 파일을 찾을 수 없습니다: {file}")
        return file
    for relative in ("pointcloud/object_points.ply", "modeling_3d/object_points.ply"):
        f = output_dir / relative
        if f.is_file():
            return f.resolve()
    raise FileNotFoundError(f"점군 없음: {output_dir / 'pointcloud'}")


def latest_mesh(output_dir, textured=False):
    manifest=output_dir/"pointcloud/depth_cache/manifest.json"
    current=json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    for marker in sorted((output_dir / "mesh").glob("*/result.json"), reverse=True):
        try:
            data=json.loads(marker.read_text(encoding="utf-8"))
            surface=marker.parent/"surface.ply"
            if current is not None and (data.get("pointcloud_sha256")!=current.get("pointcloud_sha256")
                                        or data.get("input_signature")!=current.get("input_signature")):
                continue
            if data.get("status")=="complete" and surface.is_file():
                if textured:
                    photo = marker.parent / "surface_textured.glb"
                    if not photo.is_file():
                        raise FileNotFoundError(f"최신 메시의 텍스처 결과가 없습니다: {photo}")
                    return photo
                return surface
        except FileNotFoundError:
            raise
        except (OSError, ValueError):
            continue
    raise FileNotFoundError("완료된 mesh 결과 없음. mesh 단계를 실행하세요.")


def load_geometries(path: Path):
    if path.suffix.lower() not in MODEL_EXTENSIONS:
        raise ValueError(f"지원하지 않는 파일 형식: {path.suffix} (PLY/OBJ/GLB 지원)")
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = trimesh.load(str(path), process=False)
    # GLB often contains multiple meshes/nodes with individual transforms. Scene.dump()
    # returns copies of geometries with node transforms applied, preserving placement.
    if isinstance(loaded, trimesh.Scene):
        items = list(loaded.dump(concatenate=False))
    else:
        items = [loaded]
    result = []
    for item in items:
        if isinstance(item, trimesh.Trimesh):
            if len(item.vertices):
                result.append(item)
        elif isinstance(item, trimesh.points.PointCloud):
            if len(item.vertices):
                result.append(item)
    if not result:
        raise ValueError(f"표시할 점이나 메시가 없습니다: {path.name}")
    return result


def _rgb_from_trimesh_mesh(mesh: trimesh.Trimesh):
    """Vertex RGB in [0,1] if the source has mesh colors; else None."""
    kind = getattr(mesh.visual, "kind", None)
    try:
        if kind == "vertex":
            cols = np.asarray(mesh.visual.vertex_colors)
        elif kind == "face" and len(mesh.faces):
            face_colors = np.asarray(mesh.visual.face_colors, dtype=np.float64)
            if face_colors.ndim != 2 or face_colors.shape[1] < 3:
                return None
            # Average adjacent face colors at shared vertices; no fake color for
            # an uncolored mesh. Works with older and newer trimesh versions.
            cols = np.zeros((len(mesh.vertices), 3), dtype=np.float64)
            counts = np.zeros((len(mesh.vertices),), dtype=np.float64)
            np.add.at(cols, mesh.faces.reshape(-1), np.repeat(face_colors[:, :3], 3, axis=0))
            np.add.at(counts, mesh.faces.reshape(-1), 1)
            cols /= np.maximum(counts[:, None], 1)
        else:
            return None
        if cols.ndim == 2 and cols.shape[0] == len(mesh.vertices) and cols.shape[1] >= 3:
            return np.clip(cols[:, :3].astype(np.float64) / 255.0, 0, 1)
    except (AttributeError, ValueError, TypeError, IndexError):
        pass
    return None


def _rgb_from_trimesh_cloud(cloud: trimesh.points.PointCloud):
    try:
        cols = np.asarray(cloud.colors)
        if cols.ndim == 2 and cols.shape[0] == len(cloud.vertices) and cols.shape[1] >= 3:
            return np.clip(cols[:, :3].astype(np.float64) / 255.0, 0, 1)
    except (AttributeError, ValueError, TypeError):
        pass
    return None


def inspect_geometries(path: Path, items: list, output_dir: Path):
    vertices = triangles = points = meshes = clouds = 0
    colors = False
    bbox_min = np.full(3, np.inf)
    bbox_max = np.full(3, -np.inf)
    bad_xyz = 0
    for g in items:
        xyz = np.asarray(g.vertices)
        valid = np.isfinite(xyz).all(axis=1)
        bad_xyz += int((~valid).sum())
        if valid.any():
            bbox_min = np.minimum(bbox_min, xyz[valid].min(axis=0))
            bbox_max = np.maximum(bbox_max, xyz[valid].max(axis=0))
        if isinstance(g, trimesh.Trimesh):
            meshes += 1
            vertices += len(g.vertices)
            triangles += len(g.faces)
            colors |= g.visual.kind == "texture" or _rgb_from_trimesh_mesh(g) is not None
        else:
            clouds += 1
            points += len(g.vertices)
            colors |= _rgb_from_trimesh_cloud(g) is not None
    if not np.isfinite(bbox_min).all():
        raise ValueError("유효한 XYZ 좌표가 없습니다")
    if bad_xyz:
        raise ValueError(f"NaN/Inf XYZ가 {bad_xyz:,}개 있어 렌더링할 수 없습니다")
    size = bbox_max - bbox_min
    input_files = []
    if output_dir.exists():
        for f in sorted(output_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in MODEL_EXTENSIONS:
                input_files.append({"name": f.name, "size_mb": round(f.stat().st_size / 1048576, 2)})

    report = {
        "file": str(path), "file_size_mb": round(path.stat().st_size / 1048576, 2),
        "type": "mesh" if meshes and not clouds else "pointcloud" if clouds and not meshes else "mixed",
        "mesh_objects": meshes, "pointcloud_objects": clouds,
        "vertices": int(vertices), "triangles": int(triangles), "points": int(points),
        "has_colors": bool(colors),
        "bounding_box_min": bbox_min.astype(float).tolist(),
        "bounding_box_max": bbox_max.astype(float).tolist(),
        "size_xyz_relative": size.astype(float).tolist(),
        "available_3d_files": input_files,
        "notes": [],
    }
    if triangles == 0:
        report["notes"].append("삼각형이 없어 표면 메시가 아닌 포인트클라우드입니다")
    if np.any(size <= 1e-10):
        report["notes"].append("XYZ 범위 중 0에 가까운 축이 있습니다: 평면/퇴화 형상 가능")
    if path.parent.resolve() == output_dir.resolve():
        for extra in ("diagnostics.json", "result.json"):
            p = output_dir / extra
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8-sig"))
                    report[extra.replace(".json", "")] = {
                        k: data[k] for k in (
                            "method", "frames", "preprocess_mode", "unit", "vertices", "triangles",
                            "point_count", "tsdf_faces_before_fallback", "warning",
                        ) if k in data
                    }
                except (OSError, ValueError) as exc:
                    report["notes"].append(f"{extra} 읽기 실패: {exc}")
    method = report.get("diagnostics", {}).get("method") or report.get("result", {}).get("method")
    if method == "depth_mesh":
        report["notes"].append("깊이맵을 시점별 삼각형으로 변환한 결과입니다. 여러 면이 겹칠 수 있습니다")
    if method == "tsdf":
        report["notes"].append("다중 시점 TSDF 융합 결과입니다. 정확도/폐곡면 여부는 별도 확인 필요")
    report["notes"].append("RGB 영상 기반 복원은 절대 미터 크기가 검증되지 않았습니다")
    report["notes"].append("모델 로드 성공만으로 원본 물체와의 형상 일치를 보장하지 않습니다")
    return report


def save_and_print_report(report: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "model_inspection.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print(f"[3D 파일] {report['file']}")
    print(f"[종류] {report['type']} / 용량 {report['file_size_mb']:.2f} MB")
    print(f"[구성] 메시 {report['mesh_objects']}개 / 포인트클라우드 {report['pointcloud_objects']}개")
    print(f"[개수] 정점 {report['vertices']:,} / 삼각형 {report['triangles']:,} / 점 {report['points']:,}")
    print(f"[색상] {'있음' if report['has_colors'] else '없음'}")
    print(f"[XYZ 최소] {np.round(report['bounding_box_min'], 4).tolist()}")
    print(f"[XYZ 최대] {np.round(report['bounding_box_max'], 4).tolist()}")
    print(f"[XYZ 크기(상대 단위)] {np.round(report['size_xyz_relative'], 4).tolist()}")
    method = report.get("diagnostics", {}).get("method") or report.get("result", {}).get("method")
    if method:
        print(f"[복원 알고리즘] {method}")
    for msg in report["notes"]:
        print(f"[참고] {msg}")
    print(f"[분석 저장] {report_path}")
    print("=" * 68 + "\n")


def _to_open3d(items):
    # Import only when opening a GUI. File analysis is usable without a GUI.
    import open3d as o3d

    display = []
    for item in items:
        xyz = np.ascontiguousarray(np.asarray(item.vertices), dtype=np.float64)
        if isinstance(item, trimesh.Trimesh):
            if len(item.faces) == 0:
                obj = o3d.geometry.PointCloud()
                obj.points = o3d.utility.Vector3dVector(xyz)
                rgb = _rgb_from_trimesh_mesh(item)
                if rgb is not None:
                    obj.colors = o3d.utility.Vector3dVector(rgb)
                display.append(obj)
                continue
            obj = o3d.geometry.TriangleMesh()
            obj.vertices = o3d.utility.Vector3dVector(xyz)
            obj.triangles = o3d.utility.Vector3iVector(np.asarray(item.faces, dtype=np.int32))
            rgb = _rgb_from_trimesh_mesh(item)
            if item.visual.kind == "texture" and item.visual.uv is not None:
                material = item.visual.material
                image = getattr(material, "baseColorTexture", None)
                if image is None:
                    image = getattr(material, "image", None)
                if image is None:
                    raise ValueError("메시 텍스처 이미지가 없습니다.")
                uv = np.asarray(item.visual.uv)[np.asarray(item.faces)].reshape(-1, 2)
                obj.triangle_uvs = o3d.utility.Vector2dVector(uv)
                obj.triangle_material_ids = o3d.utility.IntVector(np.zeros(len(item.faces), dtype=np.int32))
                pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[::-1])
                obj.textures = [o3d.geometry.Image(pixels)]
            elif rgb is not None:
                obj.vertex_colors = o3d.utility.Vector3dVector(rgb)
            else:
                obj.paint_uniform_color([0.78, 0.81, 0.87])
            obj.compute_vertex_normals()
            if item.visual.kind == "texture":
                obj.vertex_normals = o3d.utility.Vector3dVector(np.asarray(item.vertex_normals).copy())
        else:
            obj = o3d.geometry.PointCloud()
            obj.points = o3d.utility.Vector3dVector(xyz)
            rgb = _rgb_from_trimesh_cloud(item)
            if rgb is not None:
                obj.colors = o3d.utility.Vector3dVector(rgb)
            else:
                obj.paint_uniform_color([0.83, 0.86, 0.90])
        display.append(obj)
    return display


def _choose_file(initial_dir: Path):
    # Windows standard file-selection dialog. Called only when O is pressed.
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selection = filedialog.askopenfilename(
            parent=root,
            title="3D 파일 선택 (PLY / OBJ / GLB)",
            initialdir=str(initial_dir),
            filetypes=[("3D models", "*.ply *.obj *.glb"), ("All files", "*.*")],
        )
        root.destroy()
        return Path(selection) if selection else None
    except Exception as exc:
        print(f"[파일 대화상자 오류] {exc}")
        return None


def print_help():
    print("\n[3D 뷰어 조작]")
    print("  왼쪽 드래그: 회전 / 휠: 확대축소 / Ctrl+왼쪽 드래그: 이동")
    print("  1 또는 5: RGB 점군 / 4: 정점색 메시 / 6: 사진 텍스처 메시")
    print("  7: SAM2 삭제 후보만 / 8: 정상 점군 + 빨간 삭제 후보")
    print("  9: SAM2 영역별 색상 / T: Track ID 선택(하위 영역 포함) / U: 미분류 점군")
    print("  0: 영역 융합 단계 탈락 후보 / O: 다른 PLY/OBJ/GLB 선택")
    print("  I: 현재 3D 파일 통계 출력 및 JSON 저장")
    print("  R: 현재 파일 다시 읽기")
    print("  A: 좌표축 표시/숨기기 / W: 메시 와이어프레임 켜기/끄기")
    print("  Y: 화면과 카메라 저장 / H: 도움말 / Q 또는 ESC: 뷰어 종료\n")


def launch_viewer(file: Path, output_dir: Path, options: dict):
    import open3d as o3d

    visualizer = o3d.visualization.VisualizerWithKeyCallback()
    ok = visualizer.create_window(
        window_name="RT_3DModeling - 3D Viewer",
        width=int(options["width"]), height=int(options["height"]),
    )
    if not ok:
        raise RuntimeError("Open3D 창 생성 실패: Windows 그래픽 드라이버/원격 데스크톱 환경을 확인하세요")

    opt = visualizer.get_render_option()
    opt.point_size = float(options["point_size"])
    opt.mesh_show_back_face = True
    opt.mesh_show_wireframe = bool(options["show_wireframe"])
    opt.background_color = np.asarray(options["background_color"], dtype=np.float64)
    current = {"path": None, "objects": [], "axis": None, "report": None,
               "axis_enabled": bool(options["show_coordinate_frame"])}

    def show(path: Path, preserve_camera=False):
        path = path.resolve()
        items = load_geometries(path)
        report = inspect_geometries(path, items, path.parent)
        rendered = _to_open3d(items)
        if not rendered:
            raise ValueError("렌더링할 유효한 3D 도형이 없습니다")
        # Finish I/O/conversion before touching the existing scene.
        camera = (visualizer.get_view_control().convert_to_pinhole_camera_parameters()
                  if current["path"] is not None and (preserve_camera or current["path"] == path) else None)
        visualizer.clear_geometries()
        for obj in rendered:
            visualizer.add_geometry(obj, reset_bounding_box=True)
        xyz_size = np.asarray(report["size_xyz_relative"], dtype=np.float64)
        axis_size = max(float(np.linalg.norm(xyz_size)) * 0.12, 1e-3)
        center = (np.asarray(report["bounding_box_min"]) + np.asarray(report["bounding_box_max"])) * 0.5
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size, origin=center)
        if current["axis_enabled"]:
            visualizer.add_geometry(axis, reset_bounding_box=False)
        current.update(path=path, objects=rendered, axis=axis, report=report)
        visualizer.reset_view_point(True)
        if camera is not None:
            visualizer.get_view_control().convert_from_pinhole_camera_parameters(camera, allow_arbitrary=True)
        visualizer.update_renderer()
        print(f"[표시] {path}", flush=True)
        return False

    def load_named(name):
        try:
            show(resolve_model_path(name, output_dir), preserve_camera=True)
        except Exception as exc:
            print(f"[열기 실패] {type(exc).__name__}: {exc}")
        return False

    def show_rejected(vis, overlay=False):
        try:
            folder = output_dir / "pointcloud"
            report = json.loads((folder/"sam2_fusion_summary.json").read_text(encoding="utf-8"))
            count = int(report.get("proposed_removed",0))
            print(f"[SAM2] 상태={report['status']} / 후보={count:,} / 실제 삭제={report['removed']:,}")
            if not count:
                print("[SAM2] 삭제 후보 0개. 현재 화면을 유지합니다.")
                return False
            path = folder/"rejected_candidates.ply"
            if not overlay:
                return show(path,preserve_camera=True)
            candidates = _to_open3d(load_geometries(path))
            show(resolve_model_path("", output_dir),preserve_camera=True)
            for obj in candidates:
                obj.paint_uniform_color([1.,0.15,0.12])
                vis.add_geometry(obj,reset_bounding_box=False)
            current["objects"].extend(candidates)
            vis.update_renderer()
            print(f"[SAM2 비교] RGB 최종 점군 + 빨간 후보 {count:,}점")
        except Exception as exc:
            print(f"[SAM2 후보 열기 실패] {exc}")
        return False

    def show_region_file(vis, name):
        try:
            folder = output_dir/'pointcloud'
            result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
            if name not in result.get('sam2_region_outputs',[]):
                raise ValueError('현재 실행 결과에 SAM2 영역 파일이 없습니다.')
            path = folder/name
            cloud = o3d.io.read_point_cloud(str(path))
            if not cloud.has_points():
                print(f'[SAM2] {name}: 0점, 현재 화면 유지')
                return False
            return show(path,preserve_camera=True)
        except Exception as exc:
            print(f'[SAM2 영역 표시 실패] {exc}')
        return False

    def choose_track(vis):
        try:
            from common.data_io import sha256
            folder = output_dir/'pointcloud'
            result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
            counts = json.loads((folder/'region_counts.json').read_text(encoding='utf-8'))
            if 'point_regions.npz' not in result.get('sam2_region_outputs',[]):
                raise ValueError('현재 실행 결과에 SAM2 영역 정보가 없습니다.')
            import tkinter as tk
            from tkinter import simpledialog
            root = tk.Tk(); root.withdraw()
            try:
                label = simpledialog.askinteger('SAM2 Track ID',
                     'review.html의 Track ID를 입력하세요.\nIDs: '+', '.join(map(str,counts['available_track_ids'])),parent=root,minvalue=0)
            finally:
                root.destroy()
            if label is None:
                return False
            if label not in counts['available_track_ids']:
                raise ValueError(f'Track {label} 없음')
            source = folder/'object_points.ply'
            if sha256(source)!=result['pointcloud_sha256']:
                raise ValueError('Point Cloud와 영역 출처 파일이 서로 다른 실행 결과입니다.')
            with np.load(folder/'point_regions.npz',allow_pickle=False) as data:
                frames,xy = data['frame'],data['xy']
                if len(data['track_id'])!=len(frames) or len(xy)!=len(frames):
                    raise ValueError('영역 출처 형식 불일치')
            cloud = o3d.io.read_point_cloud(str(source))
            if len(cloud.points)!=len(frames):
                raise ValueError('영역 출처와 PLY 정점 수 불일치')
            selected = np.zeros(len(frames),bool)
            mask_dir = folder/result['sam2_region_mask_workspace']
            for i in np.unique(frames):
                rows = np.flatnonzero(frames==i)
                with np.load(mask_dir/f'{i:06d}.npz',allow_pickle=False) as data:
                    idx = np.flatnonzero(data['ids']==label)
                    if not len(idx):
                        continue
                    x,y = xy[rows].T
                    bits = data['masks'][idx[0]]
                    selected[rows] = (bits[y,x//8] & (128>>(x%8)))!=0
            if not selected.any():
                print(f'[SAM2] Track {label}: 0점, 현재 화면 유지')
                return False
            chosen = cloud.select_by_index(np.flatnonzero(selected))
            camera = vis.get_view_control().convert_to_pinhole_camera_parameters()
            vis.clear_geometries()
            vis.add_geometry(chosen,reset_bounding_box=True)
            if current['axis_enabled'] and current['axis'] is not None:
                vis.add_geometry(current['axis'],reset_bounding_box=False)
            report = inspect_geometries(source,[trimesh.points.PointCloud(np.asarray(chosen.points),colors=(np.asarray(chosen.colors)*255).astype(np.uint8))],folder)
            report['sam2_track_id'] = int(label)
            current.update(path=source,objects=[chosen],report=report)
            vis.get_view_control().convert_from_pinhole_camera_parameters(camera,allow_arbitrary=True)
            vis.update_renderer()
            print(f'[SAM2] Track {label}: {int(selected.sum()):,}점 (중첩/하위 마스크 포함)')
        except Exception as exc:
            print(f'[SAM2 Track 선택 실패] {exc}')
        return False

    def open_dialog(vis):
        candidate = _choose_file(current["path"].parent if current["path"] else output_dir)
        if candidate is not None:
            try:
                show(candidate)
            except Exception as exc:
                print(f"[열기 실패] {type(exc).__name__}: {exc}")
                traceback.print_exc()
        return False

    def report_again(vis):
        if current["path"] and current["report"] is not None:
            save_and_print_report(current["report"], output_dir)
        return False

    def reload(vis):
        if current["path"]:
            try:
                show(current["path"])
            except Exception as exc:
                print(f"[새로고침 실패] {exc}")
        return False

    def toggle_axis(vis):
        axis = current["axis"]
        if axis is not None:
            if current["axis_enabled"]:
                vis.remove_geometry(axis, reset_bounding_box=False)
            else:
                vis.add_geometry(axis, reset_bounding_box=False)
            current["axis_enabled"] = not current["axis_enabled"]
            vis.update_renderer()
        return False

    def toggle_wire(vis):
        ro = vis.get_render_option()
        ro.mesh_show_wireframe = not ro.mesh_show_wireframe
        vis.update_renderer()
        print(f"[와이어프레임] {'ON' if ro.mesh_show_wireframe else 'OFF'}")
        return False

    def screenshot(vis):
        stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
        save_dir = Path(output_dir) / "ScreenShot"
        save_dir.mkdir(parents=True, exist_ok=True)
        dest = save_dir / f"ScreenCapture_{stamp}.png"
        vis.capture_screen_image(str(dest), do_render=True)
        camera_path = save_dir / f"ScreenCamera_{stamp}.json"
        camera = vis.get_view_control().convert_to_pinhole_camera_parameters()
        o3d.io.write_pinhole_camera_parameters(str(camera_path), camera)
        print(f"[캡처 저장] {dest}")
        return False

    try:
        def open_mesh(vis, textured=False):
            try:
                return load_named(str(latest_mesh(output_dir, textured=textured)))
            except Exception as exc:
                print(f"[Mesh 열기 실패] {exc}")
                return False

        for key in ("1", "5"):
            visualizer.register_key_callback(ord(key), lambda v: load_named(""))
        visualizer.register_key_callback(ord("4"), open_mesh)
        visualizer.register_key_callback(ord("6"), lambda vis: open_mesh(vis, textured=True))
        visualizer.register_key_callback(ord("7"), show_rejected)
        visualizer.register_key_callback(ord("8"), lambda vis: show_rejected(vis,overlay=True))
        visualizer.register_key_callback(ord("9"), lambda v: show_region_file(v,"region_points.ply"))
        visualizer.register_key_callback(ord("U"), lambda v: show_region_file(v,"unknown_region_points.ply"))
        visualizer.register_key_callback(ord("0"), lambda v: show_region_file(v,"region_gate_rejected.ply"))
        visualizer.register_key_callback(ord("T"), choose_track)
        visualizer.register_key_callback(ord("O"), open_dialog)
        visualizer.register_key_callback(ord("I"), report_again)
        visualizer.register_key_callback(ord("R"), reload)
        visualizer.register_key_callback(ord("A"), toggle_axis)
        visualizer.register_key_callback(ord("W"), toggle_wire)
        visualizer.register_key_callback(ord("Y"), screenshot)
        visualizer.register_key_callback(ord("H"), lambda v: (print_help(), False)[1])
        print_help()
        show(file)
        visualizer.run()
    finally:
        visualizer.destroy_window()


def main():
    _, options, outdir = read_settings()
    target = resolve_model_path(options["file"], outdir)
    print(f"[설정] {ROOT / 'config.json'}")
    print(f"[3D 파일] {target}")
    launch_viewer(target, outdir, options)


if __name__ == "__main__":
    main()
