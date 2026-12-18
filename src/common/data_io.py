"""Shared data contract. No depth estimation or mesh generation here."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION_ENV = "RT3D_ACTIVE_SESSION"


def session_names(cfg):
    options = cfg.get("multi_session", {})
    if not isinstance(options, dict) or not isinstance(options.get("enabled", False), bool):
        raise ValueError("config.json의 multi_session.enabled는 true 또는 false여야 합니다.")
    if not options.get("enabled"):
        return []
    names = options.get("sessions")
    if not isinstance(names, list) or len(names) < 1:
        raise ValueError("multi_session.sessions에 촬영 폴더 이름을 한 개 이상 지정하세요.")
    for name in names:
        if (not isinstance(name, str) or not name or name != name.strip() or
                name in (".", "..") or any(c in name for c in "/\\:") or name.endswith(".")):
            raise ValueError(f"multi_session.sessions에는 폴더 이름만 지정하세요. 잘못된 항목 {name!r}")
    if len(set(map(str.casefold, names))) != len(names):
        raise ValueError("multi_session.sessions에 중복된 촬영이 있습니다.")
    if not isinstance(options.get("reuse_existing", True), bool):
        raise ValueError("multi_session.reuse_existing은 true 또는 false여야 합니다.")
    if not isinstance(options.get("reuse_mesh", True), bool):
        raise ValueError("multi_session.reuse_mesh는 true 또는 false여야 합니다.")
    if not isinstance(options.get("remove_disconnected", False), bool):
        raise ValueError("multi_session.remove_disconnected는 true 또는 false여야 합니다.")
    return names


def merged_root(cfg):
    return (ROOT / cfg["multi_session"].get("output_dir", "../output/merged")).resolve()


def video_identity(video):
    stat = video.stat()
    return hashlib.sha256(f"{video}|{stat.st_size}|{stat.st_mtime_ns}|all|1".encode()).hexdigest()


def settings():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    # Only child stages receive the active session. Never rewrite the user's config.
    name = os.environ.get(SESSION_ENV)
    if name:
        if name not in session_names(cfg):
            raise ValueError(f"통합 설정에 없는 촬영입니다. {name}")
        cfg["input_video"] = f"../input/{name}/video.mp4"
        cfg["output_dir"] = f"../output/{name}"
    return cfg, (ROOT / cfg["output_dir"]).resolve()


def segmented_frames(output):
    stage = output / "segmentation"
    if stage.exists() or not (output / "segmentation_result.json").is_file():
        output = stage
    result = json.loads((output / "segmentation_result.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "frames.json").read_text(encoding="utf-8"))
    frames = [output / "frames" / row["file"] for row in manifest["frames"]]
    if settings()[0]["segmentation"].get("selection_mode") != "full_scene" or result.get("method") != "full_scene":
        raise ValueError("selection_mode는 full_scene만 지원합니다.")
    if not frames or result["frame_count"] != len(frames):
        raise ValueError("분할 결과와 프레임 목록이 일치하지 않습니다.")
    for path in frames:
        if not path.is_file():
            raise FileNotFoundError(path)
    return frames, [], result["video_key"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_context(output, select_roi=False):
    del select_roi
    import cv2
    import numpy as np
    frames, masks, key = segmented_frames(output)
    registration = output / "camera_registration" / "registration.npz"
    with np.load(registration) as reg:
        if str(reg["video_key"]) != key:
            raise ValueError("영상과 정합 파일 불일치")
        poses = dict(zip(map(int, reg["ids"]), reg["w2c"]))
        K, dist = reg["K"], reg["distortion"]
        h, w = map(int, reg["image_hw"])
        objects = {int(i): dict(zip(reg[f"ids_{i}"], reg[f"points_{i}"])) for i in reg["anchors"]}
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    valid_image = ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)).astype(np.uint8)
    valid_bool = valid_image.astype(bool)

    def mask_at(i):
        del i
        return valid_image

    def load(i):
        raw = cv2.imread(str(frames[i]), cv2.IMREAD_COLOR)
        if raw is None:
            raise OSError(frames[i])
        rect = cv2.remap(cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR), mx, my, cv2.INTER_LINEAR)
        return cv2.cvtColor(rect, cv2.COLOR_BGR2RGB), valid_bool

    return frames, masks, key, registration, poses, K, dist, (h, w), objects, mask_at, load


def input_signature(frames, masks, key, registration, shape, cfg):
    # Detect updated frame/mask files without rereading hundreds of RGB images.
    h = hashlib.sha256()
    for p in [*frames, *masks]:
        stat = p.stat()
        h.update(json.dumps([p.name, stat.st_size, stat.st_mtime_ns]).encode())
    signature = dict(
        video_key=key,
        registration_sha256=sha256(registration),
        frame_mask_stat_sha256=h.hexdigest(),
        shape=list(shape),
        method=cfg["pointcloud"].get("method", "hfpmvs_e4244a1_v1"),
        region_model=cfg["segmentation"]["model_id"],
        pointcloud=cfg["pointcloud"],
        selection_mode="full_scene",
        depth_policy="frame_bounds_with_verified_far_v1",
    )
    if cfg["pointcloud"].get("scene_depth_limit_m"):
        import numpy as np
        with np.load(registration) as data:
            if "capture_alignment" in data:
                signature["depth_policy"] = "metric_capture_multiview_v2"
    return signature
