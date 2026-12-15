import os
import subprocess
import sys

from common.data_io import ROOT, SESSION_ENV, session_names, settings


def run_stage(name, script, session=None):
    print(f"[시작] {name}", flush=True)
    env = None if session is None else dict(os.environ, **{SESSION_ENV: session})
    result = subprocess.run([sys.executable, str(ROOT / script)], env=env)
    if result.returncode:
        print(f"[실패] {name} (종료 코드 {result.returncode})", file=sys.stderr, flush=True)
    else:
        print(f"[완료] {name}", flush=True)
    return result.returncode


def main():
    cfg, _ = settings()
    stages = (
        ("segmentation", "segmentation/segment.py"),
        ("camera_registration", "camera_registration/register.py"),
        ("pointcloud", "pointcloud/reconstruct.py"),
        ("mesh", "mesh/generate.py"),
    )
    enabled = cfg.get("run_stages")
    for name, _ in stages:
        if not isinstance(enabled, dict) or not isinstance(enabled.get(name), bool):
            raise ValueError(f"config.json의 run_stages.{name} 값을 true 또는 false로 지정하세요.")

    sessions = session_names(cfg)
    if sessions:
        from camera_registration.multisession import reusable_session
        if (not cfg["registration"].get("use_capture_sensors") or
                cfg["segmentation"].get("selection_mode") != "full_scene" or
                not cfg["pointcloud"].get("scene_depth_limit_m")):
            raise ValueError("통합에는 use_capture_sensors, full_scene, scene_depth_limit_m 설정이 필요합니다.")
        for session in sessions:
            for filename in ("video.mp4", "session_metadata.json", "gps.csv"):
                path = ROOT.parent / "input" / session / filename
                if not path.is_file():
                    raise FileNotFoundError(f"통합할 촬영 파일을 찾을 수 없습니다. {path}")
        # The final mesh is built once using the depth maps from every session.
        stages = stages[:-1]

    for index, session in enumerate(sessions or [None], 1):
        if session:
            print(f"[촬영 {index}/{len(sessions)}] {session}", flush=True)
            if cfg["multi_session"].get("reuse_existing", True) and reusable_session(session, cfg):
                print("[재사용] 기존 카메라 정합과 깊이 지도", flush=True)
                continue
        for name, script in stages:
            if not enabled[name]:
                print(f"[건너뜀] {name}", flush=True)
                continue
            code = run_stage(name, script, session)
            if code:
                return code
    if sessions and enabled["mesh"]:
        return run_stage("통합 모델", "merge_sessions.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
