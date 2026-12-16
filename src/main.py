"""Orchestrate Android capture preprocessing, camera registration, pointcloud, and mesh."""
import os
import subprocess
import sys
import time

from common.data_io import ROOT, SESSION_ENV, session_names, settings
from common.progress import PREFIX_ENV, fmt_time

STAGE_WEIGHTS = {
    "segmentation": 10.0,
    "camera_registration": 52.0,
    "pointcloud": 32.0,
    "mesh": 24.0,
}

STAGE_WEIGHTS_HIRES = {
    "segmentation": 4.0,
    "camera_registration": 30.0,
    "pointcloud": 66.0,
    "mesh": 36.0,
}


def run_stage(script, session=None, prefix=""):
    env = dict(os.environ)
    env["GLOG_minloglevel"] = "2"
    env["GLOG_stderrthreshold"] = "2"
    env["GLOG_alsologtostderr"] = "0"
    env["GLOG_logtostderr"] = "0"
    if session is not None:
        env[SESSION_ENV] = session
    if prefix:
        env[PREFIX_ENV] = prefix
    result = subprocess.run([sys.executable, str(ROOT / script)], env=env)
    return result.returncode


def main():
    cfg, _ = settings()
    stages = (
        ("segmentation", "segmentation/segment.py"),
        ("camera_registration", "camera_registration/register.py"),
        ("pointcloud", "pointcloud/reconstruct.py"),
    )
    enabled = cfg.get("run_stages")
    for name in (*dict(stages), "mesh"):
        if not isinstance(enabled, dict) or not isinstance(enabled.get(name), bool):
            raise ValueError(f"config.json의 run_stages.{name} 값을 true 또는 false로 지정하세요.")

    sessions = session_names(cfg)
    weights = STAGE_WEIGHTS_HIRES if cfg["pointcloud"].get("max_image_size", 640) >= 1024 else STAGE_WEIGHTS
    if sessions:
        from camera_registration.multisession import reusable_session

        if (not cfg["registration"].get("use_capture_sensors")
                or cfg["segmentation"].get("selection_mode") != "full_scene"
                or not cfg["pointcloud"].get("scene_depth_limit_m")):
            raise ValueError("통합에는 use_capture_sensors, full_scene, scene_depth_limit_m 설정이 필요합니다.")
        for session in sessions:
            for filename in ("video.mp4", "session_metadata.json", "gps.csv"):
                path = ROOT.parent / "input" / session / filename
                if not path.is_file():
                    raise FileNotFoundError(f"통합할 촬영 파일을 찾을 수 없습니다. {path}")

        reuse = cfg["multi_session"].get("reuse_existing", True)
        tasks = []
        for index, session in enumerate(sessions, 1):
            prefix = f"[{index}/{len(sessions)} {session}]"
            if reuse and reusable_session(session, cfg):
                print(f"{prefix} [재사용] 기존 카메라 정합과 깊이 지도", flush=True)
                continue
            for name, script in stages:
                if enabled[name]:
                    tasks.append((prefix, name, script, session, weights[name]))
                else:
                    print(f"{prefix} [{name}] 건너뜀", flush=True)
        if enabled["mesh"]:
            mesh_prefix = "[통합]" if len(sessions) >= 2 else f"[{sessions[0]}]"
            tasks.append((mesh_prefix, "mesh", "merge_sessions.py", None, weights["mesh"]))
    else:
        tasks = [
            ("", name, script, None, weights[name])
            for name, script in stages
            if enabled[name]
        ]
        if enabled["mesh"]:
            tasks.append(("[단일 메시]", "mesh", "merge_sessions.py", None, weights["mesh"]))

    if not tasks:
        print("실행할 단계가 없습니다.", flush=True)
        return 0

    total_weight = sum(t[4] for t in tasks)
    done_weight = 0.0
    run_start = time.perf_counter()

    for prefix, name, script, session, weight in tasks:
        code = run_stage(script, session=session, prefix=prefix)
        if code:
            print(f"[실패] {prefix} {name} (종료 코드 {code})", file=sys.stderr, flush=True)
            return code
        done_weight += weight
        pct = 100.0 * done_weight / total_weight
        elapsed = time.perf_counter() - run_start
        if pct < 100.0:
            eta = elapsed * (100.0 - pct) / pct
            print(
                f"=== 전체 진행 {pct:5.1f}% | 총 경과 {fmt_time(elapsed)} | 전체 예상 남음 ~{fmt_time(eta)} ===",
                flush=True,
            )
        else:
            print(f"=== 전체 완료 100.0% | 총 소요 {fmt_time(elapsed)} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
