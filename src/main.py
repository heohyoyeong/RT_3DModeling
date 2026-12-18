"""Orchestrate Android capture preprocessing, camera registration, pointcloud, and mesh."""
import json
import os
import subprocess
import sys
import time

from common.data_io import ROOT, SESSION_ENV, session_names, settings
from common.progress import PLAN_ENV, PREFIX_ENV, estimate, fmt_time, record_timing, workload


def run_stage(script, session=None, prefix="", timing=(0, 0)):
    env = dict(os.environ)
    env[PLAN_ENV] = json.dumps(timing)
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
    run_start = time.perf_counter()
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
    if sessions:
        from camera_registration.multisession import reusable_session
        from camera_registration.capture import registration_current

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
            if reuse and registration_current(session, cfg):
                print(f"{prefix} [재사용] 기존 프레임·카메라 정합", flush=True)
                if enabled["pointcloud"]:
                    tasks.append((prefix, "pointcloud", "pointcloud/reconstruct.py", session))
                continue
            for name, script in stages:
                if enabled[name]:
                    tasks.append((prefix, name, script, session))
                else:
                    print(f"{prefix} [{name}] 건너뜀", flush=True)
        if enabled["mesh"]:
            mesh_prefix = "[통합]" if len(sessions) >= 2 else f"[{sessions[0]}]"
            tasks.append((mesh_prefix, "mesh", "merge_sessions.py", None))
    else:
        tasks = [
            ("", name, script, None)
            for name, script in stages
            if enabled[name]
        ]
        if enabled["mesh"]:
            tasks.append(("[단일 메시]", "mesh", "merge_sessions.py", None))

    if not tasks:
        print("실행할 단계가 없습니다.", flush=True)
        return 0

    counts = {name: workload(cfg, [name] if name else []) for name in sessions or [None]}

    def plan(task):
        _, stage, _, session = task
        if stage == "mesh":
            total = tuple(map(sum, zip(*counts.values())))
            return estimate(stage, cfg, total, multi=len(sessions) > 1)
        return estimate(stage, cfg, counts[session])

    def update_anchors(session):
        import numpy as np
        folder = ROOT.parent / "output" / session if session else (ROOT / cfg["output_dir"]).resolve()
        path = folder / "camera_registration" / "registration.npz"
        if path.is_file():
            with np.load(path) as data:
                counts[session] = (counts[session][0], len(data["anchors"]))

    for session in counts:
        if not any(t[1] == "camera_registration" and t[3] == session for t in tasks):
            update_anchors(session)

    for index, task in enumerate(tasks):
        prefix, name, script, session = task
        seconds, profile = plan(task)
        future = sum(plan(t)[0] for t in tasks[index + 1:])
        started = time.perf_counter()
        code = run_stage(script, session=session, prefix=prefix, timing=(seconds, future))
        if code:
            print(f"[실패] {prefix} {name} (종료 코드 {code})", file=sys.stderr, flush=True)
            return code
        record_timing(profile, time.perf_counter() - started)
        if name == "camera_registration":
            update_anchors(session)
        elapsed = time.perf_counter() - run_start
        if index + 1 < len(tasks):
            eta = sum(plan(t)[0] for t in tasks[index + 1:])
            pct = 100 * elapsed / (elapsed + eta)
            print(f"=== 전체 진행 {pct:.1f}% | 총 경과 {fmt_time(elapsed)} | 전체 예상 남음 ~{fmt_time(eta)} ===",
                  flush=True)
        else:
            print(f"=== 전체 완료 100.0% | 총 소요 {fmt_time(elapsed)} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
