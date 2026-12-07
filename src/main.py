import subprocess
import sys

from common.data_io import ROOT, settings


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

    for name, script in stages:
        if not enabled[name]:
            print(f"[건너뜀] {name}", flush=True)
            continue
        print(f"[시작] {name}", flush=True)
        result = subprocess.run([sys.executable, str(ROOT / script)])
        if result.returncode:
            print(f"[실패] {name} (종료 코드 {result.returncode})", file=sys.stderr, flush=True)
            return result.returncode
        print(f"[완료] {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
