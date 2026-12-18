"""Workload-based stage and pipeline timing for Android reconstruction."""
import json
import os
import time
from pathlib import Path

PREFIX_ENV = "RT3D_STAGE_PREFIX"
PLAN_ENV = "RT3D_TIMING"
HISTORY = Path(__file__).resolve().parents[2] / "output" / ".timings.json"

# Internal milestones mark changes of algorithm, not equal units of time.
# Cumulative fractions from a high resolution run, refined by measured throughput.
CURVES = {
    "segmentation": [(0, 0), (98, .995), (100, 1)],
    "camera_registration": [(0, 0), (5, .003), (12, .017), (28, .09), (38, .13),
                            (72, .67), (80, .78), (96, .985), (100, 1)],
    "pointcloud": [(0, 0), (10, .012), (20, .11), (65, .75), (85, .86), (98, .996), (100, 1)],
    "cached_depth": [(0, 0), (65, .19), (85, .55), (98, .99), (100, 1)],
    "mesh": [(0, 0), (5, .002), (25, .14), (35, .24), (45, .38), (68, .5),
             (71, .53), (75, .56), (77, .63), (77.5, .72), (80, .79),
             (93, .89), (95, .92), (97, .95), (99, .98), (100, 1)],
}


def fmt_time(seconds):
    """Format duration cleanly for console progress output."""
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def workload(cfg, names):
    """Estimate decoded frames and anchor count before the first stage starts."""
    from common.data_io import ROOT
    frames = 0
    for name in names or [None]:
        folder = ROOT.parent / "input" / name if name else (ROOT / cfg["input_video"]).parent
        with (folder / "mp4_frame_pts.csv").open("rb") as stream:
            frames += max(1, sum(1 for line in stream if line.strip()) - 1)
    return frames, max(1, round(1.06 * frames / cfg["registration"]["anchor_step"]))


def estimate(stage, cfg, counts, multi=False):
    frames, anchors = counts
    reg, pc = cfg["registration"], cfg["pointcloud"]
    side = min(reg["max_side"], pc["max_image_size"]) / 1280
    # Fixed startup plus seconds per frame or anchor. No session-specific keys.
    startup, work = {
        "segmentation": (1, .015 * frames),
        "camera_registration": (3, .43 * anchors + .007 * frames),
        "pointcloud": (12, anchors * (.11 + .78 * side**2 * (.70 + .30 * pc["source_views"] / 6))),
        "mesh": (5, anchors * (.18 + .28 * side**2 + (.09 if multi else 0))),
    }[stage]
    key = f"{stage}/{reg['max_side']}/{pc['max_image_size']}/{pc['source_views']}/{int(multi)}"
    try:
        factor = float(json.loads(HISTORY.read_text(encoding="utf-8"))[key])
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        factor = 1.
    return startup + work * min(5., max(.2, factor)), (key, startup, work)


def record_timing(profile, elapsed):
    key, startup, work = profile
    if work < 10 or elapsed <= startup + .4 * work:
        return  # Do not train throughput on cache hits or tiny runs.
    try:
        data = json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else {}
        rate = (elapsed - startup) / work
        data[key] = .6 * rate + .4 * float(data.get(key, rate))
        path = HISTORY.with_suffix(f".{os.getpid()}.tmp")
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        path.replace(HISTORY)
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # Timing statistics must never interrupt a reconstruction.


class StageProgress:
    def __init__(self, stage_name, min_interval_s=5.0, *, cached_depth=False):
        self.stage_name = stage_name
        self.curve = CURVES["cached_depth" if cached_depth else stage_name]
        self.min_interval_s = min_interval_s
        self.prefix = os.environ.get(PREFIX_ENV, "").strip()
        self.start = time.perf_counter()
        self.last_print = -float("inf")
        self.phase = None
        self.last_pct = 0.
        self.budget, self.future = json.loads(os.environ.get(PLAN_ENV, "[0,0]"))

        if cached_depth:
            self.budget *= .32

    def update(self, pct, detail="", force=False):
        now = time.perf_counter()
        pct = max(0., min(100., pct))
        for (left, a), (right, b) in zip(self.curve, self.curve[1:]):
            if pct < right or right == 100:
                break
        x = (pct - left) / (right - left)
        if self.phase != left:
            self.phase, self.phase_start, self.initial = left, now, x
        if not force and now - self.last_print < self.min_interval_s:
            return
        self.last_print = now
        elapsed = now - self.start
        fraction = a + (b - a) * x
        eta = ""
        if self.budget:
            duration = self.budget * (b - a)
            sampled = now - self.phase_start
            if sampled >= 5 and x - self.initial > .005:
                observed = sampled / (x - self.initial)
                weight = min(.9, sampled / 25)
                duration = duration * (1 - weight) + observed * weight
            remaining = duration * (1 - x) + self.budget * (1 - b)
            eta = f" | 단계 남음 ~{fmt_time(max(1, remaining))}"
            if self.future:
                eta += f" | 전체 남음 ~{fmt_time(remaining + self.future)}"
        self.last_pct = max(self.last_pct, min(99.9, 100 * fraction))
        print(f"{self.prefix} [{self.stage_name}] {self.last_pct:5.1f}% | 경과 {fmt_time(elapsed)}"
              f"{eta} | {detail}", flush=True)

    def done(self, summary=""):
        elapsed = time.perf_counter() - self.start
        print(f"{self.prefix} [{self.stage_name}] 완료 (소요 {fmt_time(elapsed)}) | {summary}", flush=True)
