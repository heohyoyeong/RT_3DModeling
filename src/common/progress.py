"""Unified stage progress, elapsed time, and ETA reporter."""
import os
import time

PREFIX_ENV = "RT3D_STAGE_PREFIX"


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


class StageProgress:
    """Rate-limited single-line stage progress and ETA printer."""

    def __init__(self, stage_name, min_interval_s=5.0):
        self.stage_name = stage_name
        self.min_interval_s = float(min_interval_s)
        prefix = os.environ.get(PREFIX_ENV, "").strip()
        self.prefix = f"{prefix} " if prefix else ""
        self.start = time.perf_counter()
        self.last_print = 0.0
        self.last_pct = -1

    def update(self, pct, detail="", force=False):
        pct = float(min(100.0, max(0.0, pct)))
        now = time.perf_counter()
        pct_int = int(pct)
        if not force and pct < 100.0:
            if now - self.last_print < self.min_interval_s or pct_int == self.last_pct:
                return
        self.last_print = now
        self.last_pct = pct_int
        elapsed = now - self.start
        eta_str = ""
        if 3.0 <= pct < 100.0:
            eta_str = f" | 예상 남음 ~{fmt_time(elapsed * (100.0 - pct) / pct)}"
        suffix = f" | {detail}" if detail else ""
        print(
            f"{self.prefix}[{self.stage_name}] {pct:5.1f}% | 경과 {fmt_time(elapsed)}{eta_str}{suffix}",
            flush=True,
        )

    def done(self, summary=""):
        elapsed = time.perf_counter() - self.start
        suffix = f" | {summary}" if summary else ""
        print(
            f"{self.prefix}[{self.stage_name}] 완료 (소요 {fmt_time(elapsed)}){suffix}",
            flush=True,
        )
