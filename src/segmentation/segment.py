# -*- coding: utf-8 -*-
"""Synchronize and extract video frames for Android capture sessions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.progress import StageProgress

SYNC_TOLERANCE_NS = 2_000_000


def log(msg: str) -> None:
    print(msg, flush=True)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def capture_timing(video: Path, *, report: dict | None = None):
    """Match the shorter capture stream to a timestamp-verified subsequence."""
    folder = video.parent
    if video.name != "video.mp4" or not (folder / "session_metadata.json").is_file():
        return None
    with (folder / "video_frames.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with (folder / "mp4_frame_pts.csv").open(encoding="utf-8-sig") as stream:
        pts = list(csv.DictReader(stream))
    if not rows or not pts:
        raise ValueError(f"빈 프레임 기록: 카메라 {len(rows)}, MP4 {len(pts)}")

    def elapsed(records, field, scale):
        start = int(records[0][field])
        times = []
        for i, row in enumerate(records):
            ns = (int(row[field]) - start) * scale
            if int(row["frame_index"]) != i or (times and ns - times[-1] <= 2 * SYNC_TOLERANCE_NS):
                raise ValueError(f"프레임 번호나 시각이 잘못되었거나 모호합니다: {field} [{i}]")
            times.append(ns)
        return times

    camera = elapsed(rows, "sensor_timestamp_ns", 1)
    movie = elapsed(pts, "pts_us", 1000)
    # Both clocks are relative to the start of the recording. Never shift a
    # later exposure into a gap, even if both files have the same row count.
    i = j = max_error = 0
    timing = []
    skipped_camera, skipped_movie = [], []
    while i < len(rows) and j < len(pts):
        delta = camera[i] - movie[j]
        if abs(delta) > SYNC_TOLERANCE_NS:
            if delta < 0 and len(rows) > len(pts):
                skipped_camera.append(i)
                i += 1
                continue
            if delta > 0 and len(pts) > len(rows):
                skipped_movie.append(j)
                j += 1
                continue
            raise ValueError(f"카메라와 MP4 프레임 동기화 오류: 카메라 {i}, MP4 {j}, "
                             f"시각 차이 {delta/1e6:.3f} ms")
        row = rows[i]
        ns = int(row["sensor_timestamp_ns"])
        middle = ns + (int(row["exposure_time_ns"]) + int(row["rolling_shutter_skew_ns"])) // 2
        if timing and middle <= timing[-1]["mid_exposure_ns"]:
            raise ValueError(f"카메라 노출 시각 역전: {i}")
        timing.append(dict(source_frame=j, camera_frame=i, time_sec=camera[i] / 1e9,
                           sensor_timestamp_ns=ns, mid_exposure_ns=middle))
        max_error = max(max_error, abs(delta))
        i += 1
        j += 1
    if len(timing) != min(len(rows), len(pts)):
        raise ValueError(f"카메라와 MP4 프레임 동기화 오류: 카메라 {len(rows)}, "
                         f"MP4 {len(pts)}, 일치 {len(timing)}")
    skipped_camera.extend(range(i, len(rows)))
    skipped_movie.extend(range(j, len(pts)))
    if report is not None:
        report.update(camera_frames=len(rows), mp4_frames=len(pts), matched_frames=len(timing),
                      skipped_camera_frames=skipped_camera, skipped_mp4_frames=skipped_movie,
                      max_error_ns=max_error)
    return timing


def _write_jpeg(path: Path, image) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def prepare_frames(video: Path, output: Path, identity: str, reuse: bool, *, sync: dict | None = None, progress=None):
    if sync is None:
        sync = {}
    timing = capture_timing(video, report=sync)
    if timing is not None and progress is None:
        log(f"[동기화] 카메라 {sync['camera_frames']} / MP4 {sync['mp4_frames']} / "
            f"사용 {len(timing)} / 최대 오차 {sync['max_error_ns']/1000:.3f} 마이크로초")
        for label, skipped in (("카메라", sync["skipped_camera_frames"]), ("MP4", sync["skipped_mp4_frames"])):
            if skipped:
                log(f"[동기화] 대응 기록 없는 {label} {len(skipped)}개 제외 (0부터 시작): {skipped[:10]}")
    manifest = output / "frames.json"
    if reuse and manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("identity") == identity and (timing is None or (
                saved.get("sync") == sync and len(saved["frames"]) == len(timing) and all(
                    row.get("source_frame") == t["source_frame"] and
                    row.get("camera_frame") == t["camera_frame"] and
                    row.get("mid_exposure_ns") == t["mid_exposure_ns"] and
                    row.get("sensor_timestamp_ns") == t["sensor_timestamp_ns"]
                    for row, t in zip(saved["frames"], timing)))):
            paths = [output / "frames" / r["file"] for r in saved["frames"]]
            if paths and all(p.is_file() and p.stat().st_size for p in paths):
                return paths
    (output / "segmentation_result.json").unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)
    folder = output / "frames"
    folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    rotation = 0
    if timing is not None:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    rot_code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotation)
    paths, rows, pending = [], [], []
    decoded = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"영상 디코딩 실패: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_est = len(timing) if timing is not None else max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if progress is not None:
            progress.update(0.0, f"프레임 추출 시작 ({total_est:,}장)", force=True)
        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                source = decoded
                decoded += 1
                i = len(paths)
                if timing is not None:
                    if i >= len(timing) or source != timing[i]["source_frame"]:
                        continue
                    if rot_code is not None:
                        image = cv2.rotate(image, rot_code)
                path = folder / f"frame_{i:06d}.jpg"
                pending.append(pool.submit(_write_jpeg, path, image))
                if len(pending) >= 36:
                    pending.pop(0).result()
                paths.append(path)
                stamp = timing[i] if timing is not None else dict(source_frame=source, time_sec=i / fps if fps else None)
                rows.append(dict(file=path.name, **stamp))
                if progress is not None:
                    progress.update(98.0 * len(paths) / total_est, f"{len(paths):,}/{total_est:,}프레임")
            for fut in pending:
                fut.result()
    finally:
        cap.release()
    if timing is not None and (decoded != sync["mp4_frames"] or len(paths) != len(timing)):
        raise ValueError(f"MP4 디코딩 개수 불일치: 실제 {decoded}, PTS {sync['mp4_frames']}")
    if not paths:
        raise ValueError("영상에서 읽을 수 있는 프레임이 없습니다")
    if not reuse and len(paths) < 4:
        raise ValueError("4개 이상 프레임이 필요합니다")
    write_json(manifest, {"identity": identity, "fps": fps, "frames": rows, **({"sync": sync} if sync else {})})
    return paths


def main():
    from common.data_io import ROOT, settings, video_identity

    cfg, output = settings()
    output = output / "segmentation"
    video = (ROOT / cfg["input_video"]).resolve()
    opts = cfg["segmentation"]
    if opts.get("selection_mode") != "full_scene":
        raise ValueError("segmentation.selection_mode는 'full_scene'만 지원합니다.")
    if not video.is_file():
        raise FileNotFoundError(video)
    output.mkdir(parents=True, exist_ok=True)
    prog = StageProgress("segmentation")
    identity = video_identity(video)
    sync = {}
    paths = prepare_frames(
        video, output, identity, (video.parent / "session_metadata.json").is_file(),
        sync=sync, progress=prog,
    )
    if sync.get("skipped_mp4_frames"):
        # Dense image IDs can now map to different pictures in the same MP4.
        identity = hashlib.sha256(f"{identity}|{sync['skipped_mp4_frames']}".encode()).hexdigest()
    write_json(output / "segmentation_result.json",
               dict(video_key=identity, frame_count=len(paths), method="full_scene"))
    sync_info = f" | 동기화 오차 {sync['max_error_ns']/1000:.1f}µs" if sync else ""
    prog.done(f"{len(paths):,}프레임{sync_info}")


if __name__ == "__main__":
    main()
