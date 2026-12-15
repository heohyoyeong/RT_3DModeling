# -*- coding: utf-8 -*-
"""Prepare video frames and run the SAM2 segmentation mode selected in config.json."""
from __future__ import annotations

import gc
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


PROMPT_VERSION = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def resized(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return image, scale
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


def prompt_indices(n: int, ratios: list[float]) -> list[int]:
    if n < 4:
        raise ValueError("최소 4프레임 이상 필요합니다")
    if not isinstance(ratios, list) or len(ratios) < 4:
        raise ValueError("segmentation.prompt_frame_ratios에는 4개 이상의 위치가 필요합니다")
    if any(not isinstance(r, (float, int)) or not 0 <= r < 1 for r in ratios):
        raise ValueError("prompt_frame_ratios는 0 이상 1 미만 숫자로 지정하세요")
    ids = [round((n - 1) * r) for r in ratios]
    if len(set(ids)) != len(ids):
        raise ValueError("선택한 시점이 중복됩니다. 비율을 조정하세요")
    return sorted(ids)


def read_saved_prompts(path: Path, video_key: str, indices: list[int], wh: list[int],
                       reset: bool, regions: bool = False) -> dict | None:
    if reset or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if regions:
            if (data.get("version") == 4 and data.get("video_key") == video_key
                    and data.get("image_size") == wh and data.get("prompts")
                    and data.get("prompt_indices") == indices):
                return data
            return None
        if (data.get("version") == PROMPT_VERSION and data.get("video_key") == video_key
            and data.get("prompt_indices") == indices and data.get("image_size") == wh
            and len(data.get("prompts", [])) == len(indices)
            and [p["frame_idx"] for p in data["prompts"]] == indices):
            for p in data["prompts"]:
                box = p["box_xyxy"]
                if (len(box) != 4 or box[2] - box[0] < 4 or box[3] - box[1] < 4):
                    return None
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def prompt_to_sam(model, state, prompt: dict, object_id: int, original_wh: list[int],
                  reset_existing: bool = False):
    """SAM2 expects pixel coordinates in the resized video that init_state loaded."""
    ow, oh = original_wh
    vw = int(state["video_width"])
    vh = int(state["video_height"])
    xy_scale = np.array([vw / ow, vh / oh], dtype=np.float32)
    box = np.asarray(prompt["box_xyxy"], dtype=np.float32) * np.tile(xy_scale, 2)
    pos = prompt.get("positive_points", [])
    neg = prompt.get("negative_points", [])
    pts = np.asarray(pos + neg, dtype=np.float32).reshape(-1, 2) * xy_scale
    labels = np.asarray([1] * len(pos) + [0] * len(neg), dtype=np.int32)
    if reset_existing:
        # Completely clear the previous prompt and its cached logits when undoing
        # a click or redrawing a box. Otherwise an undone click could still bias
        # the new mask through SAM2's previous-mask feedback.
        model.clear_all_prompts_in_frame(
            state, frame_idx=int(prompt["frame_idx"]), obj_id=object_id,
            need_output=False)
    _, ids, logits = model.add_new_points_or_box(
        state, frame_idx=int(prompt["frame_idx"]), obj_id=object_id,
        box=box, points=pts, labels=labels, clear_old_points=True)
    return logits[list(ids).index(object_id), 0].detach().float().cpu().numpy() > 0


def interactive_prompt(frame_path: Path, frame_idx: int, step: int, count: int,
                       model, state, object_id: int, original_wh: list[int], ui_side: int):
    """For each view, draw box, then inspect SAM2 mask with +/- correction clicks."""
    source = cv2.imread(str(frame_path))
    if source is None:
        raise FileNotFoundError(frame_path)
    preview, scale = resized(source, ui_side)
    roi_win = f"[{step}/{count}] VIEW frame={frame_idx} - drag box; ENTER confirms"
    review_win = f"[{step}/{count}] VERIFY mask - LEFT:+ RIGHT:- U:undo R:rebox ENTER:next Q:quit"
    has_prompt_on_frame = False
    while True:
        log(f"[선택 {step}/{count}] 프레임 {frame_idx} / 물체 전체를 드래그하고 Enter")
        try:
            box_xywh = cv2.selectROI(roi_win, preview, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(roi_win)
        except cv2.error as e:
            raise RuntimeError("OpenCV GUI가 열리지 않습니다. PyCharm에서 로컬 GUI 실행을 확인하세요") from e
        x, y, w, h = [int(v) for v in box_xywh]
        if w < 5 or h < 5:
            raise RuntimeError("객체 선택 취소됨. 반드시 네 방향 모두 객체를 지정해야 합니다")
        ow, oh = original_wh
        box = [max(0, round(x / scale)), max(0, round(y / scale)),
               min(ow, round((x + w) / scale)), min(oh, round((y + h) / scale))]
        prompt = {"frame_idx": frame_idx, "box_xyxy": box,
                  "positive_points": [], "negative_points": []}
        try:
            mask = prompt_to_sam(model, state, prompt, object_id, original_wh,
                                 reset_existing=has_prompt_on_frame)
            has_prompt_on_frame = True
        except Exception as exc:
            raise RuntimeError(f"프레임 {frame_idx}의 SAM2 마스크 초기 생성 실패: {exc}") from exc
        events: list[tuple[int, list[int]]] = []
        pending: list[tuple[int, list[int]]] = []

        def mouse(event: int, px: int, py: int, flags: int, userdata) -> None:
            if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                label = 1 if event == cv2.EVENT_LBUTTONDOWN else 0
                pending.append((label, [int(round(px / scale)), int(round(py / scale))]))

        try:
            cv2.namedWindow(review_win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(review_win, preview.shape[1], preview.shape[0])
            cv2.setMouseCallback(review_win, mouse)
            while True:
                if pending:
                    events.extend(pending)
                    pending.clear()
                    prompt["positive_points"] = [v for k, v in events if k == 1]
                    prompt["negative_points"] = [v for k, v in events if k == 0]
                    mask = prompt_to_sam(model, state, prompt, object_id, original_wh,
                                         reset_existing=True)
                show = preview.copy()
                pm = cv2.resize(mask.astype(np.uint8), (show.shape[1], show.shape[0]),
                                interpolation=cv2.INTER_NEAREST) > 0
                show[pm] = (0.55 * show[pm] + 0.45 * np.array([60, 220, 60])).astype(np.uint8)
                cv2.rectangle(show, (round(box[0]*scale), round(box[1]*scale)),
                              (round(box[2]*scale), round(box[3]*scale)), (0, 200, 255), 2)
                for label, xy in events:
                    color = (0, 255, 0) if label == 1 else (0, 0, 255)
                    cv2.circle(show, (round(xy[0]*scale), round(xy[1]*scale)), 5, color, -1)
                cv2.putText(show, f"{step}/{count} frame {frame_idx}: GREEN=object  ENTER=confirm",
                            (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.imshow(review_win, show)
                key = cv2.waitKey(30) & 0xFF
                if key in (13, 10, 32):
                    if np.count_nonzero(mask) < 20:
                        raise RuntimeError(f"프레임 {frame_idx}: 선택된 객체 마스크가 비었습니다")
                    log(f"[선택 {step}/{count}] 확정 (양성 {len(prompt['positive_points'])}, 음성 {len(prompt['negative_points'])})")
                    return prompt, show
                if key in (ord("q"), 27):
                    raise RuntimeError("사용자가 객체 선택을 취소했습니다")
                if key == ord("r"):
                    break
                if key == ord("u") and events:
                    events.pop()
                    pending.clear()
                    prompt["positive_points"] = [v for k, v in events if k == 1]
                    prompt["negative_points"] = [v for k, v in events if k == 0]
                    mask = prompt_to_sam(model, state, prompt, object_id, original_wh,
                                         reset_existing=True)
        finally:
            try:
                cv2.destroyWindow(review_win)
            except cv2.error:
                pass


def clean_mask(mask: np.ndarray, seg: dict) -> np.ndarray:
    clean = (mask > 0).astype(np.uint8)
    width = int(seg.get("morph_close", 0))
    if width >= 3:
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    return clean * 255


def save_montage(tiles: list[np.ndarray], destination: Path, columns: int = 2) -> None:
    if not tiles:
        return
    out = []
    for im in tiles:
        tile, _ = resized(im, 520)
        tile = cv2.resize(tile, (292, 520), interpolation=cv2.INTER_AREA)
        out.append(tile)
    while len(out) % columns:
        out.append(np.zeros_like(out[0]))
    rows = [np.concatenate(out[i:i+columns], axis=1) for i in range(0, len(out), columns)]
    cv2.imwrite(str(destination), np.concatenate(rows, axis=0))


def segment_full_video(frames: list[Path], mask_paths: list[Path], seg: dict,
                       cached_prompts: dict | None, key: str, outdir: Path,
                       indices: list[int], original_wh: list[int]) -> dict:
    try:
        import torch
        from sam2.build_sam import build_sam2_video_predictor_hf
    except ImportError as exc:
        raise RuntimeError("SAM2가 설치되지 않았습니다") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("SAM2는 CUDA GPU가 필요합니다")
    obj_id = int(seg.get("object_id", 1))
    temp_dir = outdir / "sam2_frames"
    temp_dir.mkdir(parents=True, exist_ok=True)
    side = int(seg.get("max_side", 960))
    log(f"[SAM2] 입력 프레임 {len(frames)}장 전처리 (max_side={side})")
    for i, srcpath in enumerate(frames):
        dest = temp_dir / f"{i:06d}.jpg"
        if not dest.is_file():
            original = cv2.imread(str(srcpath))
            if original is None:
                raise FileNotFoundError(srcpath)
            sample, _ = resized(original, side)
            if not cv2.imwrite(str(dest), sample, [cv2.IMWRITE_JPEG_QUALITY, 91]):
                raise OSError(dest)
        if (i + 1) % 100 == 0:
            log(f"      준비 {i+1}/{len(frames)}")
    # Strictly reject stale frames of another video/old run.
    for f in temp_dir.glob("*.jpg"):
        if f.stem.isdigit() and int(f.stem) >= len(frames):
            f.unlink()
    log(f"[SAM2] 모델={seg['model_id']} / GPU={torch.cuda.get_device_name(0)} / CPU offload")
    model = build_sam2_video_predictor_hf(seg["model_id"], device="cuda", apply_postprocessing=False)
    model.eval()
    state = None
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # One shared state is essential: ALL prompts are conditioning frames.
            state = model.init_state(video_path=str(temp_dir),
                                     offload_video_to_cpu=True,
                                     offload_state_to_cpu=True,
                                     async_loading_frames=True)
            if seg.get("selection_mode") == "regions":
                from regions import collect, track
                saved = cached_prompts
                if saved is None:
                    prompts = collect(model, state, frames, indices, obj_id, int(seg.get("ui_max_side", 1100)))
                    saved = dict(version=4, video_key=key, image_size=original_wh,
                                 prompt_indices=indices, prompts=prompts)
                    write_json(outdir / "object_selection.json", saved)
                track(model, state, saved["prompts"], mask_paths, lambda mask: clean_mask(mask, seg))
                return saved
            if cached_prompts is None:
                prompts = []
                tiles = []
                log("[객체] 4개 이상의 시점에서 같은 물체를 각각 선택·검증합니다")
                for i, idx in enumerate(indices):
                    prompt, overlay = interactive_prompt(
                        frames[idx], idx, i + 1, len(indices),
                        model, state, obj_id, original_wh, int(seg.get("ui_max_side", 1100)))
                    prompts.append(prompt)
                    tiles.append(overlay)
                saved = {"version": PROMPT_VERSION, "video_key": key,
                         "image_size": original_wh, "prompt_indices": indices,
                         "object_id": obj_id, "prompts": prompts}
                write_json(outdir / "object_selection.json", saved)
                save_montage(tiles, outdir / "object_prompts_preview.jpg", 2)
            else:
                saved = cached_prompts
                log(f"[객체] 저장된 {len(saved['prompts'])}개 시점의 프롬프트 재사용")
                for p in saved["prompts"]:
                    prompt_to_sam(model, state, p, obj_id, original_wh)
            log(f"[SAM2] {len(indices)}개 기준 시점 등록 완료. 전체 {len(frames)}장 마스크 추적 시작")
            written: set[int] = set()
            for fid, object_ids, mask_logits in model.propagate_in_video(state, start_frame_idx=0):
                fid = int(fid)
                if obj_id not in object_ids:
                    continue
                j = list(object_ids).index(obj_id)
                binary = mask_logits[j, 0].detach().float().cpu().numpy() > 0
                mask = clean_mask(binary, seg)
                if not cv2.imwrite(str(mask_paths[fid]), mask):
                    raise OSError(mask_paths[fid])
                written.add(fid)
                if (fid + 1) % 50 == 0 or fid + 1 == len(frames):
                    log(f"[SAM2] {fid+1}/{len(frames)} ({(fid+1)*100/len(frames):.1f}%)")
            for fid in sorted(set(range(len(frames)))-written):
                ref=cv2.imread(str(temp_dir/f'{fid:06d}.jpg'),cv2.IMREAD_GRAYSCALE)
                if ref is None or not cv2.imwrite(str(mask_paths[fid]),np.zeros_like(ref)):
                    raise OSError(mask_paths[fid])
        return saved
    finally:
        if state is not None:
            try:
                model.reset_state(state)
            except Exception:
                pass
        del model, state
        gc.collect()
        torch.cuda.empty_cache()


def create_preview(frames: list[Path], mask_paths: list[Path], dst: Path,
                   prompt_ids: list[int]) -> dict:
    ids = sorted(set(np.linspace(0, len(frames)-1, min(12, len(frames)), dtype=int)) | set(prompt_ids))
    tiles = []
    ratios = []
    for mpath in mask_paths:
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mpath)
        ratios.append(float(np.count_nonzero(mask)) / mask.size)
    for i in ids:
        original = cv2.imread(str(frames[i]))
        mask = cv2.imread(str(mask_paths[i]), cv2.IMREAD_GRAYSCALE)
        if original is None or mask is None:
            raise FileNotFoundError(frames[i])
        small, _ = resized(original, 560)
        is_object = cv2.resize(mask, (small.shape[1], small.shape[0]),
                               interpolation=cv2.INTER_NEAREST) > 0
        small[is_object] = (0.45 * small[is_object] + 0.55*np.array([50, 210, 50])).astype(np.uint8)
        cv2.putText(small, f"frame {i} / {100*ratios[i]:.1f}% mask",
                    (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)
        tiles.append(small)
    save_montage(tiles, dst, columns=4)
    ratios = np.asarray(ratios)
    return {"mask_ratio_min": float(ratios.min()),
            "mask_ratio_median": float(np.median(ratios)),
            "mask_ratio_max": float(ratios.max()),
            "zero_masks": int(np.sum(ratios < 0.001)),
            "suspect_small_masks": int(np.sum(ratios < 0.005))}


def ensure_masks(frames: list[Path], video_key: str, outdir: Path, seg: dict) -> list[Path]:
    """Generate masks for every frame; cache keyed by source, prompts and settings."""
    mask_dir = outdir / "object_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    indices = prompt_indices(len(frames), seg["prompt_frame_ratios"])
    original = cv2.imread(str(frames[0]))
    if original is None:
        raise FileNotFoundError(frames[0])
    oh, ow = original.shape[:2]
    wh = [ow, oh]
    selection_file = outdir / "object_selection.json"
    regions = seg.get("selection_mode") == "regions"
    cached = read_saved_prompts(selection_file, video_key, indices, wh,
                                bool(seg.get("force_reselect", False)), regions)
    if cached:
        log(f"[객체] 기존 선택 재사용: {indices} (새로 선택하려면 force_reselect=true)")
    elif regions:
        log(f"[객체] 구성요소 선택 / 기준 시점 {indices} (필요한 시점만 지정)")
    else:
        log(f"[객체] 4개 이상 시점 선택 필요: {indices}")
    relevant = {k:v for k,v in seg.items()
                if k not in ("stop_after_masks", "reuse_masks", "force_reselect", "ui_max_side")}
    identity = None
    if cached is not None:
        identity = hashlib.sha256(json.dumps({"video_key":video_key, "selection":cached,
                                              "settings":relevant, "count":len(frames)},
                                             sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    marker = mask_dir / "mask_cache.json"
    paths = [mask_dir / f"mask_{i:06d}.png" for i in range(len(frames))]
    reuse = False
    if bool(seg.get("reuse_masks", True)) and identity and marker.exists():
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            reuse = info.get("identity") == identity and all(p.is_file() for p in paths)
        except (OSError, ValueError):
            pass
    if reuse:
        log(f"[객체] 기존 마스크 {len(paths)}장 재사용")
        saved = cached
    else:
        marker.unlink(missing_ok=True)
        # A new source video must invalidate intermediate resized SAM2 JPEG frames.
        sam_folder = outdir / "sam2_frames"
        prep_key_file = sam_folder / "source_key.txt"
        prep_key = f"{video_key}|{seg['max_side']}|{len(frames)}"
        if not prep_key_file.exists() or prep_key_file.read_text(encoding="utf-8") != prep_key:
            if sam_folder.exists():
                for p in sam_folder.glob("*.jpg"):
                    p.unlink()
            sam_folder.mkdir(parents=True, exist_ok=True)
            prep_key_file.write_text(prep_key, encoding="utf-8")
        saved = segment_full_video(frames, paths, seg, cached, video_key, outdir, indices, wh)
        identity = hashlib.sha256(json.dumps({"video_key":video_key, "selection":saved,
                                             "settings":relevant, "count":len(frames)},
                                            sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        write_json(marker, {"identity":identity, "frames":len(frames),
                            "prompt_indices":indices, "object_id":seg.get("object_id",1)})
    selected_frames = sorted({p["frame_idx"] for p in saved["prompts"]})
    component_ids = sorted({p.get("object_id", seg.get("object_id", 1)) for p in saved["prompts"]})
    stats = create_preview(frames, paths, outdir / "object_masks_preview.jpg", selected_frames)
    write_json(outdir / "segmentation_result.json", {"video_key":video_key,
               "method":"sam2_regions" if regions else "sam2_multiframe", "frame_count":len(frames),
               "prompt_indices":selected_frames, "object_id":seg.get("object_id",1),
               "object_ids":component_ids, **stats})
    log(f"[객체] 마스크 min/중앙/max: {100*stats['mask_ratio_min']:.2f}% / "
        f"{100*stats['mask_ratio_median']:.2f}% / {100*stats['mask_ratio_max']:.2f}%")
    log(f"[객체] 미리보기: {outdir/'object_masks_preview.jpg'}")
    # Individual invalid silhouettes are excluded by the geometry stage.
    return paths





SYNC_TOLERANCE_NS = 2_000_000


def capture_timing(video, *, report=None):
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
            if int(row["frame_index"]) != i or (times and ns-times[-1] <= 2*SYNC_TOLERANCE_NS):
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
        timing.append(dict(source_frame=j, camera_frame=i, time_sec=camera[i]/1e9,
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


def prepare_frames(video, output, identity, reuse, *, sync=None):
    if sync is None:
        sync = {}
    timing = capture_timing(video, report=sync)
    if timing is not None:
        log(f"[동기화] 카메라 {sync['camera_frames']} / MP4 {sync['mp4_frames']} / "
            f"사용 {len(timing)} / 최대 오차 {sync['max_error_ns']/1000:.3f} 마이크로초")
        for label, skipped in (("카메라", sync["skipped_camera_frames"]), ("MP4", sync["skipped_mp4_frames"])):
            if skipped:
                log(f"[동기화] 대응 기록 없는 {label} {len(skipped)}개 제외 (0부터 시작): {skipped[:10]}")
    manifest = output / "frames.json"
    if reuse and manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("identity") == identity and (timing is None or
                (saved.get("sync") == sync and len(saved["frames"]) == len(timing) and all(
                    row.get("source_frame") == t["source_frame"] and
                    row.get("camera_frame") == t["camera_frame"] and
                    row.get("mid_exposure_ns") == t["mid_exposure_ns"] and
                    row.get("sensor_timestamp_ns") == t["sensor_timestamp_ns"]
                    for row, t in zip(saved["frames"], timing)))):
            paths = [output/"frames"/r["file"] for r in saved["frames"]]
            if paths and all(p.is_file() and p.stat().st_size for p in paths):
                return paths
    (output/"segmentation_result.json").unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)
    folder = output / "frames"
    folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if timing is not None:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    paths, rows = [], []
    decoded = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"영상 디코딩 실패: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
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
                if rotation:
                    image = cv2.rotate(image, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotation])
            path = folder / f"frame_{i:06d}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise OSError(path)
            paths.append(path)
            stamp = timing[i] if timing is not None else dict(source_frame=source, time_sec=i/fps if fps else None)
            rows.append(dict(file=path.name, **stamp))
    finally:
        cap.release()
    if timing is not None and (decoded != sync["mp4_frames"] or len(paths) != len(timing)):
        raise ValueError(f"MP4 디코딩 개수 불일치: 실제 {decoded}, PTS {sync['mp4_frames']}")
    if not paths:
        raise ValueError("영상에서 읽을 수 있는 프레임이 없습니다")
    if not reuse and len(paths)<4:
        raise ValueError("4개 이상 프레임이 필요합니다")
    write_json(manifest, {"identity":identity,"fps":fps,"frames":rows, **({"sync":sync} if sync else {})})
    return paths


def main():
    import uuid
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.data_io import ROOT, settings, video_identity

    cfg, output = settings()
    output = output / "segmentation"
    video = (ROOT / cfg["input_video"]).resolve()
    opts = {"object_id": 1, "ui_max_side": 1100, "mask_erosion": 0, "morph_close": 0,
            "min_area_ratio": .001, "max_area_ratio": .85, **cfg["segmentation"]}
    if opts["model_id"] not in {f"facebook/sam2.1-hiera-{s}" for s in ("tiny","small","base-plus","large")}:
        raise ValueError("Only official SAM2.1 checkpoints are supported")
    if not video.is_file():
        raise FileNotFoundError(video)
    output.mkdir(parents=True, exist_ok=True)
    identity = video_identity(video)
    auto = opts.get("selection_mode") == "full_scene" and opts.get("auto_tracking", False)
    sync = {}
    paths = prepare_frames(video, output, identity, auto or (video.parent/"session_metadata.json").is_file(), sync=sync)
    if sync.get("skipped_mp4_frames"):
        # Dense image IDs can now map to different pictures in the same MP4.
        identity = hashlib.sha256(f"{identity}|{sync['skipped_mp4_frames']}".encode()).hexdigest()
    if opts.get("selection_mode") in ("scene_roi", "full_scene"):
        if auto:
            from auto_tracking import track_regions
            track_regions(paths, output/"auto_tracking", opts, identity)
        write_json(output / "segmentation_result.json", dict(video_key=identity, frame_count=len(paths),
                                                              method=opts["selection_mode"]))
        log(f"[장면] {len(paths)}프레임 준비 완료")
        return
    video_key = identity + "_" + uuid.uuid4().hex
    if not opts.get("force_reselect", False):
        selection = output / "object_selection.json"
        if selection.is_file():
            try:
                old_key = json.loads(selection.read_text(encoding="utf-8")).get("video_key", "")
                if isinstance(old_key, str) and old_key.startswith(identity + "_"):
                    video_key = old_key
            except (OSError, ValueError):
                pass
    ensure_masks(paths, video_key, output, opts)


if __name__ == "__main__":
    main()
