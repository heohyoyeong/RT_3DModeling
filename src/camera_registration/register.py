"""Sparse keyframe reconstruction and two-sided video tracking in one coordinate system."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
os.environ.setdefault("GLOG_minloglevel", "2")
import pycolmap as pc

pc.logging.minloglevel = pc.logging.ERROR
pc.logging.stderrthreshold = pc.logging.ERROR
pc.logging.alsologtostderr = False
pc.logging.logtostderr = False

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.progress import StageProgress


def match_pairs_gpu(db_path, capture, anchors, neighbor_anchors, pairs_path, verbose=False, progress=None):
    """Run sequential and GPS-revisit SIFT matching on GPU in one SQLite transaction."""
    import torch

    candidates = []
    seen = set()
    n_anc = len(anchors)
    overlap = int(neighbor_anchors)
    for ai in range(n_anc):
        fa = int(anchors[ai])
        for bi in range(ai + 1, min(n_anc, ai + overlap + 1)):
            fb = int(anchors[bi])
            key = (min(fa, fb), max(fa, fb))
            if key not in seen:
                seen.add(key)
                candidates.append((fa, fb, False))

    loop_cands = 0
    if capture is not None and (capture.folder / "gps.csv").is_file():
        from camera_registration.capture import columns, read_csv
        rows = [r for r in read_csv(capture.folder, "gps")
                if r["provider"] == "gps" and r["accuracy_m"] and 0 < float(r["accuracy_m"]) < 20]
        if len(rows) >= 6:
            ll = columns(rows, "longitude", "latitude")
            acc = np.array([float(r["accuracy_m"]) for r in rows])
            locations = (ll - ll[0]) * [111320 * np.cos(np.deg2rad(ll[0, 1])), 111320]
            t_gps = capture.clock(rows, "elapsed_realtime_ns")
            anchor_t = capture.times[anchors]
            xy = np.column_stack([np.interp(anchor_t, t_gps, locations[:, c]) for c in range(2)])
            radius = float(np.clip(2.0 * np.median(acc) + 3.0, 8.0, 16.0))
            fwd = capture.rot[anchors, :, 2]

            min_gap = max(overlap, 8)
            stride = 2 if n_anc > 250 else 1
            for ai in range(0, n_anc - min_gap, stride):
                bi = np.arange(ai + min_gap, n_anc)
                dists = np.linalg.norm(xy[bi] - xy[ai], axis=1)
                cos_ang = fwd[bi] @ fwd[ai]
                ok = (anchor_t[bi] - anchor_t[ai] >= 15.0) & (dists < radius) & (cos_ang > 0.45)
                if not ok.any():
                    continue
                bi = bi[ok]
                scores = cos_ang[ok] / (1.0 + dists[ok] / 4.0)
                fa = int(anchors[ai])
                for bj in bi[np.argsort(-scores)[:10]]:
                    fb = int(anchors[bj])
                    key = (min(fa, fb), max(fa, fb))
                    if key not in seen:
                        seen.add(key)
                        candidates.append((fa, fb, True))
                        loop_cands += 1

    seq_cands = len(candidates) - loop_cands
    if not candidates:
        return 0, 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    matched_lines = []
    seq_matched = 0
    loop_matched = 0
    db = pc.Database.open(str(db_path))
    try:
        by_frame = {int(Path(im.name).stem): im for im in db.read_all_images()}
        todo = []
        needed_ids = set()
        for fa, fb, is_loop in candidates:
            im_a, im_b = by_frame.get(fa), by_frame.get(fb)
            if im_a is None or im_b is None:
                continue
            if db.exists_matches(im_a.image_id, im_b.image_id):
                continue
            todo.append((im_a, im_b, is_loop))
            needed_ids.add(im_a.image_id)
            needed_ids.add(im_b.image_id)
        if not todo:
            return 0, 0

        descs = {}
        with torch.inference_mode():
            for iid in needed_ids:
                raw = db.read_descriptors(iid)
                if len(raw) < 15:
                    continue
                t = torch.as_tensor(raw, device=device, dtype=torch.float32)
                descs[iid] = torch.nn.functional.normalize(t, dim=1)

            to_write = []
            n_todo = len(todo)
            for idx_pair, (im_a, im_b, is_loop) in enumerate(todo, 1):
                if progress is not None and (idx_pair % 200 == 0 or idx_pair == n_todo):
                    progress.update(28.0 + 6.0 * idx_pair / n_todo, f"GPU 매칭 {idx_pair}/{n_todo}")
                u = descs.get(im_a.image_id)
                v = descs.get(im_b.image_id)
                if u is None or v is None:
                    continue
                ratio2 = (0.78 if is_loop else 0.80) ** 2
                min_matches = 20 if is_loop else 15
                sim = u @ v.T
                s_row, cols = sim.topk(2, dim=1, largest=True)
                s_col, rows_idx = sim.topk(2, dim=0, largest=True)
                x = torch.arange(len(u), device=u.device)
                y = cols[:, 0]
                d_r0 = (1.0 - s_row[:, 0]).clamp_min_(0.0)
                d_r1 = (1.0 - s_row[:, 1]).clamp_min_(0.0)
                d_c0 = (1.0 - s_col[0, y]).clamp_min_(0.0)
                d_c1 = (1.0 - s_col[1, y]).clamp_min_(0.0)
                good = (d_r0 < ratio2 * d_r1) & (rows_idx[0, y] == x) & (d_c0 < ratio2 * d_c1)
                if int(good.sum()) < min_matches:
                    continue
                matches = torch.stack([x[good], y[good]], dim=1).cpu().numpy()
                if im_a.image_id > im_b.image_id:
                    id1, id2 = im_b.image_id, im_a.image_id
                    name1, name2 = im_b.name, im_a.name
                    pairs_arr = matches[:, [1, 0]]
                else:
                    id1, id2 = im_a.image_id, im_b.image_id
                    name1, name2 = im_a.name, im_b.name
                    pairs_arr = matches
                to_write.append((id1, id2, pairs_arr.astype(np.uint32)))
                matched_lines.append(f"{name1} {name2}")
                if is_loop:
                    loop_matched += 1
                else:
                    seq_matched += 1
        descs.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        if to_write:
            with pc.DatabaseTransaction(db):
                for id1, id2, pairs_arr in to_write:
                    db.write_matches(id1, id2, pairs_arr)
    finally:
        db.close()

    if matched_lines:
        if progress is not None:
            progress.update(34.0, f"기하 검증 ({len(matched_lines)}쌍)", force=True)
        Path(pairs_path).write_text("\n".join(matched_lines) + "\n", encoding="utf-8")
        verify_opts = pc.TwoViewGeometryOptions()
        verify_opts.min_num_inliers = 15
        pc.verify_matches(str(db_path), str(pairs_path), verify_opts)
    if verbose:
        print(
            f"[SfM GPU Match] seq {seq_matched:,}/{seq_cands:,} | "
            f"loop {loop_matched:,}/{loop_cands:,} -> verified",
            flush=True,
        )
    if capture is not None:
        capture.stats["loop_pairs_matched"] = loop_matched
    return seq_matched, loop_matched


def register(frames, opts, capture=None, cache=None, progress=None):
    side = int(opts["max_side"])

    def read_resized(i):
        bgr = cv2.imread(str(frames[i]))
        if bgr is None:
            raise OSError(frames[i])
        h, w = bgr.shape[:2]
        scale = min(1., side / max(h, w))
        return cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    @lru_cache(maxsize=5)
    def image(i):
        return read_resized(i)

    step = int(opts["anchor_step"])
    anchors = (capture.keyframes(step) if capture else
               sorted(set(range(0, len(frames), step)) | {len(frames) - 1}))
    with (nullcontext(cache) if cache else TemporaryDirectory(prefix="table_sfm_")) as tmp:
        root = Path(tmp)
        images = root / "images"
        images.mkdir(parents=True, exist_ok=True)
        sparse = root / "sparse"
        sparse.mkdir(exist_ok=True)
        db = str(root / "sfm.db")
        if progress is not None:
            progress.update(5.0, f"키프레임 {len(anchors)}장 추출", force=True)
        else:
            print(f"[SfM] {len(anchors)} keyframes / {root}", flush=True)
        missing = [i for i in anchors if not (images / f"{i:06d}.png").is_file()]
        if missing:
            def export_anchor(i):
                if not cv2.imwrite(str(images / f"{i:06d}.png"), read_resized(i)):
                    raise OSError(images)
            with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
                list(pool.map(export_anchor, missing))

        reader = pc.ImageReaderOptions()
        if capture:
            h, w = image(anchors[0]).shape[:2]
            focal = capture.focal_ratio * max(h, w)
            reader.camera_params = f"{focal},{w / 2},{h / 2},0"
            capture.stats["initial_focal_px"] = float(focal)
        if progress is not None:
            progress.update(12.0, "SIFT 특징점 추출", force=True)
        ext_opts = pc.FeatureExtractionOptions()
        ext_opts.num_threads = -1
        ext_opts.sift.max_num_features = 3000
        if side >= 1024:
            ext_opts.sift.first_octave = 0
        pc.extract_features(
            database_path=db,
            image_path=str(images),
            camera_mode=pc.CameraMode.SINGLE,
            camera_model="SIMPLE_RADIAL",
            reader_options=reader,
            extraction_options=ext_opts,
            device=pc.Device.cpu,
        )
        pairs_file = root / "matched_pairs.txt"
        if not pairs_file.is_file():
            if progress is not None:
                progress.update(28.0, "GPU 특징점 매칭 및 기하 검증", force=True)
            match_pairs_gpu(db, capture, anchors, opts["neighbor_anchors"], pairs_file, verbose=progress is None, progress=progress)

        if progress is not None:
            progress.update(38.0, "SfM 증분 매핑 (COLMAP)", force=True)
        options = pc.IncrementalPipelineOptions()
        options.num_threads = -1
        if capture:
            options.ba_global_frames_ratio = 1.22
            options.ba_global_points_ratio = 1.22
            options.ba_global_max_num_iterations = 30
            options.ba_global_max_refinements = 2
            options.mapper.init_min_tri_angle = 8
            options.mapper.abs_pose_min_num_inliers = 20
            options.random_seed = 42
        saved = [d for d in sparse.iterdir() if (d / "points3D.bin").is_file()]
        if capture and saved:
            models = {d.name: pc.Reconstruction(d) for d in saved}
        else:
            mapped = 0

            def on_image():
                nonlocal mapped
                mapped += 1
                if progress is not None:
                    fraction = min(.99, mapped / len(anchors))
                    progress.update(38 + 34 * fraction, f"SfM 등록 {mapped}/{len(anchors)}")

            models = pc.incremental_mapping(db, str(images), str(sparse), options=options,
                                            next_image_callback=on_image)
        if not models:
            raise RuntimeError("키프레임 정합 실패")
        model = max(models.values(), key=lambda m: m.num_reg_images())
        if capture:
            if progress is not None:
                progress.update(72.0, "VIO 센서-영상 번들 최적화", force=True)
            from camera_registration.alignment import align
            from camera_registration.bundle import adjust
            align(model, capture)
            model = adjust(model, capture, db, images)
            align(model, capture)
            if capture.stats["gravity_error_deg_median_p95"][1] > 10:
                raise ValueError("Camera trajectory is inconsistent with measured gravity")

    poses, tracks, ids3, scores, observations = {}, {}, {}, {}, {}
    for im in model.images.values():
        if not im.has_pose:
            continue
        i = int(Path(im.name).stem)
        poses[i] = im.cam_from_world().matrix().copy()
        obs = [p for p in im.points2D if p.has_point3D()]
        # COLMAP pixel centres start at 0.5, OpenCV centres at 0.
        uv = np.asarray([p.xy for p in obs], np.float32).reshape(-1, 2) - .5
        ids3[i] = np.asarray([p.point3D_id for p in obs], np.int64)
        xyz = np.asarray([model.points3D[k].xyz for k in ids3[i]], np.float64).reshape(-1, 3)
        tracks[i] = (uv, xyz)
        observations[i] = (uv, xyz)
    if len(poses) < 3:
        raise RuntimeError("동일 좌표계에 등록된 키프레임 부족")
    cam = next(iter(model.cameras.values()))
    K = cam.calibration_matrix().copy()
    K[:2, 2] -= .5
    dist = np.array([cam.params[3], 0., 0., 0.])
    fixed = sorted(poses)

    # Forward and backward sweeps use the same pixels. Keep at most one
    # normal keyframe interval per worker, even across long tracking gaps.
    def extend_range(anchor, targets, direct=False, gray=None):
        if gray is None:
            gray = {}
        uv, xyz = tracks[anchor]
        def read_gray(i):
            if i in gray:
                return gray[i]
            frame = cv2.cvtColor(read_resized(i), cv2.COLOR_BGR2GRAY)
            if len(gray) < step + 1:
                gray[i] = frame
            return frame

        prev = read_gray(anchor)
        previous = anchor
        out = {}

        def flow(a, b, xy, src, dst):
            if capture is None:
                return cv2.calcOpticalFlowPyrLK(a, b, xy, None)
            guess = capture.predict(xy, src, dst, K)
            return cv2.calcOpticalFlowPyrLK(a, b, xy, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)

        for i in targets:
            curr = read_gray(i)
            if len(uv) < 12:
                break
            nxt, ok, _ = flow(prev, curr, uv, previous, i)
            if nxt is None:
                break
            back, ok2, _ = flow(curr, prev, nxt, i, previous)
            previous = i
            if back is None:
                break
            keep = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(back - uv, axis=1) < 1.2)
            uv, xyz, prev = nxt[keep], xyz[keep], curr
            if len(uv) < 12:
                break
            good, r, t, inliers = cv2.solvePnPRansac(xyz, uv, K, dist, iterationsCount=150, reprojectionError=2.5)
            if not good or inliers is None or len(inliers) < max(12, .45 * len(uv)):
                continue
            ix = inliers.ravel()
            if direct and abs(i - anchor) > step:
                continue
            out[i] = (np.column_stack([cv2.Rodrigues(r)[0], t]), len(ix), (uv, xyz))
        return out

    def extend_anchor(j):
        left = fixed[j]
        right = fixed[j + 1] if j + 1 < len(fixed) else len(frames)
        gray = {}
        fwd = extend_range(left, range(left + 1, right), gray=gray)
        bwd = extend_range(right, range(right - 1, left, -1), gray=gray) if right < len(frames) else {}
        if j == 0 and left:
            bwd.update(extend_range(left, range(left - 1, -1, -1)))
        return fwd, bwd

    if progress is not None:
        progress.update(80.0, f"전 프레임 광류 추적 ({len(fixed)}구간)", force=True)
    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        for j, (fwd, bwd) in enumerate(pool.map(extend_anchor, range(len(fixed)))):
            if progress is not None:
                progress.update(80.0 + 16.0 * (j + 1) / len(fixed), f"광류 추적 {j + 1}/{len(fixed)}")
            elif capture and j % 25 == 0:
                print(f"[Gyro LK] {j}/{len(fixed)}", flush=True)
            for sweep in (fwd, bwd):
                for frame_i, (pose_i, score_i, obs_i) in sweep.items():
                    if score_i > scores.get(frame_i, 0):
                        poses[frame_i] = pose_i
                        scores[frame_i] = score_i
                        observations[frame_i] = obs_i
    # A broken chain still gets a direct attempt from the closest registered anchor.
    for i in sorted(set(range(len(frames))) - poses.keys()):
        res = extend_range(min(fixed, key=lambda k: abs(i - k)), [i], direct=True)
        if i in res:
            pose_i, score_i, obs_i = res[i]
            if score_i > scores.get(i, 0):
                poses[i] = pose_i
                scores[i] = score_i
                observations[i] = obs_i

    objects = {i: dict(zip(map(int, ids3[i]), tracks[i][1])) for i in fixed}
    return poses, K, dist, objects, image, observations, model


def main():
    import time
    from tempfile import NamedTemporaryFile
    from common.data_io import settings, segmented_frames

    cfg, output = settings()
    frames, _, key = segmented_frames(output)
    opts = cfg["registration"]
    if opts["backend"] != "video_sfm" or not 2 <= opts["anchor_step"] <= 30 or not 320 <= opts["max_side"] <= 1920:
        raise ValueError("Invalid registration settings")
    start = time.perf_counter()
    prog = StageProgress("camera_registration")
    capture = cache = None
    if opts.get("use_capture_sensors"):
        from camera_registration.capture import Capture
        video = (Path(__file__).resolve().parents[1] / cfg["input_video"]).resolve()
        if (video.parent / "session_metadata.json").is_file():
            capture = Capture(video, output / "segmentation" / "frames.json")
            cache = capture.cache(output, key, opts, capture.keyframes(opts["anchor_step"]))
            cv2.setNumThreads(4)
    poses, K, dist, objects, image, tracks, model = register(frames, opts, capture, cache, progress=prog)
    prog.update(97.0, "정합 파일 저장", force=True)
    ids = sorted(poses)
    data = dict(ids=ids, w2c=np.stack([poses[i] for i in ids]), K=K, distortion=dist,
                anchors=sorted(objects), image_hw=image(ids[0]).shape[:2], video_key=key,
                seconds=time.perf_counter() - start)
    if cache is not None:
        data["sfm_key"] = cache.name
    for i, points in objects.items():
        data[f"ids_{i}"] = np.asarray(list(points), np.int64)
        data[f"points_{i}"] = np.asarray(list(points.values()), np.float64).reshape(-1, 3)
    for i, (uv, xyz) in tracks.items():
        data[f"uv_{i}"], data[f"xyz_{i}"] = uv, xyz
    folder = output / "camera_registration"
    folder.mkdir(exist_ok=True)
    if capture:
        capture.stats.update(registered_frames=len(ids), refined_focal_px=float(K[0, 0]))
        report = json.dumps(capture.stats, indent=2)
        data["capture_alignment"] = report
        (folder / "sensor_alignment.json").write_text(report, encoding="utf-8")
    sparse = list(model.points3D.values())
    data["scene_xyz"] = np.array([p.xyz for p in sparse])
    data["scene_rgb"] = np.array([p.color for p in sparse], dtype=np.uint8)
    # Keep the native sparse model and the viewer poses in one atomic artifact.
    with TemporaryDirectory(prefix="colmap_export_") as tmp:
        model.write(tmp)
        for path in Path(tmp).glob("*.bin"):
            data["colmap_" + path.stem] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as temp:
        pending = Path(temp.name)
    try:
        np.savez_compressed(pending, **data)
        pending.replace(folder / "registration.npz")
    finally:
        pending.unlink(missing_ok=True)
    if capture:
        reproj = capture.stats.get("mean_reprojection_px", 0.0)
        loops = capture.stats.get("loop_pairs_matched", 0)
        prog.done(f"{len(ids)}/{len(frames)}프레임 | 재투영 {reproj:.2f}px | 루프 {loops}쌍")
    else:
        prog.done(f"{len(ids)}/{len(frames)}프레임")


if __name__ == "__main__":
    main()
