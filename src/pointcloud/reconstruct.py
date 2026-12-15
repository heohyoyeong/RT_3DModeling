"""Generate the object RGB cloud with pretrained GoMVS and saved silhouettes."""
import json
import sys
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data_io import input_signature, load_context, settings, sha256
from gomvs_backend import DEPTH_POLICY, REVISION, fuse_cached, reconstruct
from global_consistency import global_filter
from region_guidance import POLICY


def view_graph(objects, poses, count):
    # COLMAP-style shared-track score, with a broad preference for useful baselines.
    centers = {i: -poses[i][:3, :3].T @ poses[i][:3, 3] for i in objects}
    graph = {}
    for i, points in objects.items():
        scores = []
        for j in objects.keys() - {i}:
            common = points.keys() & objects[j].keys()
            if not common:
                continue
            xyz = np.array([points[k] for k in common])
            a, b = centers[i] - xyz, centers[j] - xyz
            lengths = np.maximum(1e-12, np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
            angles = np.degrees(np.arccos(np.clip(np.sum(a*b, axis=1)/lengths, -1, 1)))
            sigma = np.where(angles < 5, 1, 10)
            scores.append((np.exp(-0.5*((angles-5)/sigma)**2).sum(), j))
        graph[i] = [j for score, j in sorted(scores, reverse=True) if score > 0]
    # Every source must have a depth map of its own for the fusion pass.
    active = set(graph)
    while True:
        valid = {i for i in active if len(active.intersection(graph[i])) >= 3}
        if valid == active:
            break
        active = valid
    return {i: [j for j in graph[i] if j in active][:count] for i in sorted(active)}


def main():
    cfg, output = settings()
    frames, masks, key, reg, poses, K, _, shape, objects, _, load = load_context(output, select_roi=True)
    opts = cfg["pointcloud"]
    if not 3 <= opts["source_views"] <= 31 or opts["validation_stride"] < 1 or opts["max_image_size"] < 16:
        raise ValueError("Invalid GoMVS settings")
    graph = view_graph(objects, poses, opts["source_views"])
    if not graph:
        raise ValueError("No registered reference group with enough shared object tracks.")
    folder = output / "pointcloud"
    key_run = "gomvs_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cache = folder / "depth_cache" / key_run
    cache.mkdir(parents=True)
    signature = input_signature(frames, masks, key, reg, shape, cfg)
    manifest = cache.parent / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    # Keep the complete signature for downstream mesh validation, but do not
    # invalidate depth inference for fusion-only parameter changes.
    def depth_signature(value):
        value = dict(value or {})
        # Registered video tracks are applied in fusion, after GoMVS inference.
        value.pop("sam2_tracking", None)
        pointcloud = dict(value.get("pointcloud", {}))
        pointcloud.pop("sam2_fusion", None)
        value["pointcloud"] = pointcloud
        return value
    reuse = (previous.get("method") == "GoMVS" and previous.get("revision") == REVISION
             and previous.get("status") == "complete" and depth_signature(previous.get("input_signature")) == depth_signature(signature)
             and previous.get("sources") == {str(i): sources for i, sources in graph.items()})
    depth_workspace = key_run
    # Fusion policy is not a depth-network input; keep it out of the cache signature.
    full_scene = signature.get("selection_mode") == "full_scene"
    metric = signature.get("depth_policy") == "metric_capture_multiview_v1"
    region_policy = POLICY if full_scene and not metric else None
    reuse = reuse and previous.get("region_guidance") == region_policy
    decision_policy = signature["depth_policy"] if metric else (DEPTH_POLICY if full_scene else None)
    reuse = reuse and previous.get("depth_policy") == decision_policy
    opts = dict(opts, verify_fused_rescue=full_scene, regional_depth=full_scene and not metric,
                metric_scene=metric,
                region_model=signature["region_model"])
    from sam2_fusion import options as fusion_options, init_audit
    fusion_cfg = fusion_options(opts.get("sam2_fusion"))
    if metric and fusion_cfg["enabled"]:
        raise ValueError("Disable scene_depth_limit_m for SAM2 tracking fusion")
    audit_dir = init_audit(cache, "pending", fusion_cfg)
    print(f"[SAM2 audit] {audit_dir}", flush=True)
    tracking = None
    if full_scene and cfg["segmentation"].get("auto_tracking"):
        from tracked_regions import completed_run
        try:
            tracking = completed_run(output, key, len(frames), opts["region_model"])
        except Exception as exc:
            init_audit(cache,"missing_tracking",fusion_cfg,reason=str(exc))
            raise
        opts.update(tracking_run=tracking, tracking_registration=reg)
        print(f"[SAM2 추적 마스크] {tracking.name} / 등록된 깊이 시점에 적용", flush=True)
    if fusion_cfg["target_track_ids"] and (tracking is None or not fusion_cfg["enabled"]):
        raise ValueError("target_track_ids requires full_scene, auto_tracking and enabled sam2_fusion")
    if fusion_cfg["remove_ground"] and (tracking is None or not fusion_cfg["enabled"]):
        raise ValueError("remove_ground requires full_scene, auto_tracking and enabled sam2_fusion")
    if not fusion_cfg["enabled"]:
        init_audit(cache, "disabled", fusion_cfg)
    elif not full_scene:
        init_audit(cache, "not_applicable", fusion_cfg, reason="SAM2 tracking fusion requires full_scene")
    elif tracking is None:
        init_audit(cache, "missing_tracking", fusion_cfg, reason="Enable segmentation.auto_tracking and generate tracking masks")
        raise ValueError(f"SAM2 fusion requires auto_tracking in full_scene: {audit_dir}")
    try:
        if reuse:
            depth_workspace = previous.get("depth_workspace", previous["workspace"])
            if Path(depth_workspace).name != depth_workspace:
                raise ValueError("잘못된 깊이 캐시 경로")
            cloud = fuse_cached(graph, poses, K, shape, load, opts, cache.parent / depth_workspace, cache, objects)
        else:
            cloud = reconstruct(graph, objects, poses, K, shape, load, opts, cache)
    except Exception as exc:
        path = audit_dir/"summary.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "aborted":
            report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            path.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(f"[SAM2 실패 기록] {path}",flush=True)
        raise
    audit_summary = json.loads((audit_dir/"summary.json").read_text(encoding="utf-8"))
    if fusion_cfg["enabled"] and full_scene and audit_summary["status"] not in ("applied", "no_candidates"):
        raise RuntimeError(f"SAM2 filter did not complete: {audit_dir}")
    held = sorted(poses.keys()-graph.keys())[::opts["validation_stride"]]
    if masks:
        keep, stats, _, _ = global_filter(np.asarray(cloud.points), poses, K, load, sorted(poses.keys()-set(held)), {
            "direction_deg": 15, "views_per_direction": 5, "direction_consensus": 0.6,
            "mask_margin_px": 2, "min_negative_directions": 2, "min_negative_fraction": 0.25,
        })
        cloud = cloud.select_by_index(np.flatnonzero(keep))
        filtering = {"silhouette_check": stats}
    elif cfg["segmentation"].get("selection_mode") == "scene_roi":
        from common.scene_roi import load_region
        with np.load(reg) as registration:
            region = load_region(reg, registration)
        cloud, stats = region.crop_cloud(cloud)
        filtering = {"scene_crop": stats}
        print(f"[3D 범위] 외부 {stats['outside_box']:,}점 / 바닥 {stats['floor_points']:,}점 제외", flush=True)
    elif metric:
        filtering = {"selection_mode": "full_scene", "verified_depths": "verified",
                     "scene_depth_limit_m": opts["scene_depth_limit_m"]}
    else:
        filtering = {"selection_mode": "full_scene",
                     "region_boundaries": f"depth_cache/{key_run}/region_boundaries",
                     "free_space_audit": f"depth_cache/{key_run}/free_space_deletions/summary.json"}
        if tracking is not None:
            filtering["sam2_tracking_run"] = tracking.name
            filtering["sam2_fusion"] = opts.get("sam2_fusion", {})
            audit = cache / "sam2_fusion" / "summary.json"
            if audit.is_file():
                filtering["sam2_fusion_audit"] = f"depth_cache/{key_run}/sam2_fusion/summary.json"
    if not cloud.has_points():
        raise ValueError(f"No points remain after filtering: {cache}")
    cloud.normalize_normals()
    with TemporaryDirectory(dir=folder) as tmp:
        ply = Path(tmp) / "object_points.ply"
        if not o3d.io.write_point_cloud(str(ply), cloud):
            raise OSError(ply)
        record = dict(status="complete", method="GoMVS", revision=REVISION,
                      input_signature=signature, workspace=key_run, depth_workspace=depth_workspace,
                      pointcloud_sha256=sha256(ply), region_guidance=region_policy, depth_policy=decision_policy,
                      anchors=list(graph), sources=graph, skipped_anchors=sorted(objects.keys()-graph.keys()),
                      held_out=held, points=len(cloud.points), **filtering)
        record.update(sam2_fusion_audit=f"depth_cache/{key_run}/sam2_fusion/summary.json",
                      rejected_candidates="rejected_candidates.ply",
                      sam2_filter_status=audit_summary["status"],
                      sam2_proposed_removed=audit_summary["proposed_removed"],
                      sam2_removed=audit_summary["removed"])
        artifacts = [("rejected_candidates.ply",audit_dir/"rejected_candidates.ply"),
                     ("sam2_fusion_summary.json",audit_dir/"summary.json")]
        region_files = ("region_points.ply","unknown_region_points.ply","point_regions.npz",
                        "region_counts.json","region_gate_rejected.ply")
        if full_scene and fusion_cfg['enabled']:
            if audit_summary.get('ground_plane'):
                record['ground_plane'] = audit_summary['ground_plane']
            for name in region_files:
                if not (audit_dir/name).is_file():
                    raise RuntimeError(f'Missing SAM2 region output: {name}')
                artifacts.append((name,audit_dir/name))
            record['sam2_region_outputs'] = list(region_files)
            record['sam2_region_mask_workspace'] = f'depth_cache/{key_run}/tracked_regions'
            with np.load(audit_dir/'point_regions.npz') as data:
                if len(data['track_id']) != len(cloud.points):
                    raise ValueError('SAM2 provenance / PLY point count mismatch')
            record['sam2_region_gate_rejected'] = sum(f.get('region_gate_rejected',0) for f in audit_summary['fusion_votes'].values())
        else:
            for name in region_files:
                (folder/name).unlink(missing_ok=True)
        for name,source in artifacts:
            pending = Path(tmp)/name
            shutil.copyfile(source,pending)
            pending.replace(folder/name)
        payload = json.dumps(record, indent=2)
        ply.replace(folder / ply.name)
        for target in (cache.parent / "manifest.json", folder / "result.json"):
            pending = Path(tmp) / target.name
            pending.write_text(payload, encoding="utf-8")
            pending.replace(target)
    print(f"[SAM2 결과] {folder / 'rejected_candidates.ply'} / {folder / 'sam2_fusion_summary.json'}", flush=True)
    print(f"[GoMVS] RGB 점군 {len(cloud.points):,} / {folder / 'object_points.ply'}", flush=True)


if __name__ == "__main__":
    main()
