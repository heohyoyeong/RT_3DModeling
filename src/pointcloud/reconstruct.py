"""Generate the metric scene RGB point cloud and verified depth maps with GoMVS."""
import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data_io import input_signature, load_context, settings, sha256
from pointcloud.gomvs_backend import REVISION, fuse_cached, reconstruct


def view_graph(objects, poses, count):
    """Select comparison source views per anchor using shared SfM track parallax."""
    centers = {i: -poses[i][:3, :3].T @ poses[i][:3, 3] for i in objects}
    # Index real observations, so long routes never compare unrelated frame pairs.
    observers = {}
    for i, points in objects.items():
        for track in points:
            observers.setdefault(track, []).append(i)
    graph = {}
    for i, points in objects.items():
        scores = []
        candidates = {j for track in points for j in observers[track]}
        candidates.discard(i)
        for j in candidates:
            common = points.keys() & objects[j].keys()
            if not common:
                continue
            xyz = np.array([points[k] for k in common])
            a, b = centers[i] - xyz, centers[j] - xyz
            lengths = np.maximum(1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            angles = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1) / lengths, -1, 1)))
            sigma = np.where(angles < 5, 1, 10)
            scores.append((np.exp(-0.5 * ((angles - 5) / sigma) ** 2).sum(), j))
        graph[i] = [j for score, j in sorted(scores, reverse=True) if score > 0]
    active = set(graph)
    while True:
        valid = {i for i in active if len(active.intersection(graph[i])) >= 3}
        if valid == active:
            break
        active = valid
    return {i: [j for j in graph[i] if j in active][:count] for i in sorted(active)}


def main():
    cfg, output = settings()
    frames, masks, key, reg, poses, K, _, shape, objects, _, load = load_context(output)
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
    if signature.get("depth_policy") != "metric_capture_multiview_v2" or not opts.get("scene_depth_limit_m"):
        raise ValueError("Android 센서 기반 full_scene 및 scene_depth_limit_m 설정이 필요합니다.")
    manifest = cache.parent / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}

    def depth_signature(value):
        value = dict(value or {})
        pointcloud = dict(value.get("pointcloud", {}))
        pointcloud.pop("sam2_fusion", None)
        value["pointcloud"] = pointcloud
        return value

    reuse = (
        previous.get("method") == "GoMVS"
        and previous.get("revision") == REVISION
        and previous.get("status") == "complete"
        and depth_signature(previous.get("input_signature")) == depth_signature(signature)
        and previous.get("sources") == {str(i): sources for i, sources in graph.items()}
        and previous.get("depth_policy") == signature["depth_policy"]
    )
    depth_workspace = key_run
    if reuse:
        depth_workspace = previous.get("depth_workspace", previous["workspace"])
        if Path(depth_workspace).name != depth_workspace:
            raise ValueError("잘못된 깊이 캐시 경로")
        source = cache.parent / depth_workspace
        reuse = all((source / f"{i:06d}.npz").is_file() and
                    (source / f"{i:06d}_normal.npy").is_file() for i in graph)
    if reuse:
        cloud = fuse_cached(graph, poses, K, shape, load, opts, source, cache, objects)
    else:
        depth_workspace = key_run
        cloud = reconstruct(graph, objects, poses, K, shape, load, opts, cache)

    if not cloud.has_points():
        raise ValueError(f"No points remain after filtering: {cache}")
    cloud.normalize_normals()
    held = sorted(poses.keys() - graph.keys())[::opts["validation_stride"]]
    with TemporaryDirectory(dir=folder) as tmp:
        ply = Path(tmp) / "object_points.ply"
        if not o3d.io.write_point_cloud(str(ply), cloud):
            raise OSError(ply)
        record = dict(
            status="complete",
            method="GoMVS",
            revision=REVISION,
            input_signature=signature,
            workspace=key_run,
            depth_workspace=depth_workspace,
            pointcloud_sha256=sha256(ply),
            depth_policy=signature["depth_policy"],
            anchors=list(graph),
            sources=graph,
            skipped_anchors=sorted(objects.keys() - graph.keys()),
            held_out=held,
            points=len(cloud.points),
            selection_mode="full_scene",
            verified_depths="verified",
            scene_depth_limit_m=opts["scene_depth_limit_m"],
        )
        payload = json.dumps(record, indent=2)
        ply.replace(folder / ply.name)
        for target in (cache.parent / "manifest.json", folder / "result.json"):
            pending = Path(tmp) / target.name
            pending.write_text(payload, encoding="utf-8")
            pending.replace(target)


if __name__ == "__main__":
    main()
