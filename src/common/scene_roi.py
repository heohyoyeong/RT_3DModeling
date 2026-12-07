"""A floor-aligned reconstruction box in the registered scene's own coordinates."""
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2
import numpy as np

from common.data_io import sha256


class Region:
    def __init__(self, data):
        self.origin = np.asarray(data["origin"])
        self.axes = np.asarray(data["axes"])
        self.low, self.high = np.asarray(data["bounds"])
        self.floor_band = data["floor_band"]

    def contains(self, xyz):
        local = (xyz - self.origin) @ self.axes.T
        return ((local >= self.low) & (local <= self.high)).all(axis=1)

    def projection(self, pose, K, shape):
        # Ray-box intersection handles cameras inside the box and near-plane clipping.
        y, x = np.indices(shape, dtype=np.float32)
        rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ (
            np.linalg.inv(K).T @ pose[:, :3] @ self.axes.T)
        origin = (-pose[:, :3].T @ pose[:, 3] - self.origin) @ self.axes.T
        parallel = np.abs(rays) < 1e-12
        divisor = np.where(parallel, 1, rays)
        a, b = (self.low - origin) / divisor, (self.high - origin) / divisor
        near = np.where(parallel, -np.inf, np.minimum(a,b)).max(axis=2)
        far = np.where(parallel, np.inf, np.maximum(a,b)).min(axis=2)
        missed = (parallel & ((origin < self.low) | (origin > self.high))).any(axis=2)
        return (~missed & (far > np.maximum(near, 0))).astype(np.uint8)

    def crop_cloud(self, cloud):
        xyz = np.asarray(cloud.points)
        inside = self.contains(xyz)
        height = (xyz - self.origin) @ self.axes[2]
        normal = np.asarray(cloud.normals)
        floor = inside & (np.abs(height) <= self.floor_band) & (
            np.abs(normal @ self.axes[2]) >= np.cos(np.deg2rad(25)) * np.maximum(np.linalg.norm(normal, axis=1), 1e-10))
        return cloud.select_by_index(np.flatnonzero(inside & ~floor)), dict(
            outside_box=int((~inside).sum()), floor_points=int(floor.sum()), floor_band=self.floor_band)


def select_bounds(points, colors, axes, title):
    coords = points[:, axes]
    lo, hi = np.percentile(coords, [0.5, 99.5], axis=0)
    scale = 840 / max(np.max(hi-lo), 1e-10)
    offset = (lo + hi) / 2
    pixels = np.rint((coords-offset)*[scale, -scale] + 450).astype(int)
    canvas = np.full((900,900,3), 30, np.uint8)
    for (x,y), color in zip(pixels, colors):
        if 0 <= x < 900 and 0 <= y < 900:
            cv2.circle(canvas, (int(x),int(y)), 2, tuple(map(int,color[::-1])), -1)
    try:
        x,y,w,h = cv2.selectROI(title, canvas, fromCenter=False)
    finally:
        cv2.destroyWindow(title)
    if min(w,h) < 3:
        raise RuntimeError("범위 선택 취소")
    corners = (np.array([[x,y+h],[x+w,y]]) - 450) / [scale,-scale] + offset
    return corners


def pick(reg):
    import open3d as o3d
    xyz, rgb = reg["scene_xyz"], reg["scene_rgb"]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(rgb.astype(float)/255)
    print("[3D 범위] 바닥에서 멀리 떨어진 세 점을 Shift+좌클릭하세요. "
          "첫 두 점 방향이 상자 가로축입니다. Shift+우클릭 취소, Q 완료.", flush=True)
    viewer = o3d.visualization.VisualizerWithEditing()
    if not viewer.create_window("Pick 3 FLOOR points - Shift+click then Q"):
        raise RuntimeError("3D 선택 창 열기 실패")
    try:
        viewer.add_geometry(cloud)
        viewer.run()
        chosen = viewer.get_picked_points()
    finally:
        viewer.destroy_window()
    if len(chosen) != 3:
        raise ValueError("바닥에서 일직선이 아닌 세 점을 선택하세요.")
    origin, b, c = xyz[chosen]
    axis = b-origin
    up = np.cross(axis, c-origin)
    span = max(np.linalg.norm(c-origin), np.linalg.norm(axis))
    if np.linalg.norm(up) <= 0.02 * span**2:
        raise ValueError("세 점이 너무 가깝거나 일직선입니다. 바닥에 넓은 삼각형을 잡으세요.")
    axis /= np.linalg.norm(axis)
    up /= np.linalg.norm(up)
    poses = reg["w2c"]
    cameras = -np.einsum("nji,nj->ni", poses[:,:,:3], poses[:,:,3])
    if np.median((cameras-origin) @ up) < 0:
        up *= -1
    basis = np.array([axis, np.cross(up, axis), up])
    local = (xyz-origin) @ basis.T
    print("[위에서 본 장면] 남길 바닥 범위를 사각형으로 드래그한 뒤 Enter", flush=True)
    low, high = select_bounds(local,rgb,[0,1],"Top - drag target footprint and press Enter")
    footprint = ((local[:,:2]>=low)&(local[:,:2]<=high)).all(axis=1)
    if footprint.sum() < 3:
        raise ValueError("선택 범위 안의 희소점이 부족합니다.")
    print("[옆에서 본 장면] 남길 최고 높이에 사각형 윗변을 맞추세요. 아랫면은 바닥으로 고정합니다.", flush=True)
    _, top = select_bounds(local[footprint],rgb[footprint],[0,2],"Side - top edge sets height; press Enter")
    if top[1] <= 0:
        raise ValueError("바닥 위의 높이를 선택하세요.")
    band = 0.003 * min(top[1], np.linalg.norm(high-low))
    return dict(origin=origin.tolist(),axes=basis.tolist(),floor_band=float(band),
                bounds=[[*low,-band],[*high,top[1]]])


def load_region(registration, reg, interactive=False):
    path = registration.with_name("scene_roi.json")
    key = sha256(registration)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("registration_sha256") == key:
            return Region(data)
    if not interactive:
        raise ValueError("현재 정합에 맞는 3D 범위가 없습니다. pointcloud 단계를 실행하세요.")
    data = dict(registration_sha256=key, **pick(reg))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2)
    Path(tmp.name).replace(path)
    return Region(data)
