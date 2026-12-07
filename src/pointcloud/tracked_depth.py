"""Compare the baseline depth to observed surfaces from other SAM2 tracking views."""
from dataclasses import dataclass
import json

import cv2
import numpy as np

from visibility_pruning import on_image, project


@dataclass
class Observation:
    depth: np.ndarray
    xy: np.ndarray
    xyz: np.ndarray
    normals: np.ndarray
    labels: np.ndarray


def depth_normals(depth, camera, pose):
    y, x = np.indices(depth.shape, dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(camera).astype(np.float32).T
    position = rays * depth[..., None]
    tangent_y = np.gradient(position, axis=0)
    tangent_x = np.gradient(position, axis=1)
    normal = np.cross(tangent_x, tangent_y)
    length = np.linalg.norm(normal, axis=2)
    kernel = np.ones((3, 3), np.uint8)
    low = cv2.erode(depth, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (low > 0) & (cv2.dilate(depth, kernel) < 1.08 * low) & (length > 1e-10)
    normal /= np.maximum(length[..., None], 1e-10)
    normal[~valid] = 0
    return normal @ pose[:, :3].astype(np.float32)


def observations(depths, primary, labels, objects, cameras, poses, source, plane_intervals):
    # A sparse track must actually have been observed inside the same region in two images.
    anchors, sightings = {}, {}
    for i, depth in depths.items():
        ids = np.asarray(list(objects[i]), np.int64)
        xyz = np.asarray(list(objects[i].values())).reshape(-1, 3)
        uv, z = project(xyz, poses[i], cameras[i])
        on = on_image(uv, z, depth.shape)
        ids, uv, z = ids[on], uv[on], z[on]
        x, y = np.rint(uv).astype(int).T
        region = labels[i][y, x]
        anchors[i] = ids, uv, z, region
        for track, label in zip(ids, region):
            if label >= 0:
                key = (track, label)
                sightings[key] = sightings.get(key, 0) + 1

    result = {}
    for i, baseline in depths.items():
        core = labels[i]
        with np.load(source / f"{i:06d}_candidates.npz") as raw:
            measured = np.where(raw["far_stage3_ok"], raw["far_depth"], 0).astype(np.float32)
        ids, uv, z, region = anchors[i]
        shared = np.array([sightings.get((t, k), 0) >= 2 for t, k in zip(ids, region)], dtype=bool)
        for label in np.unique(region[shared]):
            _, parts = cv2.connectedComponents((core == label).astype(np.uint8), connectivity=4)
            rows = np.flatnonzero(shared & (region == label))
            x, y = np.rint(uv[rows]).astype(int).T
            membership = parts[y, x]
            for part in np.unique(membership):
                members = rows[membership == part]
                if len(members) < 4:
                    continue
                yy, xx = np.nonzero(parts == part)
                lo, hi, _ = plane_intervals(uv[members], z[members], np.column_stack((xx, yy)))
                bounded = np.isfinite(lo) & (hi > 0)
                yy, xx = yy[bounded], xx[bounded]
                fitted = np.sqrt(lo[bounded] * hi[bounded])
                observed = measured[yy, xx]
                measured[yy, xx] = np.where(abs(observed - fitted) < .02*fitted, observed, fitted)
        # A high-confidence nearer return in the donor can occlude a distant layer.
        use = primary[i] & ((measured <= 0) | (baseline <= 1.02*measured))
        measured[use] = baseline[use]
        measured[(core < 0) | ~np.isfinite(measured) | (measured <= 0)] = 0
        normals = depth_normals(measured, cameras[i], poses[i])
        y, x = np.nonzero(np.any(normals != 0, axis=2))
        xy = np.column_stack((x, y)).astype(np.float32)
        rays = np.column_stack((xy, np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
        xyz = (rays*measured[y,x,None] - poses[i][:,3]) @ poses[i][:,:3]
        result[i] = Observation(measured, xy, xyz.astype(np.float32), normals[y,x], core[y,x])
    return result


def project_donor(obs, pose, camera, core, near, eligible):
    uv, z = project(obs.xyz, pose, camera)
    rows = np.flatnonzero(on_image(uv, z, near.shape, 7))
    x, y = np.rint(uv[rows]).astype(int).T
    good = eligible[y,x] & (core[y,x] >= 0) & (obs.labels[rows] == core[y,x])
    rows, x, y = rows[good], x[good], y[good]
    pixel = y*near.shape[1] + x
    # For a many-to-one projection the first visible donor surface gets the pixel.
    order = np.lexsort((z[rows], pixel))
    _, first = np.unique(pixel[order], return_index=True)
    take = order[first]
    rows, x, y = rows[take], x[take], y[take]
    pix = np.column_stack((x, y, np.ones(len(x))))
    rays = pix @ np.linalg.inv(camera).T @ pose[:,:3]
    center = -pose[:,:3].T @ pose[:,3]
    normal = obs.normals[rows]
    denom = (rays*normal).sum(1)
    far = np.divide(((obs.xyz[rows]-center)*normal).sum(1), denom,
                    out=np.zeros(len(rows)), where=np.abs(denom)>1e-5)
    good = (far > 1.05*near[y,x]) & (np.abs(far-z[rows]) < .01*z[rows])
    return pixel[take][good], rows[good], far[good].astype(np.float32)


def warp_patch(gray, core, observed, rays, center_ray, z, normal, pose, camera, center):
    # Intersect the target's patch rays with the local tangent through its central sample.
    numerator = (center_ray*normal).sum(1)*z
    denom = np.einsum("nsc,nc->ns", rays, normal)
    distance = np.divide(numerator[:,None], denom, out=np.zeros_like(denom), where=np.abs(denom)>1e-5)
    camera_xyz = (rays @ pose[:,:3].T)*distance[...,None] + (pose[:,:3]@center+pose[:,3])
    projected = camera_xyz @ camera.T
    uv = (projected[:,:,:2]/np.maximum(projected[:,:,2:],1e-8)).astype(np.float32)
    h, w = gray.shape
    on = ((distance>0) & (camera_xyz[:,:,2]>0) & (uv[:,:,0]>=0) & (uv[:,:,0]<w-1)
          & (uv[:,:,1]>=0) & (uv[:,:,1]<h-1))
    x = np.rint(uv[:,:,0]).clip(0,w-1).astype(int)
    y = np.rint(uv[:,:,1]).clip(0,h-1).astype(int)
    intensity = cv2.remap(gray, uv, None, cv2.INTER_LINEAR).astype(np.float32)
    return intensity, on, core[y,x], observed[y,x], camera_xyz[:,:,2], uv


def photo_pair(i, j, pixel, rows, far, baseline, near_normals, observations_by_view, labels, gray,
               poses, cameras, centers):
    offsets = np.arange(-6, 7, 2)
    dx, dy = np.meshgrid(offsets, offsets)
    mid = dx.size//2
    y, x = np.unravel_index(pixel, baseline.shape)
    xx, yy = x[:,None]+dx.ravel(), y[:,None]+dy.ravel()
    ref = gray[i][yy,xx].astype(np.float32)
    rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1).astype(np.float32)
    rays = rays @ (np.linalg.inv(cameras[i]).T @ poses[i][:,:3]).astype(np.float32)
    center_ray = rays[:,mid]
    donor = observations_by_view[j]
    far_n = donor.normals[rows]
    near_n = near_normals[y,x].copy()
    missing = ~np.any(near_n != 0,axis=1)
    near_n[missing] = far_n[missing]
    def sample(z, normal):
        return warp_patch(gray[j], labels[j], donor.depth, rays, center_ray, z, normal,
                          poses[j], cameras[j], centers[i])
    f, f_on, f_id, f_obs, fz, f_uv = sample(far, far_n)
    a, a_on, a_id, a_obs, az, a_uv = sample(baseline[y,x], near_n)
    valid = (labels[i][yy,xx] == labels[i][y,x,None]) & f_on & a_on
    valid &= (f_id == labels[i][y,x,None]) & (np.abs(f_obs-fz)<.02*fz)
    valid &= (a_id[:,mid:mid+1]>=0) & (a_id==a_id[:,mid:mid+1]) & (a_obs >= .98*az)
    # The central source pixel must correspond to the actual transferred measurement.
    center_ok = valid[:,mid] & (np.linalg.norm(f_uv[:,mid]-donor.xy[rows],axis=1)<1.5)
    center_ok &= np.linalg.norm(f_uv[:,mid]-a_uv[:,mid],axis=1)>2
    count = valid.sum(1)
    weight = valid/np.maximum(count[:,None],1)
    def centered(values):
        return values - (weight*values).sum(1,keepdims=True)
    ref = centered(ref)
    energy = (weight*ref**2).sum(1)
    def similarity(values):
        v = centered(values)
        return 2*(weight*ref*v).sum(1)/np.maximum(energy + (weight*v*v).sum(1),1e-7)
    near_score, far_score = similarity(a), similarity(f)
    usable = center_ok & (count >= .8*dx.size) & (energy>9)
    near_support = usable & (np.abs(a_obs[:,mid]-az[:,mid])<.01*az[:,mid]) & (near_score>.85)
    far_wins = usable & (far_score>.85) & (far_score>near_score+.15)
    return usable, near_support, far_wins, np.column_stack((near_score,far_score)).astype(np.float32)
