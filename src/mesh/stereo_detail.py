"""Calibrated OpenCV semi-global stereo on registered photographs."""
import cv2
import numpy as np


def partners(frame, poses, training, camera, size, depth):
    """Find two overlapping views with lateral parallax in different directions."""
    w, h = size
    pose = poses[frame]
    pixels = np.array([[w*x, h*y, 1.] for x in (.25, .5, .75) for y in (.25, .5, .75)])
    world = ((pixels @ np.linalg.inv(camera).T) * depth - pose[:, 3]) @ pose[:, :3]
    center = -pose[:, :3].T @ pose[:, 3]
    ranked = []
    for other in training:
        if other == frame:
            continue
        q = poses[other]
        delta = pose[:, :3] @ (-q[:, :3].T @ q[:, 3] - center)
        lateral = np.linalg.norm(delta[:2])
        if not .018*depth < lateral < .17*depth or abs(delta[2]) > lateral:
            continue
        local = world @ q[:, :3].T + q[:, 3]
        uv = local @ camera.T
        uv = uv[:, :2] / np.maximum(local[:, 2:], 1e-8)
        overlap = (local[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if overlap.sum() >= 7:
            ranked.append((abs(lateral / depth - .055), int(other), delta[:2] / lateral))
    if not ranked:
        return []
    ranked.sort(key=lambda item: item[:2])
    _, first, direction = ranked[0]
    for _, other, second_direction in ranked[1:]:
        if direction @ second_direction < .25:
            return [first, other]
    return []


def pair_depth(left, right, camera, ref_pose, src_pose, nearest):
    """Return optical-axis Z on the original left raster. Invalid matches stay zero."""
    rgb, mask = left
    h, w = mask.shape
    size = (w, h)
    rotation = src_pose[:, :3] @ ref_pose[:, :3].T
    shift = src_pose[:, 3] - rotation @ ref_pose[:, 3]
    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        camera, None, camera, None, size, rotation, shift,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    vertical = abs(p2[1, 3]) > abs(p2[0, 3])
    axis = int(vertical)
    span = h if vertical else w
    max_disp = abs(p2[axis, 3]) / nearest
    result = np.zeros((h, w), np.float32)
    if not np.isfinite(max_disp) or span < 48:
        return result
    count = min(int(np.ceil(max_disp / 16)) * 16 + 16, ((span//2)//16)*16)
    start = 0 if p2[axis, 3] < 0 else 1-count

    images, masks = [], []
    for (image, valid), rot, proj in zip((left, right), (r1,r2), (p1,p2)):
        mx,my = cv2.initUndistortRectifyMap(camera, None, rot, proj, size, cv2.CV_32FC1)
        gray = cv2.remap(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), mx,my,cv2.INTER_LINEAR)
        inside = cv2.remap(valid.astype(np.uint8), mx,my,cv2.INTER_NEAREST).astype(bool)
        images.append(np.ascontiguousarray(gray.T if vertical else gray))
        masks.append(inside.T if vertical else inside)

    def disparity(a, b, minimum):
        stereo = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=count,
                    blockSize=3, P1=72, P2=288, uniquenessRatio=10, disp12MaxDiff=1,
                    preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return stereo.compute(a,b).astype(np.float32) / 16

    reverse_start = -(start+count-1)
    d = disparity(*images, start)
    rev = disparity(images[1],images[0],reverse_start)
    y,x = np.indices(d.shape)
    other_x = np.rint(x-d).astype(int)
    valid = masks[0] & (other_x>=0) & (other_x<span) & (d>start-1)
    other_x = np.clip(other_x,0,span-1)
    back = rev[y,other_x]
    valid &= masks[1][y,other_x] & (back>reverse_start-1) & (np.abs(d+back)<=1)
    if vertical:
        d,valid = d.T.copy(),valid.T
    # Q takes rectified x,y and disparity (vertical disparity for vertical rigs).
    rectified = cv2.reprojectImageTo3D(d, q)[valid]
    local = rectified[np.isfinite(rectified).all(axis=1)] @ r1
    local = local[np.isfinite(local).all(axis=1) & (local[:,2]>0)]
    uv = local @ camera.T
    x,y = np.rint(uv[:,:2]/local[:,2:]).astype(int).T
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)
    result.fill(np.inf)
    np.minimum.at(result,(y[inside],x[inside]),local[inside,2])
    result[~np.isfinite(result) | ~mask] = 0
    return result
