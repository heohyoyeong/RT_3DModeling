"""Orient a single rigid reconstruction with gravity and estimate a local metre scale."""
from pathlib import Path
import os

import numpy as np
os.environ.setdefault("GLOG_minloglevel", "2")
import pycolmap as pc

pc.logging.minloglevel = pc.logging.ERROR
pc.logging.stderrthreshold = pc.logging.ERROR
pc.logging.alsologtostderr = False
pc.logging.logtostderr = False
from scipy.spatial.transform import Rotation, Slerp

from camera_registration.capture import columns, read_csv


def fit_horizontal(x, y):
    """Robust complex least squares, disallowing tilt and reflections."""
    a = x[:, 0]+1j*x[:, 1]
    b = y[:, 0]+1j*y[:, 1]
    weights = np.ones(len(x))
    for _ in range(8):
        u, v = np.average(a, weights=weights), np.average(b, weights=weights)
        var = np.sum(weights*abs(a-u)**2)
        if var < 1e-9:
            raise ValueError("No horizontal motion for scale estimation")
        z = np.sum(weights*np.conj(a-u)*(b-v))/var
        errors = abs(z*(a-u) - (b-v))
        weights = np.minimum(1., max(.25,1.5*np.median(errors))/np.maximum(errors,1e-6))
    return abs(z), np.angle(z), errors


def align(model, capture, verbose=False):
    cameras = {int(Path(im.name).stem):im for im in model.images.values() if im.has_pose}
    ids = sorted(cameras)
    centers = np.array([cameras[i].projection_center() for i in ids])
    views = np.stack([cameras[i].cam_from_world().rotation.matrix() for i in ids])
    t = capture.times[ids]
    rows = read_csv(capture.folder, "imu_rotation")
    device = Slerp(capture.clock(rows), Rotation.from_quat(columns(rows, "qx","qy","qz","qw")))(t)
    up_cam = device.inv().apply([0,0,1]) @ capture.mount.T
    ups = np.einsum("nji,nj->ni", views, up_cam)
    up = np.median(ups, axis=0)
    up /= np.linalg.norm(up)
    tilt = np.degrees(np.arccos(np.clip(ups@up,-1.,1.)))
    level = Rotation.align_vectors([0.,0.,1.], up)[0].as_matrix()
    flat = (centers-centers[0]) @ level.T
    rows = [r for r in read_csv(capture.folder, "gps") if r["provider"] == "gps"
            and r["accuracy_m"] and 0 < float(r["accuracy_m"]) < 20]
    epoch = capture.clock(rows,"elapsed_realtime_ns")
    select = (epoch>=t[0]) & (epoch<=t[-1])
    if select.sum() < 6:
        raise ValueError("Not enough GPS observations in the registered interval")
    ll = columns(rows,"longitude","latitude")[select]
    gps = (ll-ll[0]) * [111320*np.cos(np.deg2rad(ll[0,1])),111320]
    path = np.array([np.interp(epoch[select],t,x) for x in flat.T[:2]]).T
    scale, yaw, errors = fit_horizontal(path, gps)
    world = Rotation.from_euler("z",yaw).as_matrix() @ level
    scaled = scale * (centers-centers[0]) @ world.T
    motion = capture.rot[ids]
    predicted = motion[1:].transpose(0,2,1) @ motion[:-1]
    actual = views[1:] @ views[:-1].transpose(0,2,1)
    delta = Rotation.from_matrix(predicted.transpose(0,2,1) @ actual).magnitude()
    capture.stats.update(registered_keyframes=len(ids), sparse_points=model.num_points3D(),
        mean_reprojection_px=float(model.compute_mean_reprojection_error()),
        gyro_delta_deg_median_p95=np.percentile(np.rad2deg(delta),[50,95]).tolist(),
        gravity_error_deg_median_p95=np.percentile(tilt,[50,95]).tolist(),
        gps_epochs=int(select.sum()), gps_rmse_m=float(np.mean(errors**2)**.5),
        local_meters_per_sfm_unit=float(scale), axes="local east, north, up; origin first camera",
        camera_extent_m=np.ptp(scaled,axis=0).tolist())
    if (capture.folder/"barometer.csv").is_file():
        rows = read_csv(capture.folder, "barometer")
        baro = np.interp(t,capture.clock(rows),columns(rows,"baro_altitude_m").ravel())
        residual = scaled[:,2]-baro
        capture.stats.update(baro_relative_rmse_m=float(np.std(residual)),
                             baro_range_m=float(np.ptp(baro)))
    if verbose:
        print("[Sensors]",capture.stats,flush=True)
    model.transform(pc.Sim3d(float(scale),pc.Rotation3d(world),-scale*(world@centers[0])))
