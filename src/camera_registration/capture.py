"""Android capture clocks and relative camera motion. No absolute GPS in model files."""
import csv
import hashlib
import json

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation


def read_csv(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def columns(rows, *keys):
    return np.array([[float(row[k]) for k in keys] for row in rows])


class Capture:
    def __init__(self, video, manifest):
        self.folder = video.parent
        camera = json.loads((self.folder/"session_metadata.json").read_text(encoding="utf-8"))["camera"]
        if camera["timestampSource"] != "REALTIME":
            raise ValueError("Camera and IMU need a common elapsed realtime clock")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.origin = data["frames"][0]["sensor_timestamp_ns"]
        self.times = np.array([(row["mid_exposure_ns"]-self.origin)*1e-9 for row in data["frames"]])
        reader = cv2.VideoCapture(str(video))
        angle = int(reader.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
        reader.release()
        self.mount = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ Rotation.from_quat(
            camera["poseRotation"]).as_matrix()
        left, top, right, bottom = map(int, camera["activeArraySize"].split(","))
        self.focal_ratio = np.mean(camera["intrinsicCalibration"][:2])/max(right-left,bottom-top)
        gyro = read_csv(self.folder, "imu_gyro")
        t = self.clock(gyro)
        if (t[0] > self.times[0] or t[-1] < self.times[-1] or
                np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > .1):
            raise ValueError("Gyro coverage or timestamps invalid")
        rate = columns(gyro, "gx_rads", "gy_rads", "gz_rads")
        integral = cumulative_trapezoid(rate, t, axis=0, initial=0.)
        angles = np.column_stack([np.interp(self.times, t, v) for v in integral.T])
        step = Rotation.from_rotvec(np.diff(angles, axis=0))
        self.spin = np.r_[0., np.cumsum(step.magnitude())]
        self.rates = np.interp(self.times, t, np.linalg.norm(rate, axis=1))
        # Camera-to-initial-device rotations. Compose increments in body coordinates.
        self.rot = np.empty((len(self.times), 3, 3))
        self.rot[0] = np.eye(3)
        for i, delta in enumerate(step.as_matrix()):
            self.rot[i+1] = self.rot[i] @ delta
        self.rot = self.rot @ self.mount.T
        active = (t>=self.times[0]) & (t<=self.times[-1])
        self.stats = dict(frame_count=len(self.times), gyro_samples=int(active.sum()), rotation_deg=angle,
                          max_gyro_gap_ms=float(np.diff(t[active]).max()*1000))

    def clock(self, rows, field="timestamp_ns"):
        return np.array([(int(row[field])-self.origin)*1e-9 for row in rows])

    def keyframes(self, step):
        ids = [0]
        while ids[-1] < len(self.times)-1:
            first = ids[-1]
            stop = min(len(self.times)-1, first+step,
                       int(np.searchsorted(self.spin, self.spin[first]+np.deg2rad(11))))
            if stop == len(self.times)-1:
                ids.append(stop)
                break
            choices = np.arange(max(first+1,stop-2),stop+1)
            ids.append(int(choices[np.argmin(self.rates[choices]+.12*(stop-choices))]))
        self.stats["requested_keyframes"] = len(ids)
        return ids

    def predict(self, uv, i, j, K):
        H = K @ (self.rot[j].T @ self.rot[i]) @ np.linalg.inv(K)
        return cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2)

    def cache(self, output, key, opts, anchors):
        spec = [key, opts, anchors, self.focal_ratio, self.stats["rotation_deg"], "gps_loop_v3_sift3k"]
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        return output/"camera_registration"/"sfm_cache"/digest


def registration_current(session, cfg):
    """Allow a depth-only rebuild when capture files and registration are unchanged."""
    from common.data_io import ROOT, segmented_frames, video_identity
    video = ROOT.parent / "input" / session / "video.mp4"
    output = ROOT.parent / "output" / session
    reg = output / "camera_registration" / "registration.npz"
    manifest = output / "segmentation" / "frames.json"
    if not reg.is_file() or not manifest.is_file():
        return False
    try:
        stamp = reg.stat().st_mtime_ns
        if any(p.stat().st_mtime_ns > stamp for p in video.parent.iterdir() if p.suffix in (".json", ".csv")):
            return False
        if json.loads(manifest.read_text(encoding="utf-8"))["identity"] != video_identity(video):
            return False
        frames, _, key = segmented_frames(output)
        if any(p.stat().st_mtime_ns > stamp for p in frames):
            return False
        opts = cfg["registration"]
        cap = Capture(video, manifest)
        folder = cap.cache(output, key, opts, cap.keyframes(opts["anchor_step"]))
        with np.load(reg) as data:
            return (str(data["video_key"]) == key and "capture_alignment" in data
                    and (folder / "sfm.db").is_file()
                    and ("sfm_key" not in data or str(data["sfm_key"]) == folder.name))
    except (OSError, KeyError, ValueError, IndexError):
        return False
