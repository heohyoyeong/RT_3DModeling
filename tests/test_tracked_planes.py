import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/pointcloud"))
from sam2_fusion import TrackMasks, options
from tracked_planes import recover_tracked_planes


class TrackedPlaneTest(unittest.TestCase):
    """A smooth sheet with a cut-out observed from three translated cameras."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        (self.cache / "sam2_fusion").mkdir()
        (self.cache / "sam2_fusion/summary.json").write_text("{}")
        (self.cache / "free_space_deletions").mkdir()
        camera = np.array([[64., 0., 48.], [0., 64., 40.], [0., 0., 1.]])
        self.frames = [0, 1, 2]
        self.cameras = dict.fromkeys(self.frames, camera)
        self.objects = {i: {} for i in self.frames}
        self.poses, self.tracks, self.images, self.depths, self.surfaces = {}, {}, {}, {}, {}
        self.xyz, self.colors, self.normals = [], [], []
        for i, shift in enumerate((0., -.5, .5)):
            pose = np.column_stack((np.eye(3), [-shift, 0., 0.]))
            self.poses[i] = pose
            self.images[i] = np.full((80, 96, 3), 130, np.uint8)
            z = np.full((80, 96), 2., np.float32)
            self.depths[i] = z
            self.surfaces[i] = (np.zeros_like(z), np.zeros_like(z))
            core = np.full(z.shape, 7, np.int32)
            col = 48 - int(32*shift)
            core[30:50, col-3:col+4] = -1
            path = self.cache / f"{i}.npz"
            np.savez(path, ids=[7], masks=np.packbits((core == 7)[None], axis=2), core_ids=core)
            self.tracks[i] = TrackMasks(path)
            mask = np.zeros_like(z, np.uint8)
            mask[4::8, 4::8] = 255
            mask[core < 0] = 0
            cv2.imwrite(str(self.cache / f"{i:06d}_fused.png"), mask)
            cv2.imwrite(str(self.cache / f"{i:06d}_recovered.png"), np.zeros_like(mask))
            y, x = np.nonzero(mask)
            rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera).T
            self.xyz.append(2*rays - pose[:, 3])
            self.colors.append(np.zeros_like(rays))
            self.normals.append(np.tile([0., 0., -1.], (len(x), 1)))

    def recover(self, **settings):
        recover_tracked_planes(self.xyz, self.colors, self.normals, self.depths, self.poses,
                               self.cameras, self.frames, self.tracks, self.cache, self.images,
                               {}, self.surfaces, options(settings), objects=self.objects)
        report = json.loads((self.cache / "sam2_fusion/summary.json").read_text())
        self.assertEqual(report["final_points"], sum(map(len, self.xyz)))
        return cv2.imread(str(self.cache / "000000_recovered.png"), 0) > 0

    def test_recover_weak_depth_inside_hull_without_crossing_mask_or_nearer_object(self):
        self.depths[0][40, 39] = 3.
        self.depths[0][40, 40] = 1.
        np.savez(self.cache / "free_space_deletions/000000.npz", origin_xy=[[41, 40]])
        recovered = self.recover()
        self.assertTrue(recovered[40, 39])
        self.assertFalse(recovered[40, 40:42].any())
        self.assertFalse(recovered[30:50, 45:52].any())
        self.assertFalse(recovered[:4].any())
        y, x = np.nonzero(cv2.imread(str(self.cache / "000000_fused.png"), 0))
        pixels = self.xyz[0] @ self.cameras[0].T
        np.testing.assert_allclose(pixels[:, :2]/pixels[:, 2:], np.column_stack((x, y)))
        np.testing.assert_allclose(self.xyz[0][:, 2], 2.)

    def test_sparse_background_observation_vetoes_front_sheet(self):
        self.objects[0][1] = np.array([-.375, 0., 3.])
        recovered = self.recover()
        self.assertFalse(recovered[39:42, 39:42].any())
        self.assertTrue(recovered[40, 38])

    def test_one_depth_witness_cannot_fill(self):
        self.depths[1][:] = 4.
        self.assertFalse(self.recover().any())

    def test_respects_target_track_filter(self):
        self.assertFalse(self.recover(target_track_ids=[9]).any())
