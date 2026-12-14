import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/pointcloud"))
from ground_plane import detect_ground


class GroundPlaneTest(unittest.TestCase):
    def setUp(self):
        camera = np.array([[60., 0., 36.], [0., 60., 48.], [0., 0., 1.]])
        y = np.indices((96, 72))[0]
        depth = np.divide(60., y-48, out=np.zeros_like(y, dtype=float), where=y > 54)
        depth[63:84, 36] *= .75
        depth[77, 13] = 0
        rng = np.random.default_rng(0)
        points = rng.uniform([-1., 1., 1.5], [1., 1., 5.], size=(180, 3))
        points[-35:, 1] = rng.uniform(.1, .8, 35)
        # Move the camera rig and the scene together to an arbitrary world frame.
        rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        translation = np.array([2., 3., 6.])
        self.normal = -rotation[:, 1]
        self.points = points @ rotation.T + translation
        self.objects = {i: dict(enumerate(self.points)) for i in range(5)}
        self.poses = {}
        for i in self.objects:
            center = translation + rotation[:, 0] * (i-2) * .15
            self.poses[i] = np.column_stack((rotation.T, -rotation.T @ center))
        self.cameras = dict.fromkeys(self.objects, camera)
        self.depths = dict.fromkeys(self.objects, depth)

    def detect(self):
        return detect_ground(self.objects, self.poses, self.cameras, self.depths)

    def test_floor_mask_preserves_thin_geometry_and_depth_discontinuities(self):
        plane = self.detect()
        np.testing.assert_allclose(plane.normal, self.normal, atol=1e-8)
        mask = plane.mask(self.depths[0], self.poses[0], self.cameras[0])
        self.assertTrue(mask[70, 20])
        self.assertFalse(mask[63:84, 35:38].any())
        self.assertFalse(mask[76:79, 12:15].any())
        normals = np.array([self.normal, -self.normal, [1., 0., 0.]])
        np.testing.assert_array_equal(plane.contains(self.points[:3], normals), [True, True, False])
        self.assertFalse(plane.contains(self.points[-35:]).any())

    def test_abstains_on_tabletop_with_lower_structure_or_empty_plane(self):
        self.points[-35:] -= self.normal
        self.assertIsNone(self.detect())
        self.points[-35:] = self.points[:35]
        self.assertIsNone(self.detect())

    def test_requires_broad_lower_image_evidence(self):
        self.depths[0][:, :35] = 0
        self.assertIsNone(self.detect())

    def test_range_compensation_protects_upright_feet_and_elevated_sheets(self):
        plane = self.detect()
        center = -self.poses[2][:, :3].T @ self.poses[2][:, 3]
        level = self.points[0] + 12 * self.poses[2][2, :3]
        points = level + np.array([-.15, .02, .02, .12])[:, None] * self.normal
        normals = np.array([self.normal, self.normal, self.poses[2][0, :3], self.normal])
        np.testing.assert_array_equal(plane.contains(points, normals, center), [True, True, False, False])

    def test_rejects_inverted_views(self):
        for pose in self.poses.values():
            pose[:2] *= -1
        self.assertIsNone(self.detect())
