import unittest

import numpy as np

from src.pointcloud.supported_patch import _extend_planes


class MeasuredPlaneExtensionTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((33, 33))
        self.camera = np.array([[60., 0., 16.], [0., 60., 16.], [0., 0., 1.]])
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(self.camera).T
        normal = np.array([0.3, -0.4, -1.])
        normal /= np.linalg.norm(normal)
        self.measured = (-3. / (rays @ normal)).astype(np.float32)
        self.plane = np.zeros_like(self.measured)
        self.plane[15, 15] = self.measured[15, 15]
        self.normals = np.zeros((*x.shape, 3), np.float32)
        self.normals[15, 15] = normal
        self.labels = np.ones(x.shape, np.int32)

    def extend(self, rejected=None):
        return _extend_planes((self.plane, self.normals, self.measured), self.labels,
                              self.camera, self.plane == 0, rejected)[0]

    def test_slanted_plane_stops_at_eight_pixels_from_original_support(self):
        output = self.extend()
        y, x = np.indices(output.shape)
        within = (x-15)**2 + (y-15)**2 <= 8**2
        np.testing.assert_array_equal(output > 0, within)
        np.testing.assert_allclose(output[within], self.measured[within], rtol=1e-6)
        self.assertEqual(np.count_nonzero(self.plane), 1)

    def test_diagonal_cannot_skip_a_foreign_pixel_or_a_depth_gap(self):
        self.labels[17, 17] = 2
        self.assertEqual(self.extend()[18, 19], 0)
        self.labels[17, 17] = 1
        self.measured[17, 17] = 0
        self.assertEqual(self.extend()[18, 19], 0)

    def test_pruned_depth_blocks_its_own_layer_along_the_path(self):
        rejected = np.zeros_like(self.measured)
        rejected[15, 19] = self.measured[15, 19]
        self.assertEqual(self.extend(rejected)[15, 23], 0)
        rejected[15, 19] *= 2
        self.assertAlmostEqual(self.extend(rejected)[15, 23], self.measured[15, 23], places=5)
