"""Calibrated corner checks only. These arrays never enter the LMS evaluation."""
import unittest

import cv2
import numpy as np

from src.scanner import scan


class Perspective(unittest.TestCase):
    def test_projected_corners(self):
        # Pinhole projection of a plane rotating around its vertical axis.
        x = np.array([-105., 105., 105., -105.])
        y = np.array([-148., -148., 148., 148.])
        for angle in (0, 45, 50, 60):
            theta = np.deg2rad(angle)
            depth = 650 - x * np.sin(theta)
            for offset in (-40, -20, 0, 20, 40):
                with self.subTest(angle=angle, offset=offset):
                    expected = np.column_stack((
                        320 + 720 * (x * np.cos(theta) + offset) / depth,
                        240 + 720 * y / depth))
                    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
                    cv2.fillConvexPoly(frame, np.rint(expected).astype(np.int32), (230,)*3)
                    result = scan(frame)
                    self.assertEqual(result['status'], 'detected')
                    error = np.linalg.norm(result['corners'] - expected, axis=1)
                    self.assertLess(error.max(), 5.)
                    self.assertEqual(result['binary'].shape, result['warped'].shape[:2])
