import itertools
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch
import cv2
import numpy as np
from src.geometry import order_points, validate_cycle, rectify
from src.scanner import scan, Config
from scripts.fetch_data import extract
from main import read, save


class TestScanner(unittest.TestCase):
    def setUp(self):
        self.p = np.float32([[90, 40], [430, 60], [390, 360], [40, 310]])

    def test_permutations(self):
        for p in itertools.permutations(self.p):
            np.testing.assert_array_equal(order_points(p), self.p)

    def test_diamond(self):
        p = [[5, 0], [10, 5], [5, 10], [0, 5]]
        np.testing.assert_array_equal(order_points(p[::-1]), p)

    def test_invalid(self):
        for p in ([[0, 0], [1, 0], [2, 0], [0, 1]], self.p[[0, 1, 1, 3]]):
            with self.assertRaises(ValueError):
                order_points(p)
        with self.assertRaises(ValueError):
            validate_cycle(self.p[[1, 0, 2, 3]])

    def test_empty(self):
        out = scan(np.zeros((400, 500, 3), np.uint8))
        self.assertIsNone(out['binary'])
        self.assertEqual(out['status'], 'no_quad')

    def test_projection(self):
        source = np.full((300, 400, 3), 255, np.uint8)
        src = np.float32([[0, 0], [399, 0], [399, 299], [0, 299]])
        img = cv2.warpPerspective(source, cv2.getPerspectiveTransform(src, self.p), (500, 400))
        for limit in (1000, 400):
            res = scan(img, Config(max_side=limit))
            self.assertLess(np.linalg.norm(res['corners']-self.p, axis=1).max(), 5)
            self.assertGreater(res['binary'].mean(), 235)
        self.assertEqual(rectify(source, src).shape, (299, 399, 3))

    def test_paths(self):
        with self.assertRaises(ValueError):
            read('missing-photo.jpg')
        with patch('cv2.imwrite', return_value=False), self.assertRaises(OSError):
            save('x.png', np.zeros((10, 10)))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('../x.jpg', 'C:/x.jpg', 'bad.png', 'empty.txt'):
                f = Path(d) / 'bad.zip'
                with ZipFile(f, 'w') as z:
                    z.writestr(name, b'bad')
                with self.assertRaises(ValueError):
                    extract(f, d)

    def test_config(self):
        for kwargs in ({'block': 2}, {'low': 150}, {'blur': 4}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
