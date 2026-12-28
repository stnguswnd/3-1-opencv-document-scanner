import cv2
import numpy as np


def order_points(points):
    """Order an unordered point set. Use validate_cycle on ordered contours."""
    p = np.asarray(points, np.float32)
    if p.shape != (4, 2) or not np.isfinite(p).all() or len(np.unique(p, axis=0)) != 4:
        raise ValueError('four distinct finite points required')
    x, y = (p - p.mean(0)).T
    p = p[np.argsort(np.arctan2(y, x))]
    # Twice the signed area by the shoelace formula, in image coordinates.
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) < 0:
        p = p[::-1]
    validate_cycle(p)
    return np.roll(p, -np.lexsort((p[:, 0], p[:, 1], p.sum(1)))[0], axis=0)


def validate_cycle(p):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError('four finite points required')
    edges = np.roll(p, -1, axis=0) - p
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError('collinear, concave or crossing contour')


def rectify(image, points):
    p = order_points(points)
    lengths = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
    w, h = np.rint(np.maximum(lengths[:2], lengths[2:])).astype(int)
    if min(w, h) < 2:
        raise ValueError('collapsed rectangle')
    dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    matrix = cv2.getPerspectiveTransform(p, dst)
    return cv2.warpPerspective(image, matrix, (int(w), int(h)))
