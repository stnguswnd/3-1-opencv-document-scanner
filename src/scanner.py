from dataclasses import dataclass
import cv2
import numpy as np
from .geometry import order_points, rectify


@dataclass(frozen=True)
class Config:
    blur: int = 5
    low: int = 50
    high: int = 150
    close: int = 3
    block: int = 31
    c: float = 10
    max_side: int = 1000

    def __post_init__(self):
        if not (0 <= self.low < self.high and self.blur > 0 and self.blur % 2
                and self.block >= 3 and self.block % 2 and self.close >= 0 and self.max_side > 0):
            raise ValueError('invalid thresholds or kernel size')


def scan(image, config=Config()):
    if image is None or image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError('expected uint8 BGR image')
    scale = min(1, config.max_side / max(image.shape[:2]))
    thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (config.blur,)*2, 0)
    edges = cv2.Canny(blurred, config.low, config.high)
    if config.close:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((config.close,)*2, np.uint8))
    overlay = image.copy()
    result = dict(original=image, preprocessed=blurred, edges=edges, contour_overlay=overlay,
                  warped=None, binary=None, corners=None, status='no_quad')
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    ranked = sorted(contours, key=cv2.contourArea, reverse=True)
    # Explain rejections without changing the order or thresholds of candidates.
    result['max_contour_pct'] = 100 * cv2.contourArea(ranked[0]) / (w*h) if ranked else 0.
    result['rejections'] = []
    for contour in ranked:
        if cv2.contourArea(contour) < .08*h*w:
            result['rejections'].append('remaining area < 8%')
            break
        for ratio in (.02, .03, .04):
            q = cv2.approxPolyDP(contour, ratio*cv2.arcLength(contour, True), True)
            if len(q) != 4 or not cv2.isContourConvex(q):
                result['rejections'].append(f'vertices={len(q)}' if len(q) != 4 else 'nonconvex')
                continue
            p = order_points(q[:, 0])
            area = cv2.contourArea(p) / (w*h)
            side = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
            if not .08 <= area < .97 or side.min() < min(w, h)*.08 or side.max()/side.min() > 5:
                result['rejections'].append(
                    f'area={area:.2%}, min_side={side.min()/min(w,h):.1%}, ratio={side.max()/side.min():.2f}')
                continue
            p *= np.array([image.shape[1]/w, image.shape[0]/h])
            cv2.polylines(overlay, [p.astype(np.int32)], True, (0, 200, 0), 5)
            for i, point in enumerate(p):
                cv2.putText(overlay, str(i), tuple(point.astype(int)), 0, 1.4, (0, 0, 255), 4)
            warped = rectify(image, p)
            binary = cv2.adaptiveThreshold(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 255,
                                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                           config.block, config.c)
            result.update(corners=p, status='detected', warped=warped, binary=binary)
            return result
    return result
