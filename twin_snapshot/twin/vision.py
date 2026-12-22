"""Colour-based detection of the green block and red bowl in the front camera (RGB uint8 images)."""
import cv2
import numpy as np


def _largest(mask, min_area):
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    a = int(stats[i, cv2.CC_STAT_AREA])
    return (float(cent[i][0]), float(cent[i][1]), a) if a >= min_area else None


def find_block(rgb, min_area=120):
    """(x, y, area) of the green block, or None. Hue-based, so it tolerates dimmer light."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    m = (h >= 65) & (h <= 95) & (s >= 90) & (v >= 30)
    return _largest(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), min_area)


def find_bowl(rgb, min_area=3000):
    """(x, y, area) of the red bowl, or None."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    m = ((h <= 8) | (h >= 172)) & (s >= 150) & (v >= 40)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    return _largest(m, min_area)


def luminance(rgb):
    """Mean Rec.601 luma, 0-255."""
    return float((rgb.reshape(-1, 3) @ np.array([0.299, 0.587, 0.114])).mean())
