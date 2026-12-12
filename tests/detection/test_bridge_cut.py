"""Unit tests for diagonal gap-line bridge splitting in src/detection/db_mobilenetv3.py."""
from __future__ import annotations

import cv2
import numpy as np

from src.detection.db_mobilenetv3 import cut_touching_bridges_mask


def _count_components(mask: np.ndarray) -> int:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return sum(1 for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= 20)


def test_splits_vertical_h_shape_touching_lines():
    mask = np.zeros((160, 80), dtype=np.uint8)
    # Two vertical lines (width 12 each, gap 12) touching at y=50..64 (15 px bridge)
    mask[10:140, 10:22] = 1
    mask[20:130, 34:46] = 1
    mask[50:65, 20:36] = 1
    assert _count_components(mask) == 1
    out = cut_touching_bridges_mask(mask, is_vertical=True)
    assert _count_components(out) == 2


def test_splits_vertical_slanted_arch_like_houbou_junshiromi():
    mask = np.zeros((160, 80), dtype=np.uint8)
    # Left leg slanted diagonally from top-right to bottom-left; right leg vertical
    for y in range(10, 140):
        lx = int(round(26 - 0.12 * y))
        mask[y, lx : lx + 12] = 1
    mask[20:130, 44:56] = 1
    # Top arch bridge connecting y=20..48
    mask[20:48, 28:46] = 1
    assert _count_components(mask) == 1
    out = cut_touching_bridges_mask(mask, is_vertical=True)
    assert _count_components(out) == 2


def test_splits_horizontal_touching_lines():
    mask = np.zeros((80, 160), dtype=np.uint8)
    mask[10:22, 10:140] = 1
    mask[34:46, 20:130] = 1
    mask[20:36, 55:70] = 1
    assert _count_components(mask) == 1
    out = cut_touching_bridges_mask(mask, is_vertical=False)
    assert _count_components(out) == 2


def test_does_not_split_single_slanted_vertical_line():
    mask = np.zeros((160, 80), dtype=np.uint8)
    for y in range(10, 140):
        cx = int(round(18 + 0.25 * y))
        mask[y, cx : cx + 14] = 1
    assert _count_components(mask) == 1
    out = cut_touching_bridges_mask(mask, is_vertical=True)
    assert _count_components(out) == 1


def test_does_not_split_solid_block():
    mask = np.zeros((160, 80), dtype=np.uint8)
    mask[20:120, 15:60] = 1
    out = cut_touching_bridges_mask(mask, is_vertical=True)
    assert _count_components(out) == 1
