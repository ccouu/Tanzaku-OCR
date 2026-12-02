from __future__ import annotations

import math

import numpy as np

try:
    import pytest

    cv2 = pytest.importorskip("cv2")
except ImportError:
    import cv2  # noqa: F401

from src.detection.seg_polygons import split_mixed_fontsize_polygon, split_packed_multiline_polygon


def _box_wh(poly: np.ndarray) -> tuple[float, float]:
    w = float(poly[:, 0].max() - poly[:, 0].min())
    h = float(poly[:, 1].max() - poly[:, 1].min())
    return w, h


def test_horizontal_mixed_fontsize_20px_plus_10px_splits_tightly():
    """Horizontal 20px (40%) + 10px (60%) mixed-font box splits into 2 tight boxes with zero glyph slicing."""
    pm = np.zeros((160, 320), dtype=np.float32)
    # Total span x=[40..240] (L=200): left 40% (80px) is 20px tall, right 60% (120px) is 10px tall
    # Draw individual glyphs with inter-glyph valleys so we verify the cut snaps to the gap at x=118..122
    for gx in (42, 62, 82, 102):
        pm[50:70, gx : gx + 16] = 0.88  # 4 large 20px-tall glyphs (x=42..118)
    pm[55:65, 118:122] = 0.25  # weak DBNet bridge / inter-segment valley
    for gx in range(122, 236, 12):
        pm[55:65, gx : gx + 10] = 0.86  # small 10px-tall glyphs (x=122..240)

    poly = np.array([[40, 48], [240, 48], [240, 72], [40, 72]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 320, 160, orientation_flag=0)
    assert len(parts) == 2

    parts_sorted = sorted(parts, key=lambda p: float(p[:, 0].min()))
    left, right = parts_sorted
    lw, lh = _box_wh(left)
    rw, rh = _box_wh(right)

    # Split point must land cleanly in the valley x in [117, 123] without slicing any glyph
    cut_x = float(left[:, 0].max())
    assert 117.0 <= cut_x <= 123.0, f"Expected cut in valley [117, 123], got {cut_x}"
    assert abs(float(right[:, 0].min()) - cut_x) <= 1.5

    # Tight cross-axis heights: ~20px for left half, ~10px for right half
    assert 19.0 <= lh <= 25.0, f"Expected left height ~20px, got {lh}"
    assert 9.0 <= rh <= 14.0, f"Expected right height ~10px, got {rh}"
    assert lw >= 70.0 and rw >= 110.0


def test_vertical_mixed_fontsize_splits_top_and_bottom():
    """Vertical (ori=1) mixed-font box splits top/bottom into 2 tight boxes."""
    pm = np.zeros((320, 160), dtype=np.float32)
    # Total span y=[40..240] (L=200): top 40% is 22px wide, bottom 60% is 10px wide
    for gy in (42, 64, 86, 102):
        pm[gy : gy + 16, 50:72] = 0.88  # large 22px-wide vertical glyphs
    pm[118:123, 56:66] = 0.28  # weak bridge / valley
    for gy in range(123, 236, 12):
        pm[gy : gy + 10, 56:66] = 0.86  # small 10px-wide vertical glyphs

    poly = np.array([[48, 40], [74, 40], [74, 240], [48, 240]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 160, 320, orientation_flag=1)
    assert len(parts) == 2

    parts_sorted = sorted(parts, key=lambda p: float(p[:, 1].min()))
    top, bot = parts_sorted
    tw, th = _box_wh(top)
    bw, bh = _box_wh(bot)

    cut_y = float(top[:, 1].max())
    assert 117.0 <= cut_y <= 124.0, f"Expected cut in valley [117, 124], got {cut_y}"
    assert 20.0 <= tw <= 26.0, f"Expected top width ~22px, got {tw}"
    assert 9.0 <= bw <= 14.0, f"Expected bottom width ~10px, got {bw}"
    assert th >= 70.0 and bh >= 110.0


def test_uniform_height_with_small_kana_or_dash_dip_does_not_false_split():
    """Uniform-height box with a small kana (`っ`) or dash (`ー`) dip in the middle must NOT false-split."""
    pm = np.zeros((160, 320), dtype=np.float32)
    # 20px glyphs on left, brief 6px-tall dash/small-kana dip in middle (16px wide), 20px glyphs on right
    for gx in (40, 62, 84, 106):
        pm[50:70, gx : gx + 18] = 0.88
    pm[57:63, 130:146] = 0.85  # short dash `ー` or small `っ` dip
    for gx in (152, 174, 196, 218):
        pm[50:70, gx : gx + 18] = 0.88

    poly = np.array([[38, 48], [238, 48], [238, 72], [38, 72]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 320, 160, orientation_flag=0)
    assert len(parts) == 1


def test_very_short_box_less_than_2_chars_per_side_does_not_false_split():
    """Very short mixed-font box (< 1.8 * h per side) must NOT false-split."""
    pm = np.zeros((160, 200), dtype=np.float32)
    # Left: 20px tall, only 24px wide (< 1.8 * 20 = 36px)
    pm[50:70, 50:74] = 0.88
    # Gap
    pm[55:65, 74:78] = 0.25
    # Right: 10px tall, 24px wide
    pm[55:65, 78:102] = 0.86

    poly = np.array([[50, 50], [102, 50], [102, 70], [50, 70]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 200, 160, orientation_flag=0)
    assert len(parts) == 1


def test_no_valley_guardrail_prevents_slicing_solid_glyph():
    """If prob_map stays high (>= 0.85) across the transition with no valley, do not slice through it."""
    pm = np.zeros((160, 320), dtype=np.float32)
    pm[50:70, 40:120] = 0.88  # solid 20px band
    pm[55:65, 120:240] = 0.88  # directly fused 10px band with zero dip in p_max

    poly = np.array([[40, 48], [240, 48], [240, 72], [40, 72]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 320, 160, orientation_flag=0)
    assert len(parts) == 1


def test_recursive_three_tier_large_medium_small_splits_into_three():
    """Large (28px) + medium (16px) + small (8px) line splits cleanly into 3 boxes with max_depth=2."""
    pm = np.zeros((160, 420), dtype=np.float32)
    # Tier 1: 28px tall, x=[20..120] (100px >= 1.8*28 = 50.4)
    pm[40:68, 20:118] = 0.88
    pm[46:62, 118:124] = 0.25
    # Tier 2: 16px tall, x=[124..220] (96px >= 1.8*16 = 28.8)
    pm[46:62, 124:218] = 0.88
    pm[50:58, 218:224] = 0.25
    # Tier 3: 8px tall, x=[224..340] (116px >= 1.8*8 = 14.4)
    pm[50:58, 224:340] = 0.88

    poly = np.array([[20, 38], [340, 38], [340, 70], [20, 70]], dtype=np.float32)
    parts = split_mixed_fontsize_polygon(poly, pm, 420, 160, orientation_flag=0, max_depth=2)
    assert len(parts) == 3
    heights = [_box_wh(p)[1] for p in sorted(parts, key=lambda p: float(p[:, 0].min()))]
    assert heights[0] > heights[1] > heights[2]
    assert 26.0 <= heights[0] <= 32.0
    assert 15.0 <= heights[1] <= 21.0
    assert 7.0 <= heights[2] <= 12.0


def test_split_packed_multiline_composes_fontsize_split_flag():
    """split_packed_multiline_polygon composes split_mixed_fontsize_polygon behind split_fontsize_jump."""
    pm = np.zeros((160, 320), dtype=np.float32)
    pm[50:70, 40:118] = 0.88
    pm[55:65, 118:122] = 0.25
    pm[55:65, 122:240] = 0.86
    poly = np.array([[40, 48], [240, 48], [240, 72], [40, 72]], dtype=np.float32)

    parts_on = split_packed_multiline_polygon(poly, pm, 320, 160, orientation_flag=0, split_fontsize_jump=True)
    parts_off = split_packed_multiline_polygon(poly, pm, 320, 160, orientation_flag=0, split_fontsize_jump=False)
    assert len(parts_on) == 2
    assert len(parts_off) == 1


def test_tilted_horizontal_mixed_fontsize_splits_cleanly():
    """Tilted 15 deg mixed-font box still splits into 2 tight OBBs via local (u, v) rectification."""
    pm = np.zeros((240, 360), dtype=np.float32)
    pm[100:120, 60:140] = 0.88   # 20px tall left
    pm[105:115, 140:145] = 0.22  # valley
    pm[105:115, 145:265] = 0.86  # 10px tall right
    M_rot = cv2.getRotationMatrix2D((162.5, 110.0), 15.0, 1.0)
    pm_rot = cv2.warpAffine(pm, M_rot, (360, 240), flags=cv2.INTER_LINEAR)
    corners = np.array([[60, 98, 1], [265, 98, 1], [265, 122, 1], [60, 122, 1]], dtype=np.float32)
    poly_rot = (corners @ M_rot.T).astype(np.float32)
    parts = split_mixed_fontsize_polygon(poly_rot, pm_rot, 360, 240, orientation_flag=0)
    assert len(parts) == 2

