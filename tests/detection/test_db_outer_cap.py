"""Regression tests for capped D_outer, separate outward decay, and neighbor-interior guard in DBNet targets."""
from __future__ import annotations

import numpy as np

from src.detection.db_mobilenetv3 import anisotropic_offset_polygon, build_anisotropic_db_targets


def test_large_long_box_d_outer_is_capped_at_4px() -> None:
    # 600x120 horizontal headline inside 960x960 canvas
    pts = np.array([[180.0, 200.0], [780.0, 200.0], [780.0, 320.0], [180.0, 320.0]], dtype=np.float32)
    exp = anisotropic_offset_polygon(
        pts,
        0,
        cross_scale=1.0 + 0.18 * 0.7,
        along_scale=1.0 + 0.06 * 0.7,
        max_cross_offset_px=4.0,
        max_along_offset_px=4.0,
    )
    assert exp[:, 0].min() >= 180.0 - 4.5
    assert exp[:, 0].max() <= 780.0 + 4.5
    assert exp[:, 1].min() >= 200.0 - 4.5
    assert exp[:, 1].max() <= 320.0 + 4.5

    _, _, gt_thresh, thresh_mask = build_anisotropic_db_targets(
        960,
        960,
        [{"points": pts.tolist(), "orientation_flag": 0, "ignore": False}],
    )
    # 6px outside the bottom edge (y=326) must NOT be in thresh_mask and must stay at thresh_min=0.3
    assert thresh_mask[0, 326, 480] == 0.0
    assert np.isclose(gt_thresh[0, 326, 480], 0.3, atol=1e-4)
    # 2px outside the bottom edge (y=322) should be partially decayed (~0.5)
    assert 0.35 < gt_thresh[0, 322, 480] < 0.65


def test_neighbor_interior_guard_protects_small_box_near_large_headline() -> None:
    big = [[180.0, 200.0], [780.0, 200.0], [780.0, 320.0], [180.0, 320.0]]
    # Small price box sitting only 2px below the big headline (y=322..340)
    small = [[400.0, 322.0], [480.0, 322.0], [480.0, 340.0], [400.0, 340.0]]

    _, _, gt_small_only, _ = build_anisotropic_db_targets(
        960,
        960,
        [{"points": small, "orientation_flag": 0, "ignore": False}],
    )
    _, _, gt_both, _ = build_anisotropic_db_targets(
        960,
        960,
        [
            {"points": big, "orientation_flag": 0, "ignore": False},
            {"points": small, "orientation_flag": 0, "ignore": False},
        ],
    )
    # Interior of the small box (y=324..338, x=405..475) must be bit-identical to small-only!
    np.testing.assert_allclose(gt_both[0, 324:338, 405:475], gt_small_only[0, 324:338, 405:475], atol=1e-6)
