"""Unit tests for src/data/overlap_mask.py."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.overlap_mask import (
    convex_quad_intersection_area,
    polygon_to_expanded_obb,
    warp_and_apply_neighbor_contour_mask,
)


def test_neighbor_contour_hard_mask_fills_only_intruding_neighbor() -> None:
    # Paper background RGB=(220, 210, 200), self text block in center, dark red neighbor intruding at bottom-right
    arr = np.full((120, 240, 3), [220, 210, 200], dtype=np.uint8)
    arr[42:62, 50:190] = [20, 20, 20]  # self text
    arr[67:85, 130:210] = [180, 10, 10]  # intruding neighbor text strictly inside nb_poly
    img = Image.fromarray(arr)

    self_poly = np.array([[40, 38], [200, 38], [200, 64], [40, 64]], dtype=np.float64)
    nb_poly = np.array([[125, 65], [215, 65], [215, 90], [125, 90]], dtype=np.float64)
    self_obb = polygon_to_expanded_obb(self_poly, 240, 120, margin=1.25)
    nb_obb = polygon_to_expanded_obb(nb_poly, 240, 120, margin=1.06)

    assert convex_quad_intersection_area(self_obb, nb_obb) > 0.0

    out_im, masked_frac, was_masked = warp_and_apply_neighbor_contour_mask(
        img, self_obb, self_poly, [nb_poly], ori_flag=0, min_masked_frac=0.005
    )
    assert was_masked is True
    assert masked_frac > 0.01
    assert out_im.height == 64

    out_arr = np.array(out_im)
    # Red neighbor intrusion should be replaced by paper mean ~(220, 210, 200)
    red_pixels = (out_arr[:, :, 0] > 150) & (out_arr[:, :, 1] < 60)
    assert int(red_pixels.sum()) == 0
    # Self dark text in center must remain intact
    dark_pixels = out_arr.mean(axis=2) < 50
    assert int(dark_pixels.sum()) > 100


def test_no_overlap_leaves_crop_unchanged() -> None:
    arr = np.full((120, 240, 3), [200, 200, 200], dtype=np.uint8)
    img = Image.fromarray(arr)
    self_poly = np.array([[20, 20], [120, 20], [120, 50], [20, 50]], dtype=np.float64)
    self_obb = polygon_to_expanded_obb(self_poly, 240, 120, margin=1.06)
    out_im, masked_frac, was_masked = warp_and_apply_neighbor_contour_mask(
        img, self_obb, self_poly, [], ori_flag=0
    )
    assert was_masked is False
    assert masked_frac == 0.0
    assert out_im.height == 64
