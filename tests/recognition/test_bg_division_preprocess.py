"""Focused regression tests for `src.recognition.bg_division_preprocess`."""
from __future__ import annotations

import numpy as np
import pytest

from src.recognition.bg_division_preprocess import (
    BG_DIV_ARMS,
    _validate_odd_kernel,
    apply_bg_division_rgb_array,
)


def test_noop_exact_identity_and_no_mutation() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(64, 160, 3), dtype=np.uint8)
    snap = arr.copy()
    out = apply_bg_division_rgb_array(arr, "rgb_noop")
    assert np.array_equal(out, snap)
    assert np.array_equal(arr, snap)


def test_finite_black_input_and_constant_background_near_white() -> None:
    black = np.zeros((48, 96, 3), dtype=np.uint8)
    const_paper = np.full((48, 96, 3), 120, dtype=np.uint8)
    for arm in ("gauss_15", "gauss_21", "close_15", "close_21"):
        out_blk, _, st_blk = apply_bg_division_rgb_array(black, arm, return_diagnostics=True)
        assert out_blk.dtype == np.uint8 and out_blk.shape == black.shape
        assert np.all(out_blk == 0)
        assert st_blk["denom_low_frac"] == 1.0

        out_c, _, _ = apply_bg_division_rgb_array(const_paper, arm, return_diagnostics=True)
        # Uniform B=I=120/255 -> R = 120 / 121 ~= 0.9917 -> ~253 (close to white within epsilon, not forced 255)
        assert int(out_c.min()) >= 250 and int(out_c.max()) <= 255


def test_dark_paper_brightened_and_soft_antialiasing_preserved() -> None:
    # Dark shaded paper (100, 95, 90) with soft anti-aliased dark-gray stroke (30 -> 50 -> 70 -> 100)
    img = np.zeros((64, 128, 3), dtype=np.uint8)
    img[:, :, 0] = 100
    img[:, :, 1] = 95
    img[:, :, 2] = 90
    img[24:40, 40:44, :] = 30
    img[24:40, 44:46, :] = 55
    img[24:40, 46:48, :] = 75
    snap = img.copy()

    for arm in ("gauss_15", "close_15"):
        out, _, _ = apply_bg_division_rgb_array(img, arm, return_diagnostics=True)
        assert np.array_equal(img, snap), "Input mutated!"
        # Background brightened near white
        assert out[5, 5, 0] >= 245
        # Soft anti-aliased stroke preserves intermediate gray levels (NOT binary snapped to {0, 255})
        stroke_vals = sorted(set(out[30, 40:50, 0].tolist()))
        mid_vals = [v for v in stroke_vals if 40 < v < 230]
        assert len(mid_vals) >= 2, f"Expected soft intermediate tones, got {stroke_vals}"


def test_bright_on_dark_limitation_fixture() -> None:
    # Bright white text (240) on dark photo background (40) -> R > 1 clips to white and flags bright_on_dark_suspect
    img = np.full((64, 128, 3), 40, dtype=np.uint8)
    img[18:46, 20:108, :] = 240
    out, _, st = apply_bg_division_rgb_array(img, "gauss_21", return_diagnostics=True)
    assert st["clip_hi_frac"] > 0.10
    assert st["bright_on_dark_suspect"] is True
    assert out.dtype == np.uint8 and out.shape == img.shape


def test_kernel_odd_validation() -> None:
    with pytest.raises(ValueError):
        _validate_odd_kernel(14)
    with pytest.raises(ValueError):
        _validate_odd_kernel(1)
    assert _validate_odd_kernel(15) == 15
