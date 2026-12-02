"""Focused regression tests for `src.recognition.clahe_preprocess`."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.recognition.clahe_preprocess import (
    CLAHE_ARMS,
    apply_clahe_pil,
    apply_clahe_rgb_array,
    roundtrip_colorspace_quantization_probe,
)


def _make_synthetic_rgb(h: int = 64, w: int = 180) -> np.ndarray:
    rng = np.random.default_rng(12345)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    # Add low-contrast text-like dark band
    arr[18:46, 20:150, :] = (arr[18:46, 20:150, :] // 2 + 40).astype(np.uint8)
    return arr


def test_rgb_noop_exact_identity_and_no_mutation() -> None:
    arr = _make_synthetic_rgb()
    snap = arr.copy()
    out = apply_clahe_rgb_array(arr, "rgb_noop")
    assert np.array_equal(out, snap)
    assert np.array_equal(arr, snap)
    im = Image.fromarray(arr, mode="RGB")
    out_im = apply_clahe_pil(im, "rgb_noop")
    assert np.array_equal(np.asarray(out_im), snap)


def test_chroma_unchanged_in_working_space_and_deterministic() -> None:
    arr = _make_synthetic_rgb()
    snap = arr.copy()
    for arm in ("lab_l_1p5", "lab_l_2p0", "ycrcb_y_1p5", "ycrcb_y_2p0"):
        out1, chroma_ok1 = apply_clahe_rgb_array(arr, arm, return_working_chroma_check=True)
        out2, chroma_ok2 = apply_clahe_rgb_array(arr, arm, return_working_chroma_check=True)
        assert chroma_ok1 and chroma_ok2, f"Chroma mutated in working space for {arm}"
        assert out1.dtype == np.uint8 and out1.shape == arr.shape
        assert np.array_equal(out1, out2), f"Non-deterministic output for {arm}"
        assert np.array_equal(arr, snap), f"Input array mutated by {arm}"
        assert not np.array_equal(out1, snap), f"CLAHE had no effect for {arm}"


def test_valid_roi_preserves_right_padding_exactly() -> None:
    arr = _make_synthetic_rgb(64, 256)
    # Fill synthetic right padding [140..256] with constant gray 127
    arr[:, 140:, :] = 127
    im = Image.fromarray(arr, mode="RGB")
    for arm in ("lab_l_1p5", "ycrcb_y_2p0"):
        out_im = apply_clahe_pil(im, arm, valid_width=140)
        out_np = np.asarray(out_im)
        # Right padding strictly untouched
        assert np.all(out_np[:, 140:, :] == 127), f"Right padding altered by {arm}"
        # Valid ROI matches transforming ROI alone (zero padding histogram leakage!)
        roi_only = np.asarray(apply_clahe_pil(im.crop((0, 0, 140, 64)), arm))
        assert np.array_equal(out_np[:, :140, :], roi_only), f"Padding leaked into ROI histogram for {arm}"


def test_tiny_roi_does_not_crash_and_preserves_shape() -> None:
    tiny = _make_synthetic_rgb(6, 5)
    for arm in CLAHE_ARMS:
        out = apply_clahe_rgb_array(tiny, arm)
        assert out.shape == (6, 5, 3) and out.dtype == np.uint8


def test_roundtrip_quantization_probe() -> None:
    arr = _make_synthetic_rgb(64, 128)
    probe = roundtrip_colorspace_quantization_probe(arr)
    assert "LAB_roundtrip_only" in probe and "YCrCb_roundtrip_only" in probe
    assert probe["LAB_roundtrip_only"]["mean_abs_diff"] < 2.0
    assert probe["YCrCb_roundtrip_only"]["mean_abs_diff"] < 2.0
