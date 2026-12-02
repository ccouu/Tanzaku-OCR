"""Focused regression tests for `src.recognition.render.heavy_appearance`."""
from __future__ import annotations

import random

import numpy as np

from src.recognition.render.heavy_appearance import HEAVY_MODES, apply_heavy_appearance


def _make_clean_strip(dark_bg: bool = False) -> tuple[np.ndarray, np.ndarray]:
    h, w = 64, 200
    bg_val = 40 if dark_bg else 225
    fg_val = 225 if dark_bg else 30
    strip = np.full((h, w, 3), bg_val, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    alpha[18:46, 20:180] = 220
    # Soft anti-aliased edge
    alpha[16:18, 20:180] = 110
    alpha[46:48, 20:180] = 110
    w_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
    strip = np.rint(strip * (1.0 - w_f) + fg_val * w_f).astype(np.uint8)
    return strip, alpha


def test_all_heavy_modes_finite_readable_and_no_input_mutation() -> None:
    for dark_bg in (False, True):
        strip, alpha = _make_clean_strip(dark_bg=dark_bg)
        snap = strip.copy()
        for mode in HEAVY_MODES:
            for extreme in (False, True):
                out, meta = apply_heavy_appearance(
                    strip,
                    alpha,
                    mode,
                    random.Random(101),
                    np.random.default_rng(101),
                    is_extreme=extreme,
                )
                assert out.dtype == np.uint8 and out.shape == strip.shape
                assert np.array_equal(strip, snap), f"Input mutated by {mode}"
                assert meta["post_contrast_luma"] >= 9.0, f"Unreadable contrast {meta} for {mode}"
                assert meta["fallback_clean"] is False


def test_heavy_low_contrast_reduces_contrast_into_bounded_range() -> None:
    strip, alpha = _make_clean_strip(dark_bg=False)
    out, meta = apply_heavy_appearance(
        strip, alpha, "heavy_low_contrast", random.Random(42), np.random.default_rng(42), is_extreme=False
    )
    assert 15.0 <= meta["post_contrast_luma"] <= 65.0
    assert not np.array_equal(out, strip)
