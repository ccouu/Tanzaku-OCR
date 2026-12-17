"""Regression tests guaranteeing synthetic rendering legibility & polarity-safe variable blending."""
from __future__ import annotations

import random
import numpy as np

from src.recognition.render.calligraphic_brush import BRUSH_BUCKETS, _sample_jittered_brush_cfg
from src.recognition.render.heavy_appearance import HEAVY_MODES, apply_heavy_appearance
from src.recognition.render.renderer_v66 import _apply_appearance_and_composite


def test_light_polarity_never_washes_out_ink() -> None:
    alpha = np.zeros((64, 96), dtype=np.uint8)
    alpha[16:48, 20:76] = 255
    for seed in range(40):
        rng = random.Random(20261217 + seed)
        np_rng = np.random.default_rng(20261217 + seed)
        strip, polarity, *_ = _apply_appearance_and_composite(
            alpha, 96, 8, 112, "clean", "warm_offwhite_paper", "light_texture", False, rng, np_rng
        )
        assert polarity == "light"
        roi = strip[:, 8:104].astype(np.float32)
        fg_luma = float(roi[alpha > 200].mean())
        bg_luma = float(roi[alpha < 10].mean())
        assert bg_luma - fg_luma >= 60.0, f"Light-paper ink washed out at seed={seed}: bg={bg_luma:.1f}, fg={fg_luma:.1f}"


def test_heavy_appearance_enforces_min_30_luma_contrast() -> None:
    alpha = np.zeros((64, 128), dtype=np.uint8)
    alpha[14:50, 16:112] = 255
    base = np.full((64, 128, 3), 232, dtype=np.uint8)
    base[alpha > 200] = (28, 24, 22)
    for mode in HEAVY_MODES:
        for extreme in (False, True):
            rng = random.Random(1000 + hash((mode, extreme)) % 10000)
            np_rng = np.random.default_rng(2000 + hash((mode, extreme)) % 10000)
            out, meta = apply_heavy_appearance(base, alpha, mode, rng, np_rng, is_extreme=extreme)
            assert out.shape == base.shape and out.dtype == np.uint8
            assert meta["post_contrast_luma"] >= 30.0, f"Mode {mode} (extreme={extreme}) fell below 30/255: {meta}"


def test_fine_brush_jitter_floor_prevents_vanishing_strokes() -> None:
    base_fine_r = float(BRUSH_BUCKETS["fine"]["base_r"])
    rng = np.random.default_rng(20261217)
    for _ in range(100):
        cfg = _sample_jittered_brush_cfg("fine", rng)
        assert cfg["base_r"] >= base_fine_r * 0.95 - 1e-6
        assert cfg["kasure"] <= 0.55 + 1e-6


def test_vertical_brackets_rotate_90_cw_into_vertical_forms() -> None:
    from pathlib import Path
    from src.recognition.render.calligraphic_brush import render_calligraphic_mask

    fonts = sorted(Path("data/resources/fonts").glob("*.ttf")) + sorted(Path("data/resources/fonts").glob("*.otf"))
    assert fonts, "Expected at least one font in data/resources/fonts"
    m_h = render_calligraphic_mask("(", font_path=fonts[0], mode="approach_b", is_vertical=False, seed=42)
    m_v = render_calligraphic_mask("(", font_path=fonts[0], mode="approach_b", is_vertical=True, seed=42)
    # Horizontal '(' is taller than wide; upright vertical '︵' must be wider than tall
    assert m_h.shape[0] > m_h.shape[1], f"Expected horizontal '(' taller than wide, got {m_h.shape}"
    assert m_v.shape[1] > m_v.shape[0], f"Expected vertical '︵' wider than tall, got {m_v.shape}"
