"""Focused regression tests for `src.recognition.render.stressor_bench`."""
from __future__ import annotations

import pathlib
import random

import numpy as np

from src.recognition.render.renderer_v65 import load_font_cmap
from src.recognition.render.stressor_bench import (
    STRESSOR_NAMES,
    apply_stressors_to_base,
    render_base_glyph_mask,
)

TEST_FONT = r"C:\Windows\Fonts\meiryo.ttc"


def _make_base() -> np.ndarray:
    cmap = load_font_cmap(TEST_FONT, list("特製ラーメン880円"))
    alpha, _ = render_base_glyph_mask("特製ラーメン880円", TEST_FONT, cmap, 0, random.Random(42))
    return alpha


def test_all_eight_stressors_deterministic_and_no_input_mutation() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    base = _make_base()
    snap = base.copy()
    for st in STRESSOR_NAMES:
        im1, m1 = apply_stressors_to_base(base, [st], "medium", TEST_FONT, seed=999)
        im2, m2 = apply_stressors_to_base(base, [st], "medium", TEST_FONT, seed=999)
        assert np.array_equal(base, snap), f"Base mutated by {st}"
        assert im1.height == 64 and im1.mode == "RGB"
        assert np.array_equal(np.asarray(im1), np.asarray(im2)), f"Non-deterministic {st}"
        assert m1["valid_width"] == m2["valid_width"]


def test_rotation_containment_and_angle_recorded() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    base = _make_base()
    im, m = apply_stressors_to_base(base, ["rotation"], "severe", TEST_FONT, seed=123)
    ang = abs(m["details"]["rotation"]["angle_deg"])
    assert 9.0 <= ang <= 10.0
    assert im.height == 64


def test_thin_strokes_preserves_glyph_and_reduces_mass() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    base = _make_base()
    _, m = apply_stressors_to_base(base, ["thin_strokes"], "medium", TEST_FONT, seed=45)
    assert 0.30 <= m["retained_alpha_vs_base"] < 0.95


def test_severe_erosion_flags_unreadable_extreme_when_destroyed() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    # Tiny 1px stroke synthetic mask destroyed by severe radius 2.0 erosion
    tiny = np.zeros((64, 128), dtype=np.uint8)
    tiny[30:32, 20:100] = 220
    _, m = apply_stressors_to_base(tiny, ["severe_erosion"], "severe", TEST_FONT, seed=7)
    assert m["is_unreadable_extreme"] is True
    assert m["details"]["severe_erosion"]["remaining_fg_px"] == 0


def test_low_res_upsample_records_exact_source_height() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    base = _make_base()
    for sev, exp_h in (("mild", 16), ("medium", 12), ("severe", 8)):
        im, m = apply_stressors_to_base(base, ["low_res_upsample"], sev, TEST_FONT, seed=11)
        assert m["details"]["low_res_upsample"]["source_height_px"] == exp_h
        assert im.height == 64


def test_border_sliver_exact_2_or_3px_and_target_preserved() -> None:
    if not pathlib.Path(TEST_FONT).is_file():
        return
    base = _make_base()
    for sev, exp_p in (("mild", 2), ("severe", 3)):
        _, m = apply_stressors_to_base(base, ["border_sliver"], sev, TEST_FONT, seed=21)
        assert m["details"]["border_sliver"]["requested_penetration_px"] == exp_p
        assert m["details"]["border_sliver"]["actual_penetration_px"] <= exp_p
        assert m["retained_alpha_vs_base"] == 1.0


def test_unified_renderer_stressor_list_integration(tmp_path):
    from pathlib import Path
    from src.recognition.render.unified_renderer import RendererConfig, render_specs

    train_fonts = Path("outputs/recognition/training_runs/l2_magazine_heavy_synth40_replay50_real10_full10/payload/fonts/train")
    if not train_fonts.is_dir():
        return
    specs = [
        {"record_id": "sg_rot_h", "original_text": "焼き鳥880円", "orientation_flag": 0, "stressor_list": ["rotation"], "stressor_severity": "medium", "render_seed": 101},
        {"record_id": "sg_lc_v", "original_text": "特製味噌", "orientation_flag": 1, "stressor_list": ["low_contrast"], "stressor_severity": "mild", "render_seed": 102},
        {"record_id": "sg_comb", "original_text": "ビール550円", "orientation_flag": 0, "stressor_list": ["rotation", "low_contrast", "border_sliver"], "stressor_severity": "mild", "render_seed": 103},
    ]
    out_dir = tmp_path / "imgs"
    recs, _ = render_specs(
        specs,
        fonts_dir=train_fonts,
        out_images_dir=out_dir,
        rel_prefix="imgs",
        config=RendererConfig(recipe_version="stressor_guided_v1"),
        workers=1,
    )
    assert len(recs) == 3
    for r in recs:
        p = tmp_path / r["image_rel"]
        assert p.is_file()
        assert r["physical_height"] == 64
        assert r["physical_width"] == r["bucket"]
        assert r["valid_width"] <= r["bucket"]


def test_unified_renderer_textured_and_border_ink_blanks(tmp_path):
    from pathlib import Path
    from src.recognition.render.unified_renderer import RendererConfig, render_specs

    train_fonts = Path("outputs/recognition/training_runs/l2_magazine_heavy_synth40_replay50_real10_full10/payload/fonts/train")
    if not train_fonts.is_dir():
        return
    specs = [
        {"record_id": "blk_tex_h", "original_text": "", "orientation_flag": 0, "is_negative": True, "blank_mode": "textured", "stream": "textured_blank_neg", "render_seed": 201},
        {"record_id": "blk_tex_v", "original_text": "", "orientation_flag": 1, "is_negative": True, "blank_mode": "textured", "stream": "textured_blank_neg", "render_seed": 202},
        {"record_id": "blk_b2_h", "original_text": "", "orientation_flag": 0, "is_negative": True, "blank_mode": "textured_border_ink_2_3px", "border_sliver_px": 2, "stream": "border_ink_blank_neg", "render_seed": 203},
        {"record_id": "blk_b3_v", "original_text": "", "orientation_flag": 1, "is_negative": True, "blank_mode": "textured_border_ink_2_3px", "border_sliver_px": 3, "stream": "border_ink_blank_neg", "render_seed": 204},
    ]
    recs, _ = render_specs(
        specs,
        fonts_dir=train_fonts,
        out_images_dir=tmp_path / "imgs",
        rel_prefix="imgs",
        config=RendererConfig(recipe_version="textured_blank_border_v1"),
        workers=1,
    )
    assert len(recs) == 4
    for r in recs[:2]:
        assert r["is_negative"] is True and r["kl_mask"] is False and r["canonical_text"] == ""
        assert r["negative_verification_source"] == "procedural_textured_blank"
        assert r["blank_meta"]["border_intrusion_px"] == 0
    for r, exp_px in zip(recs[2:], (2, 3)):
        assert r["is_negative"] is True and r["kl_mask"] is False and r["canonical_text"] == ""
        assert r["negative_verification_source"] == "user_override_border_ink_2_3px_only"
        assert r["blank_meta"]["border_intrusion_px"] == exp_px
        assert r["blank_meta"]["interior_ink_pixels"] == 0


def test_per_crop_standardization_and_menu_glare():
    import random
    import numpy as np
    import torch
    from src.recognition.render.heavy_appearance import apply_heavy_appearance
    from src.recognition.trainer_v2 import normalize_crop_tensor

    # Pure white blank crop must not blow up (clamp min=1e-3)
    blank = torch.ones(3, 64, 128, dtype=torch.float32)
    nb = normalize_crop_tensor(blank, "per_crop_std")
    assert torch.isfinite(nb).all()
    assert float(nb.abs().max()) == 0.0

    # Normal crop standardizes to ~0 mean and ~1 std per channel across (H, W)
    x = torch.rand(3, 64, 128, dtype=torch.float32) * 0.4 + 0.3
    nx = normalize_crop_tensor(x, "per_crop_std")
    assert float(nx.mean(dim=(-2, -1)).abs().max()) < 1e-5
    assert float((nx.std(dim=(-2, -1), unbiased=False) - 1.0).abs().max()) < 1e-4

    # Targeted heavy_menu_glare augmentation produces finite uint8 RGB with legibility floor
    strip = np.full((64, 160, 3), 235, dtype=np.uint8)
    alpha = np.zeros((64, 160), dtype=np.uint8)
    alpha[16:48, 20:140] = 240
    strip[alpha > 128] = 28
    out, meta = apply_heavy_appearance(strip, alpha, "heavy_menu_glare", random.Random(7), np.random.default_rng(7))
    assert out.shape == strip.shape and out.dtype == np.uint8
    assert meta["mode"] == "heavy_menu_glare" and meta["post_contrast_luma"] >= 9.0


def test_per_crop_std_floor_and_valid_width_invariance():
    import torch
    from src.recognition.trainer_v2 import normalize_crop_tensor

    # Identical 100px content with different right-padding (128 vs 256 vs 512) must normalize identically on :100 when valid_width=100
    content = torch.rand(3, 64, 100, dtype=torch.float32) * 0.5 + 0.2
    pads = [torch.cat([content, content[:, :, -1:].expand(-1, -1, b - 100)], dim=2) for b in (128, 256, 512)]
    norms = [normalize_crop_tensor(p, "per_crop_std", std_floor=0.05, valid_width=100)[:, :, :100] for p in pads]
    assert float((norms[0] - norms[1]).abs().max()) < 1e-6
    assert float((norms[0] - norms[2]).abs().max()) < 1e-6

    # Low-variance real blank texture (std ~ 0.015): floor=0.001 amplifies ~66x, floor=0.05 attenuates ~3.3x, floor=0.08 attenuates ~5.3x
    g = torch.Generator().manual_seed(42)
    low_var = 0.8 + torch.randn(3, 64, 128, generator=g) * 0.015
    n_001 = normalize_crop_tensor(low_var, "per_crop_std", std_floor=0.001, valid_width=128)
    n_05 = normalize_crop_tensor(low_var, "per_crop_std", std_floor=0.05, valid_width=128)
    n_08 = normalize_crop_tensor(low_var, "per_crop_std", std_floor=0.08, valid_width=128)
    assert float(n_001.std()) > 0.95
    assert float(n_08.std()) < 0.25
    assert float(n_08.std()) < float(n_05.std()) < 0.35




