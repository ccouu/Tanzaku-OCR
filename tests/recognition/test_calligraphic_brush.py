"""Regression tests for `src.recognition.render.calligraphic_brush` and its integration
into `src.recognition.render.unified_renderer`."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.recognition.render.calligraphic_brush import (
    BRUSH_BUCKET_NAMES,
    apply_menu_distractors_and_blur,
    render_calligraphic_mask,
)
from src.recognition.render.unified_renderer import RendererConfig, render_specs

REPO_ROOT = Path(__file__).resolve().parents[2]
FONTS_DIR = REPO_ROOT / "data/resources/fonts"
SAMPLE_FONT = FONTS_DIR / "KleeOne-SemiBold.ttf"


@pytest.mark.parametrize("mode", ["approach_a", "approach_b"])
@pytest.mark.parametrize("bucket", BRUSH_BUCKET_NAMES)
@pytest.mark.parametrize("is_vertical", [False, True])
def test_calligraphic_mask_renders_nonempty(mode: str, bucket: str, is_vertical: bool) -> None:
    mask = render_calligraphic_mask(
        "煮馬真",
        font_path=SAMPLE_FONT,
        mode=mode,
        brush_bucket=bucket,
        is_vertical=is_vertical,
        seed=123,
        glyph_size=64,
    )
    assert mask.dtype == np.uint8
    assert mask.ndim == 2
    assert mask.shape[0] >= 32 and mask.shape[1] >= 32
    assert int((mask > 64).sum()) > 100
    if is_vertical:
        assert mask.shape[0] > mask.shape[1]
    else:
        assert mask.shape[1] > mask.shape[0]


@pytest.mark.parametrize("mode", ["approach_a", "approach_b"])
def test_no_inter_character_linking_stroke(mode: str) -> None:
    """Verify tails extend along their own tangent but NEVER draw a linking stroke into the next char's head."""
    mask = render_calligraphic_mask(
        "一二",
        font_path=SAMPLE_FONT,
        mode=mode,
        brush_bucket="medium",
        is_vertical=False,
        seed=42,
        glyph_size=72,
        slope_deg=0.0,
        var_len_prob=0.0,
        min_gap_px=26,
        max_gap_px=27,
    )
    # With a 26px ink-bbox gap and zero inter-char link, there must be a clean blank vertical column between chars
    col_has_ink = (mask > 32).any(axis=0)
    mid_slice = col_has_ink[len(col_has_ink) // 4 : (3 * len(col_has_ink)) // 4]
    assert not mid_slice.all(), f"Unexpected inter-character linking stroke found in mode={mode}"


def test_menu_distractors_and_blur_preserves_shape() -> None:
    base = np.full((64, 192, 3), 240, dtype=np.uint8)
    base[16:48, 24:168] = 30
    out = apply_menu_distractors_and_blur(base, is_vertical=False, rng=np.random.default_rng(7))
    assert out.shape == base.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, base)


def test_unified_renderer_calligraphic_end_to_end(tmp_path: Path) -> None:
    specs = [
        {
            "record_id": "calli_a_h",
            "original_text": "真鱈白子",
            "orientation_flag": 0,
            "calligraphic_mode": "approach_a",
            "brush_bucket": "extra_thick",
            "apply_menu_distractors": True,
        },
        {
            "record_id": "calli_b_v",
            "original_text": "特選ヒラマサ",
            "orientation_flag": 1,
            "calligraphic_mode": "approach_b",
            "brush_bucket": "medium",
            "apply_menu_distractors": True,
        },
        {
            "record_id": "calli_auto_clean",
            "original_text": "馬刺し",
            "orientation_flag": 0,
            "calligraphic_mode": "auto",
            "brush_bucket": "auto",
            "apply_menu_distractors": False,
        },
    ]
    out_img_dir = tmp_path / "imgs"
    manifest_p = tmp_path / "manifest.jsonl"
    cfg = RendererConfig(reuse_cached=True)

    records, audit = render_specs(
        specs,
        fonts_dir=FONTS_DIR,
        vocab_chars=list("真鱈白子特選ヒラマサ馬刺し"),
        out_images_dir=out_img_dir,
        manifest_out_path=manifest_p,
        rel_prefix="imgs",
        config=cfg,
        workers=1,
    )
    assert len(records) == 3
    assert audit["positive_count"] == 3
    for rec in records:
        p = tmp_path / rec["image_rel"]
        assert p.is_file()
        assert p.with_suffix(p.suffix + ".sha256").is_file()
        with Image.open(p) as im:
            assert im.size == (rec["bucket"], 64)
            assert im.mode == "RGB"

    # Re-run with reuse_cached=True to confirm cache-key + SHA-256 receipt verification passes
    records2, _ = render_specs(
        specs,
        fonts_dir=FONTS_DIR,
        vocab_chars=list("真鱈白子特選ヒラマサ馬刺し"),
        out_images_dir=out_img_dir,
        manifest_out_path=manifest_p,
        rel_prefix="imgs",
        config=cfg,
        workers=1,
    )
    assert [r["image_sha256"] for r in records] == [r["image_sha256"] for r in records2]
