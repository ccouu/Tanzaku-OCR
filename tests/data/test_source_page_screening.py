"""Offline unit tests for rotation-aware source-page screening, lossless orientation
normalization, YOLO re-detection integration, and original-SHA selection continuity.

Zero internet, zero GPU, zero paid VLM calls; reuses `YoloMenuQualityEvaluator` via
its injected `detector_fn` interface.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from archive.yolo_legacy.scripts.data.normalize_and_redetect_sources import (
    load_source_records_from_manifest,
    main as cli_main,
)
from src.data.crop_canvas import build_vlm_prompt
from src.data.menu_selection_review import (
    MANIFEST_SCHEMA_VERSION,
    filter_records_by_selection_manifest,
)
from archive.yolo_legacy.src.data.yolo_redetection import run_orientation_normalization_and_redetection
from src.data.source_page_screening import (
    DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    NORMALIZATION_SCHEMA_VERSION,
    SCREENING_SCHEMA_VERSION,
    apply_cw_rotation_pil,
    build_page_screening_prompt,
    map_oriented_to_source_points,
    map_source_to_oriented_points,
    normalize_source_image,
    parse_page_screening_record,
    rotation_affine_matrices,
)
from archive.yolo_legacy.src.data.tabelog_quality import YoloMenuQualityEvaluator, sha256_file


def _make_asymmetric_canvas(width: int = 240, height: int = 160) -> Image.Image:
    """Create a synthetic asymmetric RGB image with distinct corner markers and an asymmetric 'F' glyph."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Four unique corner squares so any 90/180/270 rotation is unambiguously identifiable
    draw.rectangle([4, 4, 24, 24], fill=(220, 20, 20))        # TL = red
    draw.rectangle([width - 24, 4, width - 4, 24], fill=(20, 180, 20))  # TR = green
    draw.rectangle([width - 24, height - 24, width - 4, height - 4], fill=(20, 20, 220))  # BR = blue
    draw.rectangle([4, height - 24, 24, height - 4], fill=(230, 180, 10))  # BL = yellow
    # Asymmetric dark 'F' near center
    draw.rectangle([90, 40, 104, 120], fill=(10, 10, 10))
    draw.rectangle([90, 40, 145, 54], fill=(10, 10, 10))
    draw.rectangle([90, 72, 130, 86], fill=(10, 10, 10))
    return img


def _make_screening_rec(
    source_id: str,
    source_sha256: str,
    *,
    page_decision: str = "MENU",
    rotation_state: str = "assessed",
    rotation_correction_cw_degrees: Any = 0,
    rotation_confidence: Any = 0.96,
    residual_distortion_after_rotation: bool = False,
    prompt_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCREENING_SCHEMA_VERSION,
        "source_id": source_id,
        "source_sha256": source_sha256,
        "page_decision": page_decision,
        "decision_reason": "synthetic_test_decision",
        "rotation_state": rotation_state,
        "rotation_correction_cw_degrees": rotation_correction_cw_degrees,
        "rotation_confidence": rotation_confidence,
        "rotation_reason": "synthetic_test_orientation",
        "residual_distortion_after_rotation": residual_distortion_after_rotation,
        "prompt_sha256": prompt_sha256 or build_page_screening_prompt()["prompt_sha256"],
    }


def _pixel_bar_detector(rgb_image: Image.Image) -> list[dict[str, Any]]:
    """Pixel-observing mock detector: finds dark ink bounding box in the image passed to it
    and labels it `dish_horizontal` if wide (w >= h) or `dish_vertical` if tall (h > w).
    """
    arr = np.asarray(rgb_image.convert("RGB"))
    # Ink pixels are dark (sum < 180)
    mask = arr.sum(axis=2) < 180
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    w = x1 - x0
    h = y1 - y0
    label = "dish_vertical" if h > w else "dish_horizontal"
    return [
        {
            "id": "det_000",
            "label": label,
            "confidence": 0.95,
            "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        }
    ]


# ---------------------------------------------------------------------------
# 1. Exact CW 0/90/180/270 Pixel & Invertible Coordinate Transform Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cw_deg", [0, 90, 180, 270])
def test_asymmetric_rotation_and_inverse_coordinate_transform(cw_deg: int) -> None:
    src = _make_asymmetric_canvas(240, 160)
    rot = apply_cw_rotation_pil(src, cw_deg)
    info = rotation_affine_matrices(240, 160, cw_deg)

    # Matrix product forward @ inverse == identity
    fwd = np.asarray(info["forward_matrix_3x3"], dtype=float)
    inv = np.asarray(info["inverse_matrix_3x3"], dtype=float)
    assert np.allclose(fwd @ inv, np.eye(3), atol=1e-9)
    assert list(rot.size) == info["oriented_size"]

    # Check pixel-center mapping of all 4 unique colored corners directly against rotated pixels
    sample_pixels = [
        (14, 14, (220, 20, 20)),       # TL red
        (226, 14, (20, 180, 20)),      # TR green
        (226, 146, (20, 20, 220)),     # BR blue
        (14, 146, (230, 180, 10)),     # BL yellow
        (96, 80, (10, 10, 10)),        # F stem dark
    ]
    src_centers = [[x + 0.5, y + 0.5] for x, y, _ in sample_pixels]
    mapped = map_source_to_oriented_points(src_centers, 240, 160, cw_deg)
    roundtrip = map_oriented_to_source_points(mapped, 240, 160, cw_deg)
    assert np.allclose(roundtrip, src_centers, atol=1e-4)

    rot_arr = np.asarray(rot)
    for (mx, my), (_, _, expected_rgb) in zip(mapped, sample_pixels):
        px = int(math.floor(mx))
        py = int(math.floor(my))
        assert tuple(int(v) for v in rot_arr[py, px]) == expected_rgb


# ---------------------------------------------------------------------------
# 2. Native Vertical (`flag1`) Gets Exactly ONE Downstream CCW Rotation
# ---------------------------------------------------------------------------


def test_native_vertical_stays_flag1_with_single_ccw_step(tmp_path: Path) -> None:
    # Upright menu photo with a genuine native vertical column (tall bar: 44w x 220h).
    # Top of column has a distinct red accent bar inside the ink region so we can verify
    # that `crops_display` stays upright (red at TOP) while `crops_ctc` rotates CCW ONCE (red at LEFT).
    img = Image.new("RGB", (320, 360), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Dark vertical column
    draw.rectangle([130, 60, 174, 280], fill=(15, 15, 15))
    # Distinct crimson marker near TOP of the vertical column (y=68..88)
    draw.rectangle([136, 68, 168, 88], fill=(160, 5, 5))

    src_path = tmp_path / "native_vert.png"
    img.save(src_path, format="PNG")
    src_sha = sha256_file(src_path)

    evaluator = YoloMenuQualityEvaluator(detector_fn=_pixel_bar_detector)
    out_dir = tmp_path / "out_vert"
    mf = run_orientation_normalization_and_redetection(
        source_records=[{"source_id": "vert_001", "source_path": str(src_path), "source_sha256": src_sha}],
        screening_records=[_make_screening_rec("vert_001", src_sha, rotation_correction_cw_degrees=0)],
        evaluator=evaluator,
        output_dir=out_dir,
    )

    assert mf["counts"]["approved_redetected"] == 1
    assert mf["counts"]["vertical_crops_total"] == 1
    assert mf["counts"]["horizontal_crops_total"] == 0

    crops_mf = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))
    crop = crops_mf["crops"][0]
    assert crop["detector_class"] == "dish_vertical"
    assert crop["orientation_flag"] == 1
    assert crop["is_vertical"] is True

    # Verify crops_display is upright vertical column (height > width, red marker near TOP)
    with Image.open(out_dir / crop["display_crop"]) as disp:
        assert disp.height > disp.width
        disp_arr = np.asarray(disp)
        red_mask = (disp_arr[:, :, 0] > 120) & (disp_arr[:, :, 1] < 40) & (disp_arr[:, :, 2] < 40)
        rys, _ = np.where(red_mask)
        assert len(rys) > 0
        assert rys.mean() < disp.height * 0.35, "Expected red top-of-column marker near TOP in crops_display"

    # Verify crops_ctc has exactly ONE CCW 90-deg rotation (horizontal H64 strip, red marker near LEFT)
    with Image.open(out_dir / crop["ctc_crop"]) as ctc:
        assert ctc.height == 64
        assert ctc.width >= 128
        ctc_arr = np.asarray(ctc)
        red_mask = (ctc_arr[:, :, 0] > 120) & (ctc_arr[:, :, 1] < 40) & (ctc_arr[:, :, 2] < 40)
        _, rxs = np.where(red_mask)
        assert len(rxs) > 0
        assert rxs.mean() < crop["valid_width"] * 0.35, "Expected red top-of-column marker at LEFT after single CCW"


# ---------------------------------------------------------------------------
# 3. Sideways Horizontal Menu Becomes `flag0` After Re-Detection (Not Label Swap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cw_fix", [90, 270])
def test_sideways_horizontal_becomes_flag0_after_redetection(tmp_path: Path, cw_fix: int) -> None:
    # Build an upright horizontal menu bar (220w x 44h), then rotate it sideways into a raw photo
    upright = Image.new("RGB", (340, 240), (255, 255, 255))
    draw = ImageDraw.Draw(upright)
    draw.rectangle([60, 98, 280, 142], fill=(15, 15, 15))
    # Rotate by inverse of cw_fix so that applying cw_fix restores upright horizontal orientation
    raw_sideways = apply_cw_rotation_pil(upright, (360 - cw_fix) % 360)

    # Confirm that BEFORE correction, the pixel-observing detector sees a tall vertical bar (flag1)!
    raw_dets_before = _pixel_bar_detector(raw_sideways)
    assert len(raw_dets_before) == 1
    assert raw_dets_before[0]["label"] == "dish_vertical"

    src_path = tmp_path / f"sideways_{cw_fix}.png"
    raw_sideways.save(src_path, format="PNG")
    src_sha = sha256_file(src_path)

    observed_sizes: list[tuple[int, int]] = []

    def tracking_detector(rgb_im: Image.Image) -> list[dict[str, Any]]:
        observed_sizes.append(rgb_im.size)
        return _pixel_bar_detector(rgb_im)

    evaluator = YoloMenuQualityEvaluator(detector_fn=tracking_detector)
    out_dir = tmp_path / f"out_sideways_{cw_fix}"
    mf = run_orientation_normalization_and_redetection(
        source_records=[
            {
                "source_id": f"side_{cw_fix}",
                "source_path": str(src_path),
                "source_sha256": src_sha,
                "first_round_detections": raw_dets_before,
            }
        ],
        screening_records=[_make_screening_rec(f"side_{cw_fix}", src_sha, rotation_correction_cw_degrees=cw_fix)],
        evaluator=evaluator,
        output_dir=out_dir,
    )

    # Detector MUST have observed the corrected upright dimensions (340 x 240), not raw (240 x 340)
    assert observed_sizes == [(340, 240)]
    assert mf["counts"]["rotated_nonzero"] == 1
    assert mf["counts"]["horizontal_crops_total"] == 1
    assert mf["counts"]["vertical_crops_total"] == 0

    crops_mf = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))
    crop = crops_mf["crops"][0]
    assert crop["detector_class"] == "dish_horizontal"
    assert crop["orientation_flag"] == 0
    assert crop["is_vertical"] is False
    assert crop["rotation_correction_cw_degrees"] == cw_fix
    # Provisional first-round detections preserved in orientation_manifest
    assert mf["sources"][0]["first_round_provisional_preserved"] is True
    assert mf["sources"][0]["first_round_detections_provisional"][0]["label"] == "dish_vertical"
    # Original source file untouched
    assert sha256_file(src_path) == src_sha


# ---------------------------------------------------------------------------
# 4. EXIF Orientation 6 & 8 + VLM Correction Without Double Application
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exif_ori,vlm_cw", [(6, 0), (6, 90), (8, 0), (8, 270)])
def test_exif_6_and_8_plus_vlm_correction_no_double_rotation(
    tmp_path: Path, exif_ori: int, vlm_cw: int
) -> None:
    # Desired EXIF-transposed pixels = asymmetric canvas (240x160)
    exif_upright_target = _make_asymmetric_canvas(240, 160)
    # Encode raw JPEG pixels BEFORE EXIF transpose:
    # EXIF 6 means viewer rotates raw pixels 90 CW (ROTATE_270) to get upright -> raw = upright rotated 270 CW (ROTATE_90)
    # EXIF 8 means viewer rotates raw pixels 270 CW (ROTATE_90) to get upright -> raw = upright rotated 90 CW (ROTATE_270)
    raw_pixels = (
        apply_cw_rotation_pil(exif_upright_target, 270)
        if exif_ori == 6
        else apply_cw_rotation_pil(exif_upright_target, 90)
    )
    exif = Image.Exif()
    exif[274] = exif_ori
    src_path = tmp_path / f"exif_{exif_ori}_vlm_{vlm_cw}.jpg"
    raw_pixels.save(src_path, format="JPEG", quality=98, subsampling=0, exif=exif.tobytes())
    src_sha = sha256_file(src_path)

    derived_path = tmp_path / f"derived_{exif_ori}_{vlm_cw}.png"
    norm = normalize_source_image(
        src_path,
        derived_path,
        expected_source_sha256=src_sha,
        cw_degrees=vlm_cw,
        source_id=f"exif_{exif_ori}",
    )

    assert norm["exif_orientation"] == exif_ori
    assert norm["exif_transposed"] is True
    assert norm["exif_upright_width"] == 240
    assert norm["exif_upright_height"] == 160
    assert norm["derived_exif_stripped"] is True

    # Derived PNG must have NO EXIF orientation tag and match exact single-application target orientation
    with Image.open(derived_path) as out_im:
        out_exif = out_im.getexif()
        assert 274 not in out_exif
        expected_im = apply_cw_rotation_pil(exif_upright_target, vlm_cw)
        assert out_im.size == expected_im.size
        # Check TL red marker landed at the exact expected quadrant (allowing tiny JPEG compression delta)
        mapped_red = map_source_to_oriented_points([[14.5, 14.5]], 240, 160, vlm_cw)[0]
        px, py = int(mapped_red[0]), int(mapped_red[1])
        r, g, b = out_im.convert("RGB").getpixel((px, py))
        assert r > 180 and g < 60 and b < 60, f"Red marker misplaced at ({px},{py}): {(r,g,b)}"


# ---------------------------------------------------------------------------
# 5. Unknown / Low-Confidence / Mixed -> REVIEW (Zero Crops) & Legacy Fail-Closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rotation_state": "unknown", "rotation_correction_cw_degrees": None, "rotation_confidence": None},
        {"rotation_state": "ambiguous_mixed", "rotation_correction_cw_degrees": None, "rotation_confidence": None},
        {"rotation_state": "assessed", "rotation_correction_cw_degrees": 90, "rotation_confidence": 0.89},
        {"page_decision": "REVIEW", "rotation_state": "assessed", "rotation_correction_cw_degrees": 0, "rotation_confidence": 0.99},
    ],
)
def test_unknown_low_conf_mixed_routes_to_review_no_eligible_crops(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    img = _make_asymmetric_canvas(300, 200)
    src_path = tmp_path / "ambig.png"
    img.save(src_path, format="PNG")
    src_sha = sha256_file(src_path)

    detector_called = False

    def fail_if_called(_im: Image.Image) -> list[dict[str, Any]]:
        nonlocal detector_called
        detector_called = True
        return []

    evaluator = YoloMenuQualityEvaluator(detector_fn=fail_if_called)
    out_dir = tmp_path / "out_review"
    mf = run_orientation_normalization_and_redetection(
        source_records=[{"source_id": "ambig_001", "source_path": str(src_path), "source_sha256": src_sha}],
        screening_records=[_make_screening_rec("ambig_001", src_sha, **kwargs)],
        evaluator=evaluator,
        output_dir=out_dir,
    )

    assert detector_called is False
    assert mf["counts"]["routed_to_review"] == 1
    assert mf["counts"]["approved_redetected"] == 0
    assert mf["counts"]["eligible_crops_total"] == 0
    assert not (out_dir / "oriented_sources/ambig_001.png").exists()


def test_historical_screening_record_missing_rotation_fails_closed() -> None:
    legacy = {
        "source_id": "old_001",
        "source_sha256": "a" * 64,
        "page_decision": "MENU",
        "decision_reason": "legacy_screening_without_rotation",
    }
    with pytest.raises(ValueError, match="explicit rotation re-screen required"):
        parse_page_screening_record(legacy)


# ---------------------------------------------------------------------------
# 6. Strict Validation: Bad Angles/Types, Hash Mismatch, Duplicates, Repeated Norm, NON_MENU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_angle", [True, False, "90", "0", 90.0, 0.0, 45, -90, 360, None])
def test_rejects_malformed_rotation_angles(bad_angle: Any) -> None:
    rec = _make_screening_rec("s1", "b" * 64, rotation_correction_cw_degrees=bad_angle)
    with pytest.raises(ValueError, match="Invalid rotation_correction_cw_degrees"):
        parse_page_screening_record(rec)


def test_non_menu_and_severe_distortion_never_rotated_into_eligibility(tmp_path: Path) -> None:
    img = _make_asymmetric_canvas(300, 200)
    p1 = tmp_path / "nonmenu.png"
    p2 = tmp_path / "distort.png"
    img.save(p1)
    img.save(p2)
    s1, s2 = sha256_file(p1), sha256_file(p2)

    evaluator = YoloMenuQualityEvaluator(detector_fn=_pixel_bar_detector)
    out_dir = tmp_path / "out_rej"
    mf = run_orientation_normalization_and_redetection(
        source_records=[
            {"source_id": "nm_1", "source_path": str(p1), "source_sha256": s1},
            {"source_id": "sd_1", "source_path": str(p2), "source_sha256": s2},
        ],
        screening_records=[
            _make_screening_rec("nm_1", s1, page_decision="NON_MENU", rotation_correction_cw_degrees=90, rotation_confidence=0.99),
            _make_screening_rec("sd_1", s2, page_decision="MENU", rotation_correction_cw_degrees=90, rotation_confidence=0.99, residual_distortion_after_rotation=True),
        ],
        evaluator=evaluator,
        output_dir=out_dir,
    )
    assert mf["counts"]["rejected_non_menu"] == 1
    assert mf["counts"]["rejected_severe_distortion"] == 1
    assert mf["counts"]["approved_redetected"] == 0
    assert mf["counts"]["eligible_crops_total"] == 0


def test_fails_closed_on_hash_mismatch_duplicates_and_repeated_correction(tmp_path: Path) -> None:
    img = _make_asymmetric_canvas(240, 160)
    src = tmp_path / "orig.png"
    img.save(src)
    src_sha = sha256_file(src)
    wrong_sha = "0" * 64

    # 1. Source hash mismatch
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        normalize_source_image(src, tmp_path / "d1.png", expected_source_sha256=wrong_sha, cw_degrees=90, source_id="s1")

    # 2. Repeated correction of already-normalized derived PNG
    d1 = tmp_path / "d1.png"
    norm = normalize_source_image(src, d1, expected_source_sha256=src_sha, cw_degrees=90, source_id="s1")
    with pytest.raises(ValueError, match="Refusing repeated orientation correction"):
        normalize_source_image(d1, tmp_path / "d2.png", expected_source_sha256=norm["oriented_sha256"], cw_degrees=90, source_id="s1")

    # 3. Duplicate source_id in screening_records
    evaluator = YoloMenuQualityEvaluator(detector_fn=_pixel_bar_detector)
    with pytest.raises(ValueError, match="Duplicate source_id"):
        run_orientation_normalization_and_redetection(
            source_records=[{"source_id": "s1", "source_path": str(src), "source_sha256": src_sha}],
            screening_records=[
                _make_screening_rec("s1", src_sha),
                _make_screening_rec("s1", src_sha),
            ],
            evaluator=evaluator,
            output_dir=tmp_path / "out_dup",
        )


# ---------------------------------------------------------------------------
# 7. Idempotent Resume & Cache Invalidation
# ---------------------------------------------------------------------------


def test_idempotent_resume_and_cache_invalidation(tmp_path: Path) -> None:
    img = Image.new("RGB", (340, 240), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([60, 98, 280, 142], fill=(15, 15, 15))
    src = tmp_path / "cache_test.png"
    img.save(src)
    src_sha = sha256_file(src)

    calls = 0

    def counting_detector(im: Image.Image) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return _pixel_bar_detector(im)

    evaluator = YoloMenuQualityEvaluator(detector_fn=counting_detector)
    out_dir = tmp_path / "out_cache"
    src_recs = [{"source_id": "c1", "source_path": str(src), "source_sha256": src_sha}]
    sc_recs = [_make_screening_rec("c1", src_sha, rotation_correction_cw_degrees=0)]

    # Run 1: builds fresh
    mf1 = run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_recs, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 1
    assert mf1["counts"]["reused_from_cache"] == 0

    # Run 2: identical inputs -> idempotent resume, detector NOT re-invoked
    mf2 = run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_recs, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 1
    assert mf2["counts"]["reused_from_cache"] == 1
    assert mf2["sources"][0]["reused_cache"] is True

    # Run 3: prompt_sha256 changed -> cache invalidated & rebuilt
    sc_changed = [_make_screening_rec("c1", src_sha, rotation_correction_cw_degrees=0, prompt_sha256="f" * 64)]
    mf3 = run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_changed, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 2
    assert mf3["counts"]["cache_invalidated_rebuilt"] == 1
    assert mf3["sources"][0]["reused_cache"] is False


# ---------------------------------------------------------------------------
# 8. Original-SHA Selection Manifest & Split Continuity
# ---------------------------------------------------------------------------


def test_original_sha_selection_and_split_continuity_with_derived_crops(tmp_path: Path) -> None:
    # Create 3 synthetic Retty photos: keep_train (rotated 90 CW), exclude_train (0), keep_val (heldout, rotated 180)
    def _save_bar(name: str, cw_pre: int = 0) -> tuple[Path, str]:
        im = Image.new("RGB", (340, 240), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([60, 98, 280, 142], fill=(15, 15, 15))
        im = apply_cw_rotation_pil(im, cw_pre)
        p = tmp_path / name
        im.save(p, format="PNG")
        return p, sha256_file(p)

    p_keep_tr, sha_keep_tr = _save_bar("r_keep_tr.png", cw_pre=270)
    p_excl_tr, sha_excl_tr = _save_bar("r_excl_tr.png", cw_pre=0)
    p_keep_val, sha_keep_val = _save_bar("r_keep_val.png", cw_pre=180)

    evaluator = YoloMenuQualityEvaluator(detector_fn=_pixel_bar_detector)
    out_dir = tmp_path / "out_sel"
    run_orientation_normalization_and_redetection(
        source_records=[
            {
                "source_id": "retty__r1__p1",
                "source_path": str(p_keep_tr),
                "source_sha256": sha_keep_tr,
                "provider": "retty",
                "collection_name": "retty_test_batch",
                "restaurant_id": "r1",
                "photo_id": "p1",
                "namespaced_id": "retty/r1/p1",
                "split": "train",
            },
            {
                "source_id": "retty__r2__p2",
                "source_path": str(p_excl_tr),
                "source_sha256": sha_excl_tr,
                "provider": "retty",
                "collection_name": "retty_test_batch",
                "restaurant_id": "r2",
                "photo_id": "p2",
                "namespaced_id": "retty/r2/p2",
                "split": "train",
            },
            {
                "source_id": "retty__r3__p3",
                "source_path": str(p_keep_val),
                "source_sha256": sha_keep_val,
                "provider": "retty",
                "collection_name": "retty_test_batch",
                "restaurant_id": "r3",
                "photo_id": "p3",
                "namespaced_id": "retty/r3/p3",
                "split": "val",
            },
        ],
        screening_records=[
            _make_screening_rec("retty__r1__p1", sha_keep_tr, rotation_correction_cw_degrees=90),
            _make_screening_rec("retty__r2__p2", sha_excl_tr, rotation_correction_cw_degrees=0),
            _make_screening_rec("retty__r3__p3", sha_keep_val, rotation_correction_cw_degrees=180),
        ],
        evaluator=evaluator,
        output_dir=out_dir,
    )

    crops = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 3
    # Derived oriented_sha256 differs from original source_sha256, yet source_sha256 stays immutable
    for c in crops:
        assert c["oriented_sha256"] != c["source_sha256"]
        assert c["photo_sha256"] == c["source_sha256"]

    # Build a selection_manifest keyed ONLY by immutable original source_sha256
    sel_manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "scope_name": "test_retty_scope",
        "scope_providers": ["retty"],
        "scope_collections": ["retty_test_batch"],
        "scope_batches": ["retty_test_batch"],
        "selection_mode": "only_marked_keep",
        "manifest_sha256": "1" * 64,
        "photos": {
            sha_keep_tr: {"photo_id": "p1", "split": "train", "is_heldout": False, "photo_selected": True, "effective_for_next_train": True},
            sha_excl_tr: {"photo_id": "p2", "split": "train", "is_heldout": False, "photo_selected": False, "effective_for_next_train": False},
            sha_keep_val: {"photo_id": "p3", "split": "val", "is_heldout": True, "photo_selected": True, "effective_for_next_train": False},
        },
        "alias_index": {
            sha_keep_tr: sha_keep_tr,
            sha_excl_tr: sha_excl_tr,
            sha_keep_val: sha_keep_val,
            "retty/r1/p1": sha_keep_tr,
            "retty/r2/p2": sha_excl_tr,
            "retty/r3/p3": sha_keep_val,
        },
        "provider_restaurant_index": {
            "retty:r1": [sha_keep_tr],
            "retty:r2": [sha_excl_tr],
            "retty:r3": [sha_keep_val],
        },
    }
    sel_path = tmp_path / "selection_manifest.json"
    sel_path.write_text(json.dumps(sel_manifest), encoding="utf-8")

    kept_train, audit = filter_records_by_selection_manifest(crops, sel_path, target_split="train")
    assert [c["source_id"] for c in kept_train] == ["retty__r1__p1"]
    assert audit["unresolved_in_scope_count"] == 0
    assert audit["heldout_blocked_from_train"] == 1

    kept_val, audit_val = filter_records_by_selection_manifest(crops, sel_path, target_split="val")
    assert [c["source_id"] for c in kept_val] == ["retty__r3__p3"]
    assert audit_val["unresolved_in_scope_count"] == 0


# ---------------------------------------------------------------------------
# 9. Crop VLM Prompt Safeguard & CLI Smoke
# ---------------------------------------------------------------------------


def test_crop_vlm_prompt_includes_orientation_mismatch_uncertain_rule() -> None:
    prompt = build_vlm_prompt("canvas_001.png", [{"source_image": "m1.png"}], include_hints=False)
    assert "sideways, upside-down, or runs in an unexpected reading direction" in prompt
    assert "UNCERTAIN" in prompt
    assert "five-status schema" in prompt
    assert "MULTILINE" in prompt
    assert "sidecar orientation review" in prompt


def test_cli_emit_prompt_and_validate_screening(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # emit-prompt
    prompt_out = tmp_path / "prompt.txt"
    rc = cli_main(["emit-prompt", "--out", str(prompt_out)])
    assert rc == 0
    assert prompt_out.is_file()
    out_meta = json.loads(capsys.readouterr().out)
    assert out_meta["schema_version"] == SCREENING_SCHEMA_VERSION
    assert len(out_meta["prompt_sha256"]) == 64

    # validate-screening against a Retty-style manifest.json (`accepted_items`)
    img = _make_asymmetric_canvas(240, 160)
    img_path = tmp_path / "images/m1.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(img_path)
    sha = sha256_file(img_path)

    mf_path = tmp_path / "manifest.json"
    mf_path.write_text(
        json.dumps(
            {
                "collection_name": "retty_smoke",
                "provider": "retty",
                "accepted_items": [
                    {
                        "source_id": "r100",
                        "image_rel": "images/m1.png",
                        "sha256": sha,
                        "restaurant_id": "100",
                        "photo_id": "p100",
                        "namespaced_id": "retty/100/p100",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sc_path = tmp_path / "screening.jsonl"
    sc_path.write_text(json.dumps(_make_screening_rec("r100", sha, rotation_correction_cw_degrees=90)) + "\n", encoding="utf-8")

    rc2 = cli_main(["validate-screening", "--collection-manifest", str(mf_path), "--screening-jsonl", str(sc_path)])
    assert rc2 == 0
    val_summary = json.loads(capsys.readouterr().out)
    assert val_summary["eligible_for_redetection"] == 1
    assert val_summary["rotated_nonzero"] == 1


# ---------------------------------------------------------------------------
# 10. Security, Cache Integrity & Schema Strictness Regressions (Sol6 Review)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sid",
    ["../escape", "sub/dir", "sub\\dir", "C:\\abs", "/abs/path", "*", "src_*", "src_?", "src_[0]", "..", ".", " bad "],
)
def test_rejects_unsafe_source_id_traversal_absolute_and_glob_metacharacters(bad_sid: str) -> None:
    rec = _make_screening_rec("safe_01", "c" * 64)
    rec["source_id"] = bad_sid
    with pytest.raises(ValueError, match="Unsafe source_id|Invalid source_id"):
        parse_page_screening_record(rec)


def test_missing_residual_distortion_after_rotation_fails_closed() -> None:
    rec = _make_screening_rec("safe_02", "d" * 64)
    del rec["residual_distortion_after_rotation"]
    with pytest.raises(ValueError, match="Missing required boolean 'residual_distortion_after_rotation'"):
        parse_page_screening_record(rec)


def test_cache_invalidates_on_display_crop_tamper_and_missing_crops_manifest(tmp_path: Path) -> None:
    img = Image.new("RGB", (340, 240), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([60, 98, 280, 142], fill=(15, 15, 15))
    src = tmp_path / "tamper.png"
    img.save(src)
    src_sha = sha256_file(src)

    calls = 0

    def counting_detector(im: Image.Image) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return _pixel_bar_detector(im)

    evaluator = YoloMenuQualityEvaluator(detector_fn=counting_detector)
    out_dir = tmp_path / "out_tamper"
    src_recs = [{"source_id": "t1", "source_path": str(src), "source_sha256": src_sha, "split": "train"}]
    sc_recs = [_make_screening_rec("t1", src_sha, rotation_correction_cw_degrees=0)]

    # Run 1: initial build
    run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_recs, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 1
    crops1 = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops1) == 1
    assert len(crops1[0]["display_sha256"]) == 64

    # Tamper ONLY with crops_display PNG (leave crops_ctc untouched) -> MUST invalidate & rebuild
    disp_path = out_dir / crops1[0]["display_crop"]
    Image.new("RGB", (32, 32), (255, 0, 255)).save(disp_path, format="PNG")
    mf2 = run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_recs, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 2
    assert mf2["counts"]["cache_invalidated_rebuilt"] == 1
    assert mf2["sources"][0]["reused_cache"] is False

    # Delete crops_manifest.json (so prev_crops == [] for a previously 1-crop source) -> MUST NOT pass all([])
    (out_dir / "crops_manifest.json").unlink()
    mf3 = run_orientation_normalization_and_redetection(
        source_records=src_recs, screening_records=sc_recs, evaluator=evaluator, output_dir=out_dir
    )
    assert calls == 3
    assert mf3["counts"]["cache_invalidated_rebuilt"] == 1
    assert mf3["sources"][0]["reused_cache"] is False
    crops3 = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops3) == 1


def test_cache_invalidates_when_split_or_provider_identity_changes(tmp_path: Path) -> None:
    img = Image.new("RGB", (340, 240), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([60, 98, 280, 142], fill=(15, 15, 15))
    src = tmp_path / "id_change.png"
    img.save(src)
    src_sha = sha256_file(src)

    calls = 0

    def counting_detector(im: Image.Image) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return _pixel_bar_detector(im)

    evaluator = YoloMenuQualityEvaluator(detector_fn=counting_detector)
    out_dir = tmp_path / "out_id"
    sc_recs = [_make_screening_rec("id_01", src_sha, rotation_correction_cw_degrees=0)]

    # Run 1: split="train", provider="retty", external namespaced_id="retty/100/p1"
    run_orientation_normalization_and_redetection(
        source_records=[
            {
                "source_id": "id_01",
                "source_path": str(src),
                "source_sha256": src_sha,
                "provider": "retty",
                "namespaced_id": "retty/100/p1",
                "split": "train",
            }
        ],
        screening_records=sc_recs,
        evaluator=evaluator,
        output_dir=out_dir,
    )
    assert calls == 1

    # Run 2: split changes to "val" -> cache MUST invalidate, crops_manifest MUST reflect split="val"
    mf2 = run_orientation_normalization_and_redetection(
        source_records=[
            {
                "source_id": "id_01",
                "source_path": str(src),
                "source_sha256": src_sha,
                "provider": "retty",
                "namespaced_id": "retty/100/p1",
                "split": "val",
            }
        ],
        screening_records=sc_recs,
        evaluator=evaluator,
        output_dir=out_dir,
    )
    assert calls == 2
    assert mf2["counts"]["cache_invalidated_rebuilt"] == 1
    crops2 = json.loads((out_dir / "crops_manifest.json").read_text(encoding="utf-8"))["crops"]
    assert crops2[0]["split"] == "val"
    assert crops2[0]["namespaced_id"] == "retty/100/p1"

