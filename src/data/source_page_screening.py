"""Reusable source-page VLM screening schema, lossless orientation normalization,
and YOLO re-detection integration.

Implements the mandatory pre-crop-labeling orientation gate for real menu photos:
1. VLM assesses the EXIF-upright full source photo and reports page relevance/distortion
   separately from `rotation_correction_cw_degrees` in {0, 90, 180, 270} (clockwise
   rotation TO APPLY to the EXIF-transposed pixels, NOT the observed tilt angle).
2. Confirmed right-angle corrections (>= conservative confidence threshold, default 0.90)
   are applied losslessly to decoded pixels into a derived PNG with stale EXIF stripped,
   preserving original source bytes/SHA-256 and recording invertible 3x3 coordinate maps.
3. The unchanged YOLO11n-OBB detector and `src.detection.line_crops.process` are RE-RUN
   on the corrected pixels to regenerate boxes, orientation flags, upright display crops,
   H64 CTC crops, and VLM contact-sheet canvases in the new coordinate frame.
4. Original source identity (`source_sha256`, `restaurant_id`, `split`, `namespaced_id`)
   remains permanently tied to the immutable original file hash so downstream selection
   manifests (`src.data.menu_selection_review.filter_records_by_selection_manifest`) and
   held-out split boundaries never break.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, PngImagePlugin

from src.data.tabelog_quality import (
    YoloMenuQualityEvaluator,
    evaluate_detections_for_photo,
    load_exif_transposed_rgb,
    sha256_file,
    write_json_atomic,
)
from src.detection.line_crops import (
    process as process_lines,
    recognition_input,
    rectify,
)

SCREENING_SCHEMA_VERSION = "source_page_screening_v2_rotation_aware"
NORMALIZATION_SCHEMA_VERSION = "source_orientation_norm_v1"
DERIVED_PNG_MARKER_KEY = "source_orientation_norm_v1"
DEFAULT_ROTATION_CONFIDENCE_THRESHOLD = 0.90

VALID_PAGE_DECISIONS = ("MENU", "NON_MENU", "SEVERE_DISTORTION", "REVIEW")
VALID_ROTATION_STATES = ("assessed", "unknown", "ambiguous_mixed")
VALID_ROTATION_ANGLES = (0, 90, 180, 270)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    canon = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value.lower())


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


_SAFE_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_FORBIDDEN_ID_CHARS = set("/\\:*?[]\x00")


def validate_safe_source_id(source_id: Any) -> str:
    """Validate `source_id` as a safe single-component filename identifier.

    Rejects empty strings, path traversal (`..`), path separators, drive letters,
    glob metacharacters (`*`, `?`, `[`, `]`), NUL/control characters, and whitespace.
    Arbitrary external namespaced identities (e.g. `retty/100/p1`) belong in `namespaced_id` metadata.
    """
    if not isinstance(source_id, str) or not source_id:
        raise ValueError(f"Invalid source_id={source_id!r}: must be a non-empty string")
    if source_id != source_id.strip():
        raise ValueError(f"Invalid source_id={source_id!r}: leading/trailing whitespace not allowed")
    if ".." in source_id or source_id in (".", ".."):
        raise ValueError(f"Unsafe source_id={source_id!r}: path traversal sequence '..' forbidden")
    if any(ch in _FORBIDDEN_ID_CHARS or ord(ch) < 32 for ch in source_id):
        raise ValueError(f"Unsafe source_id={source_id!r}: path separator, drive, control, or glob metacharacter forbidden")
    if not _SAFE_SOURCE_ID_RE.match(source_id):
        raise ValueError(
            f"Unsafe source_id={source_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,199}}$ "
            "(store arbitrary external IDs in 'namespaced_id')"
        )
    return source_id


def _assert_within_subtree(target_path: Path, owned_root: Path) -> Path:
    """Verify `target_path` resolves strictly inside `owned_root` before any write or delete."""
    resolved_root = owned_root.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Path boundary violation: {resolved_target} escapes owned subtree {resolved_root}"
        ) from exc
    if resolved_target == resolved_root:
        raise ValueError(f"Path boundary violation: target equals owned root {resolved_root}")
    return resolved_target


def _identity_signature(base_identity: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "provider": base_identity.get("provider"),
        "collection_name": base_identity.get("collection_name"),
        "batch_id": base_identity.get("batch_id"),
        "restaurant_id": base_identity.get("restaurant_id"),
        "photo_id": base_identity.get("photo_id"),
        "namespaced_id": base_identity.get("namespaced_id"),
        "split": base_identity.get("split"),
        "source_repo_rel": base_identity.get("source_repo_rel"),
    }


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


# ---------------------------------------------------------------------------
# 1. Reusable Page-Screening VLM Prompt & Strict Schema Parser
# ---------------------------------------------------------------------------


def build_page_screening_prompt(
    *,
    confidence_threshold: float = DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Build the canonical rotation-aware source-page VLM screening prompt and hash."""
    if not _is_strict_number(confidence_threshold) or not (0.5 <= float(confidence_threshold) <= 1.0):
        raise ValueError(f"confidence_threshold must be a finite float in [0.5, 1.0], got {confidence_threshold!r}")
    thr = float(confidence_threshold)
    text = f"""Assess each EXIF-upright full source restaurant photo and return one JSON object per line (JSONL).
Evaluate relevance/distortion and right-angle page rotation SEPARATELY.

Required JSON fields per source photo:
- "schema_version": "{SCREENING_SCHEMA_VERSION}"
- "source_id": exact source ID shown on the overview/manifest
- "source_sha256": exact 64-hex SHA-256 of the original source file
- "page_decision": one of "MENU" | "NON_MENU" | "SEVERE_DISTORTION" | "REVIEW"
- "decision_reason": concise explanation of the page decision
- "rotation_state": one of "assessed" | "unknown" | "ambiguous_mixed"
- "rotation_correction_cw_degrees": integer strictly in [0, 90, 180, 270] when rotation_state == "assessed", else null
- "rotation_confidence": float in [0.0, 1.0] when rotation_state == "assessed", else null
- "rotation_reason": concise explanation of the orientation assessment
- "residual_distortion_after_rotation": boolean (true if severe foreshortening, curvature, twisting, or extreme non-90-degree tilt remains AFTER the intended right-angle correction)

Critical orientation & semantic rules:
1. "rotation_correction_cw_degrees" is the CLOCKWISE rotation TO APPLY to the EXIF-transposed pixels to make the menu upright — NOT the observed tilt angle.
   - 0: already upright.
   - 90: rotate 90 degrees clockwise to make upright (photo is currently lying 90 degrees counter-clockwise / left-side-down).
   - 180: rotate 180 degrees to make upright (photo is currently upside-down).
   - 270: rotate 270 degrees clockwise (= 90 degrees counter-clockwise) to make upright (photo is currently lying 90 degrees clockwise / right-side-down).
2. Genuine native Japanese vertical writing (縦書き) has upright glyphs read top-to-bottom. Vertical columns alone do NOT imply page rotation; keep rotation_correction_cw_degrees = 0 when glyphs are upright.
3. A landscape aspect-ratio photo is NOT automatically rotated; keep rotation_correction_cw_degrees = 0 if text is upright.
4. Correctable 90/180/270 sideways or upside-down page roll is NO LONGER automatically SEVERE_DISTORTION. Assess residual distortion AFTER the intended right-angle correction. Reject as SEVERE_DISTORTION only when severe perspective foreshortening, curvature, obstruction, or residual tilt >45 degrees prevents faithful line transcription even after right-angle correction.
5. If a page has ambiguous orientation, unreadable orientation cues, or mixed-direction menus requiring incompatible right-angle corrections, set "rotation_state": "ambiguous_mixed" (or "unknown"), "rotation_correction_cw_degrees": null, and "page_decision": "REVIEW". Never coerce unknown or missing rotation to 0.
6. Only corrections with rotation_state == "assessed" and rotation_confidence >= {thr:.2f} are applied automatically; lower-confidence pages are routed to REVIEW.
7. Exclude unrelated food/interior shots, shop signs, and promotional banners without usable menu items as NON_MENU. Never rotate NON_MENU into eligibility.
"""
    return {
        "schema_version": SCREENING_SCHEMA_VERSION,
        "confidence_threshold": thr,
        "prompt_text": text,
        "prompt_sha256": _sha256_text(text),
    }


def parse_page_screening_record(
    raw: Mapping[str, Any],
    *,
    confidence_threshold: float = DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Strictly validate one source-page screening decision. Fails closed on malformed or legacy-incomplete records."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"Screening record must be a JSON object, got {type(raw).__name__}")
    if not _is_strict_number(confidence_threshold) or not (0.5 <= float(confidence_threshold) <= 1.0):
        raise ValueError(f"Invalid confidence_threshold={confidence_threshold!r}")
    thr = float(confidence_threshold)

    source_id = validate_safe_source_id(raw.get("source_id"))

    source_sha256 = raw.get("source_sha256")
    if not _is_valid_sha256(source_sha256):
        raise ValueError(f"[{source_id}] Invalid or missing 'source_sha256': {source_sha256!r}")
    source_sha256 = source_sha256.lower()

    # Historical screening records lacking explicit rotation schema must fail closed
    # rather than silently defaulting to 0 degrees.
    if "rotation_state" not in raw or "rotation_correction_cw_degrees" not in raw:
        raise ValueError(
            f"[{source_id}] Historical/incomplete screening record missing explicit "
            "'rotation_state' or 'rotation_correction_cw_degrees'; explicit rotation re-screen required"
        )

    schema_ver = raw.get("schema_version")
    if schema_ver != SCREENING_SCHEMA_VERSION:
        raise ValueError(
            f"[{source_id}] Unsupported or legacy screening schema_version={schema_ver!r}; "
            f"expected {SCREENING_SCHEMA_VERSION!r} (explicit rotation re-screen required)"
        )

    page_decision = raw.get("page_decision")
    if not isinstance(page_decision, str) or page_decision not in VALID_PAGE_DECISIONS:
        raise ValueError(
            f"[{source_id}] Invalid page_decision={page_decision!r}; expected one of {VALID_PAGE_DECISIONS}"
        )

    decision_reason = raw.get("decision_reason")
    if not isinstance(decision_reason, str) or not decision_reason.strip():
        raise ValueError(f"[{source_id}] Missing non-empty 'decision_reason'")

    rotation_state = raw.get("rotation_state")
    if not isinstance(rotation_state, str) or rotation_state not in VALID_ROTATION_STATES:
        raise ValueError(
            f"[{source_id}] Invalid rotation_state={rotation_state!r}; expected one of {VALID_ROTATION_STATES}"
        )

    raw_angle = raw.get("rotation_correction_cw_degrees")
    raw_conf = raw.get("rotation_confidence")
    rotation_reason = raw.get("rotation_reason")
    if not isinstance(rotation_reason, str) or not rotation_reason.strip():
        raise ValueError(f"[{source_id}] Missing non-empty 'rotation_reason'")

    if "residual_distortion_after_rotation" not in raw:
        raise ValueError(
            f"[{source_id}] Missing required boolean 'residual_distortion_after_rotation'"
        )
    residual_distortion = raw["residual_distortion_after_rotation"]
    if not isinstance(residual_distortion, bool):
        raise ValueError(
            f"[{source_id}] 'residual_distortion_after_rotation' must be bool, got {type(residual_distortion).__name__}"
        )

    if rotation_state == "assessed":
        if not _is_strict_int(raw_angle) or raw_angle not in VALID_ROTATION_ANGLES:
            raise ValueError(
                f"[{source_id}] Invalid rotation_correction_cw_degrees={raw_angle!r} "
                f"(type={type(raw_angle).__name__}); must be exact int in {VALID_ROTATION_ANGLES}"
            )
        if not _is_strict_number(raw_conf) or not (0.0 <= float(raw_conf) <= 1.0):
            raise ValueError(
                f"[{source_id}] Invalid rotation_confidence={raw_conf!r}; must be finite float in [0.0, 1.0]"
            )
        angle: int | None = int(raw_angle)
        conf: float | None = float(raw_conf)
    else:
        # unknown / ambiguous_mixed must NOT carry a bogus numeric angle
        if raw_angle is not None:
            raise ValueError(
                f"[{source_id}] rotation_state={rotation_state!r} must have "
                f"rotation_correction_cw_degrees=null, got {raw_angle!r}"
            )
        if raw_conf is not None and (not _is_strict_number(raw_conf) or not (0.0 <= float(raw_conf) <= 1.0)):
            raise ValueError(f"[{source_id}] Invalid rotation_confidence={raw_conf!r}")
        angle = None
        conf = float(raw_conf) if raw_conf is not None else None

    # Resolve effective routing policy
    if page_decision == "NON_MENU":
        effective_decision = "NON_MENU"
        effective_action = "reject_non_menu"
        effective_reason = "page_decision_non_menu"
        applied_cw: int | None = None
    elif page_decision == "SEVERE_DISTORTION" or residual_distortion:
        effective_decision = "SEVERE_DISTORTION"
        effective_action = "reject_severe_distortion"
        effective_reason = (
            "residual_distortion_after_rotation"
            if (page_decision != "SEVERE_DISTORTION" and residual_distortion)
            else "page_decision_severe_distortion"
        )
        applied_cw = None
    elif page_decision == "REVIEW":
        effective_decision = "REVIEW"
        effective_action = "review"
        effective_reason = "page_decision_review"
        applied_cw = None
    else:
        # page_decision == "MENU"
        if rotation_state != "assessed":
            effective_decision = "REVIEW"
            effective_action = "review"
            effective_reason = f"rotation_state_{rotation_state}"
            applied_cw = None
        elif conf is None or conf < thr:
            effective_decision = "REVIEW"
            effective_action = "review"
            effective_reason = f"rotation_confidence_below_threshold({conf}<{thr:.2f})"
            applied_cw = None
        else:
            effective_decision = "MENU"
            effective_action = "normalize_and_redetect"
            effective_reason = "menu_approved_with_verified_orientation"
            applied_cw = angle

    return {
        "schema_version": SCREENING_SCHEMA_VERSION,
        "source_id": source_id,
        "source_sha256": source_sha256,
        "page_decision": page_decision,
        "decision_reason": decision_reason.strip(),
        "rotation_state": rotation_state,
        "rotation_correction_cw_degrees": angle,
        "rotation_confidence": conf,
        "rotation_reason": rotation_reason.strip(),
        "residual_distortion_after_rotation": residual_distortion,
        "confidence_threshold": thr,
        "effective_decision": effective_decision,
        "effective_action": effective_action,
        "effective_reason": effective_reason,
        "applied_rotation_cw_degrees": applied_cw,
        "eligible_for_redetection": effective_action == "normalize_and_redetect",
        "prompt_sha256": raw.get("prompt_sha256"),
        "vlm_model": raw.get("vlm_model"),
    }


def load_page_screening_jsonl(
    jsonl_path: Path,
    *,
    confidence_threshold: float = DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Load and strictly validate a screening JSONL file; reject duplicate source_ids."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Screening JSONL not found: {path}")
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
        parsed = parse_page_screening_record(raw, confidence_threshold=confidence_threshold)
        if parsed["source_id"] in seen_ids:
            raise ValueError(f"Duplicate source_id={parsed['source_id']!r} in screening JSONL at line {line_no}")
        seen_ids.add(parsed["source_id"])
        records.append(parsed)
    return records


# ---------------------------------------------------------------------------
# 2. Lossless Right-Angle Pixel Transform & Invertible Coordinate Mapping
# ---------------------------------------------------------------------------


def apply_cw_rotation_pil(rgb_image: Image.Image, cw_degrees: int) -> Image.Image:
    """Losslessly rotate an RGB PIL image clockwise by 0, 90, 180, or 270 degrees."""
    if not _is_strict_int(cw_degrees) or cw_degrees not in VALID_ROTATION_ANGLES:
        raise ValueError(f"cw_degrees must be exact int in {VALID_ROTATION_ANGLES}, got {cw_degrees!r}")
    img = rgb_image.convert("RGB")
    if cw_degrees == 0:
        return img.copy()
    if cw_degrees == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if cw_degrees == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    # cw_degrees == 270 (90 CCW)
    return img.transpose(Image.Transpose.ROTATE_90)


def oriented_dimensions(orig_width: int, orig_height: int, cw_degrees: int) -> tuple[int, int]:
    """Return (oriented_width, oriented_height) after applying CW rotation to EXIF-upright image."""
    if not _is_strict_int(cw_degrees) or cw_degrees not in VALID_ROTATION_ANGLES:
        raise ValueError(f"Invalid cw_degrees={cw_degrees!r}")
    if cw_degrees in (0, 180):
        return int(orig_width), int(orig_height)
    return int(orig_height), int(orig_width)


def rotation_affine_matrices(orig_width: int, orig_height: int, cw_degrees: int) -> dict[str, Any]:
    """Return exact invertible 3x3 homogeneous coordinate matrices between EXIF-upright source
    continuous coordinates [0, W] x [0, H] and oriented coordinates [0, W'] x [0, H'].

    Pixel (i, j) has center (i + 0.5, j + 0.5); these matrices map pixel centers exactly
    to the corresponding rotated pixel centers under PIL's lossless right-angle transpose.
    """
    if not _is_strict_int(cw_degrees) or cw_degrees not in VALID_ROTATION_ANGLES:
        raise ValueError(f"Invalid cw_degrees={cw_degrees!r}")
    W = float(orig_width)
    H = float(orig_height)
    if cw_degrees == 0:
        fwd = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        inv = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    elif cw_degrees == 90:
        # x' = H - y, y' = x  <=>  x = y', y = H - x'
        fwd = [[0.0, -1.0, H], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        inv = [[0.0, 1.0, 0.0], [-1.0, 0.0, H], [0.0, 0.0, 1.0]]
    elif cw_degrees == 180:
        # x' = W - x, y' = H - y  <=>  x = W - x', y = H - y'
        fwd = [[-1.0, 0.0, W], [0.0, -1.0, H], [0.0, 0.0, 1.0]]
        inv = [[-1.0, 0.0, W], [0.0, -1.0, H], [0.0, 0.0, 1.0]]
    else:
        # cw_degrees == 270: x' = y, y' = W - x  <=>  x = W - y', y = x'
        fwd = [[0.0, 1.0, 0.0], [-1.0, 0.0, W], [0.0, 0.0, 1.0]]
        inv = [[0.0, -1.0, W], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    ow, oh = oriented_dimensions(orig_width, orig_height, cw_degrees)
    return {
        "coordinate_convention": "continuous_image_bounds_[0,W]x[0,H]_pixel_center_(i+0.5,j+0.5)",
        "source_exif_upright_size": [int(orig_width), int(orig_height)],
        "oriented_size": [ow, oh],
        "rotation_correction_cw_degrees": cw_degrees,
        "forward_matrix_3x3": fwd,
        "inverse_matrix_3x3": inv,
    }


def _apply_matrix_to_points(points: Sequence[Sequence[float]], matrix_3x3: Sequence[Sequence[float]]) -> list[list[float]]:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points array, got shape {pts.shape}")
    mat = np.asarray(matrix_3x3, dtype=float)
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=float)], axis=1)
    out = (hom @ mat.T)[:, :2]
    return [[round(float(x), 4), round(float(y), 4)] for x, y in out]


def map_source_to_oriented_points(
    points: Sequence[Sequence[float]],
    orig_width: int,
    orig_height: int,
    cw_degrees: int,
) -> list[list[float]]:
    """Transform EXIF-upright source points/polygons into oriented image coordinates."""
    info = rotation_affine_matrices(orig_width, orig_height, cw_degrees)
    return _apply_matrix_to_points(points, info["forward_matrix_3x3"])


def map_oriented_to_source_points(
    points: Sequence[Sequence[float]],
    orig_width: int,
    orig_height: int,
    cw_degrees: int,
) -> list[list[float]]:
    """Inverse-transform oriented image points/polygons back into EXIF-upright source coordinates."""
    info = rotation_affine_matrices(orig_width, orig_height, cw_degrees)
    return _apply_matrix_to_points(points, info["inverse_matrix_3x3"])


def _has_derived_orientation_marker(blob: bytes) -> bool:
    """Detect whether an input image was already written by this orientation normalizer (prevents double correction)."""
    try:
        with Image.open(io.BytesIO(blob)) as im:
            info = getattr(im, "info", None) or {}
            return DERIVED_PNG_MARKER_KEY in info
    except Exception:
        return False


def normalize_source_image(
    source_path: Path,
    derived_output_path: Path,
    *,
    expected_source_sha256: str,
    cw_degrees: int,
    source_id: str,
) -> dict[str, Any]:
    """Verify original source hash, apply EXIF transpose + lossless CW rotation, save derived PNG with EXIF stripped.

    Never mutates `source_path`. Fails closed on hash mismatch, invalid angle, or repeated correction.
    """
    source_id = validate_safe_source_id(source_id)
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"[{source_id}] Source image not found: {src}")
    if not _is_valid_sha256(expected_source_sha256):
        raise ValueError(f"[{source_id}] Invalid expected_source_sha256={expected_source_sha256!r}")
    if not _is_strict_int(cw_degrees) or cw_degrees not in VALID_ROTATION_ANGLES:
        raise ValueError(f"[{source_id}] Invalid cw_degrees={cw_degrees!r}")

    blob = src.read_bytes()
    actual_sha = hashlib.sha256(blob).hexdigest()
    if actual_sha != expected_source_sha256.lower():
        raise ValueError(
            f"[{source_id}] Source SHA-256 mismatch: disk={actual_sha[:16]} != screening={expected_source_sha256[:16]}"
        )
    if _has_derived_orientation_marker(blob):
        raise ValueError(
            f"[{source_id}] Refusing repeated orientation correction: input image {src} "
            f"already carries '{DERIVED_PNG_MARKER_KEY}' derived marker"
        )

    exif_rgb, img_meta = load_exif_transposed_rgb(blob)
    orig_w, orig_h = exif_rgb.size
    oriented_rgb = apply_cw_rotation_pil(exif_rgb, cw_degrees)
    ow, oh = oriented_rgb.size

    out_path = Path(derived_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text(
        DERIVED_PNG_MARKER_KEY,
        json.dumps(
            {
                "source_id": source_id,
                "source_sha256": actual_sha,
                "rotation_correction_cw_degrees": cw_degrees,
            },
            sort_keys=True,
        ),
    )
    # Save PNG without EXIF chunk so stale EXIF orientation tags are completely stripped
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    oriented_rgb.save(tmp_path, format="PNG", compress_level=3, pnginfo=pnginfo)
    tmp_path.replace(out_path)
    oriented_sha = sha256_file(out_path)

    transform = rotation_affine_matrices(orig_w, orig_h, cw_degrees)
    return {
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "source_id": source_id,
        "source_path": str(src),
        "source_sha256": actual_sha,
        "oriented_path": str(out_path),
        "oriented_sha256": oriented_sha,
        "original_format": img_meta["format"],
        "raw_width": img_meta["raw_width"],
        "raw_height": img_meta["raw_height"],
        "exif_orientation": img_meta["exif_orientation"],
        "exif_transposed": img_meta["exif_transposed"],
        "exif_upright_width": orig_w,
        "exif_upright_height": orig_h,
        "oriented_width": ow,
        "oriented_height": oh,
        "derived_exif_stripped": True,
        "rotation_correction_cw_degrees": cw_degrees,
        "transform": transform,
    }


# ---------------------------------------------------------------------------
# 3. Cache Key, Re-Detection, Crop & Canvas Regeneration Stage
# ---------------------------------------------------------------------------


def compute_stage_cache_key(
    *,
    source_sha256: str,
    oriented_sha256: str,
    rotation_correction_cw_degrees: int,
    screening_schema_version: str,
    prompt_sha256: str | None,
    detector_signature: Mapping[str, Any],
    identity_signature: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic cache/invalidation key over source, derived image, screening schema,
    detector config, and source identity/split metadata."""
    return _sha256_json(
        {
            "normalization_schema_version": NORMALIZATION_SCHEMA_VERSION,
            "screening_schema_version": screening_schema_version,
            "prompt_sha256": prompt_sha256 or "",
            "source_sha256": source_sha256,
            "oriented_sha256": oriented_sha256,
            "rotation_correction_cw_degrees": int(rotation_correction_cw_degrees),
            "detector_signature": dict(detector_signature),
            "identity_signature": dict(identity_signature) if identity_signature is not None else {},
        }
    )


def _detector_signature(evaluator: YoloMenuQualityEvaluator) -> dict[str, Any]:
    pol = evaluator.policy_dict()
    return {
        "weights_sha256": pol.get("weights_sha256"),
        "confidence_threshold": pol.get("confidence_threshold"),
        "imgsz": pol.get("imgsz"),
        "accepted_min_core_short_px": pol.get("accepted_min_core_short_px"),
        "accepted_min_core_long_px": pol.get("accepted_min_core_long_px"),
        "borderline_min_core_short_px": pol.get("borderline_min_core_short_px"),
        "closeup_min_core_short_px": pol.get("closeup_min_core_short_px"),
    }


def _extract_upright_display_crop(oriented_rgb: Image.Image, crop_polygon: Any, is_vertical: bool) -> Image.Image:
    """Extract upright RGB crop for VLM contact sheets.

    `line_crops.process` orders `dish_vertical` polygons with edge 0->1 along the top-to-bottom
    reading axis so `rectify()` yields a CCW-rotated horizontal strip. Rolling by +1 restores
    the upright vertical column for `crops_display`, matching `scripts/yolo_crop_canvas_pipeline.py`.
    """
    q = np.asarray(crop_polygon, dtype=float)
    if is_vertical:
        q = np.roll(q, 1, axis=0)
    return rectify(oriented_rgb, q)


def _load_existing_orientation_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt existing orientation_manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != NORMALIZATION_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible existing orientation_manifest.json schema_version={data.get('schema_version')!r}"
        )
    return data


def run_orientation_normalization_and_redetection(
    *,
    source_records: Sequence[Mapping[str, Any]],
    screening_records: Sequence[Mapping[str, Any]],
    evaluator: YoloMenuQualityEvaluator,
    output_dir: Path,
    confidence_threshold: float = DEFAULT_ROTATION_CONFIDENCE_THRESHOLD,
    items_per_canvas: int = 25,
    separate_vertical: bool = True,
    pack_borderline: bool = False,
) -> dict[str, Any]:
    """Execute the full ordered post-screening stage:
    1. Validate source records and screening decisions (fail closed on duplicate IDs,
       missing/stale hashes, legacy missing rotation metadata, malformed angles).
    2. For approved MENU photos with verified orientation (>= confidence_threshold):
       - Losslessly normalize EXIF-upright pixels into `oriented_sources/<source_id>.png`
       - Check idempotent cache; invalidate & rebuild on any hash/angle/schema/detector change
       - RE-RUN the unchanged YOLO detector (`evaluator.detect_rgb`) on the corrected pixels
       - Regenerate `crops_display/`, `crops_ctc/`, coordinates, flags, and inverse source-frame quads
    3. For rejected / REVIEW photos (`NON_MENU`, `SEVERE_DISTORTION`, `REVIEW`, low-confidence/mixed/unknown):
       - Produce zero eligible crops and zero rotated images; retain provisional first-round evidence
       - Propagate page-level rejection to `source_quality.jsonl` and `crop_quality.jsonl`
    4. Pack contact-sheet canvases via shared `scripts.yolo_crop_canvas_pipeline.pack_canvases`.
    """
    from scripts.yolo_crop_canvas_pipeline import pack_canvases

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    oriented_dir = out_root / "oriented_sources"
    display_dir = out_root / "crops_display"
    ctc_dir = out_root / "crops_ctc"
    oriented_dir.mkdir(parents=True, exist_ok=True)
    display_dir.mkdir(parents=True, exist_ok=True)
    ctc_dir.mkdir(parents=True, exist_ok=True)

    # Validate unique source records
    src_by_id: dict[str, dict[str, Any]] = {}
    for rec in source_records:
        sid = validate_safe_source_id(rec.get("source_id"))
        if sid in src_by_id:
            raise ValueError(f"Duplicate source_id={sid!r} in source_records")
        src_path = Path(rec["source_path"])
        if not src_path.is_file():
            raise FileNotFoundError(f"[{sid}] Source image file not found: {src_path}")
        disk_sha = sha256_file(src_path)
        declared_sha = rec.get("source_sha256")
        if declared_sha is not None:
            if not _is_valid_sha256(declared_sha) or declared_sha.lower() != disk_sha:
                raise ValueError(
                    f"[{sid}] Source manifest SHA mismatch: manifest={declared_sha!r} != disk={disk_sha}"
                )
        entry = dict(rec)
        entry["source_id"] = sid
        entry["source_path"] = str(src_path.resolve())
        entry["source_sha256"] = disk_sha
        src_by_id[sid] = entry

    # Validate screening records strictly & require unique IDs
    parsed_screening: dict[str, dict[str, Any]] = {}
    for raw_sc in screening_records:
        sc = parse_page_screening_record(raw_sc, confidence_threshold=confidence_threshold)
        sid = sc["source_id"]
        if sid in parsed_screening:
            raise ValueError(f"Duplicate source_id={sid!r} in screening_records")
        if sid not in src_by_id:
            raise ValueError(f"Screening record references unknown source_id={sid!r}")
        if sc["source_sha256"] != src_by_id[sid]["source_sha256"]:
            raise ValueError(
                f"[{sid}] Stale screening record: screening source_sha256={sc['source_sha256'][:16]} "
                f"!= current disk source_sha256={src_by_id[sid]['source_sha256'][:16]}"
            )
        parsed_screening[sid] = sc

    missing_screening = sorted(set(src_by_id.keys()) - set(parsed_screening.keys()))
    if missing_screening:
        raise ValueError(
            f"Missing rotation-aware screening decisions for {len(missing_screening)} source(s): "
            f"{missing_screening[:5]}"
        )

    det_sig = _detector_signature(evaluator)
    prompt_info = build_page_screening_prompt(confidence_threshold=confidence_threshold)

    # Load previous manifest for idempotent resume / cache invalidation
    existing_manifest_path = out_root / "orientation_manifest.json"
    existing_manifest = _load_existing_orientation_manifest(existing_manifest_path)
    prev_sources_by_id: dict[str, dict[str, Any]] = {}
    prev_crops_by_source: dict[str, list[dict[str, Any]]] = {}
    if existing_manifest is not None:
        for item in existing_manifest.get("sources", []):
            prev_sources_by_id[item["source_id"]] = item
        prev_crops_path = out_root / "crops_manifest.json"
        if prev_crops_path.is_file():
            prev_crops_data = json.loads(prev_crops_path.read_text(encoding="utf-8"))
            for c in prev_crops_data.get("crops", []):
                prev_crops_by_source.setdefault(c["source_id"], []).append(c)

    source_entries: list[dict[str, Any]] = []
    source_quality_rows: list[dict[str, Any]] = []
    crop_quality_rows: list[dict[str, Any]] = []
    all_crops: list[dict[str, Any]] = []
    line_processing_records: list[dict[str, Any]] = []

    counts = {
        "total_sources": len(src_by_id),
        "approved_redetected": 0,
        "reused_from_cache": 0,
        "cache_invalidated_rebuilt": 0,
        "rotated_nonzero": 0,
        "rejected_non_menu": 0,
        "rejected_severe_distortion": 0,
        "routed_to_review": 0,
        "eligible_crops_total": 0,
        "vertical_crops_total": 0,
        "horizontal_crops_total": 0,
    }

    for sid in sorted(src_by_id.keys()):
        src = src_by_id[sid]
        sc = parsed_screening[sid]
        provisional_first_round = src.get("first_round_detections")

        base_identity = {
            "source_id": sid,
            "source_path": src["source_path"],
            "source_sha256": src["source_sha256"],
            "photo_sha256": src["source_sha256"],  # immutable original hash for selection continuity
            "provider": src.get("provider"),
            "collection_name": src.get("collection_name"),
            "batch_id": src.get("batch_id"),
            "restaurant_id": src.get("restaurant_id"),
            "photo_id": src.get("photo_id"),
            "namespaced_id": src.get("namespaced_id"),
            "split": src.get("split"),
            "source_repo_rel": src.get("source_repo_rel"),
        }

        if not sc["eligible_for_redetection"]:
            if sc["effective_action"] == "reject_non_menu":
                counts["rejected_non_menu"] += 1
            elif sc["effective_action"] == "reject_severe_distortion":
                counts["rejected_severe_distortion"] += 1
            else:
                counts["routed_to_review"] += 1

            # Ensure no stale derived oriented PNG remains for a now-rejected/review photo
            stale_png = _assert_within_subtree(oriented_dir / f"{sid}.png", oriented_dir)
            if stale_png.exists():
                stale_png.unlink()

            source_entries.append(
                {
                    **base_identity,
                    "screening": sc,
                    "normalization": None,
                    "cache_key": None,
                    "reused_cache": False,
                    "redetection": None,
                    "first_round_provisional_preserved": provisional_first_round is not None,
                    "first_round_detections_provisional": provisional_first_round,
                }
            )
            source_quality_rows.append(
                {
                    **base_identity,
                    "page_decision": sc["page_decision"],
                    "effective_decision": sc["effective_decision"],
                    "effective_action": sc["effective_action"],
                    "effective_reason": sc["effective_reason"],
                    "rotation_state": sc["rotation_state"],
                    "rotation_correction_cw_degrees": sc["rotation_correction_cw_degrees"],
                    "rotation_confidence": sc["rotation_confidence"],
                    "eligible_for_crop_labeling": False,
                }
            )
            if isinstance(provisional_first_round, list):
                for idx, pdet in enumerate(provisional_first_round):
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "crop_id": pdet.get("crop_id") or f"{sid}__provisional_{idx:03d}",
                            "stage": "first_round_provisional",
                            "eligible_for_training": False,
                            "exclusion_reason": f"parent_{sc['effective_action']}",
                        }
                    )
            continue

        cw_deg = int(sc["applied_rotation_cw_degrees"])
        if cw_deg != 0:
            counts["rotated_nonzero"] += 1

        derived_png = _assert_within_subtree(oriented_dir / f"{sid}.png", oriented_dir)
        effective_prompt_sha = sc.get("prompt_sha256") or prompt_info["prompt_sha256"]
        id_sig = _identity_signature(base_identity)

        # Check idempotent cache before re-normalizing / re-detecting
        prev_src = prev_sources_by_id.get(sid)
        reused_cache = False
        cache_invalidated_reason: str | None = None
        norm_info: dict[str, Any] | None = None
        cache_key: str | None = None

        if (
            prev_src is not None
            and prev_src.get("normalization") is not None
            and prev_src.get("cache_key")
            and derived_png.is_file()
        ):
            prev_norm = prev_src["normalization"]
            prev_redet = prev_src.get("redetection")
            disk_oriented_sha = sha256_file(derived_png)
            expected_cache_key = compute_stage_cache_key(
                source_sha256=src["source_sha256"],
                oriented_sha256=disk_oriented_sha,
                rotation_correction_cw_degrees=cw_deg,
                screening_schema_version=sc["schema_version"],
                prompt_sha256=effective_prompt_sha,
                detector_signature=det_sig,
                identity_signature=id_sig,
            )
            prev_crops = prev_crops_by_source.get(sid, [])

            # Verify expected per-source crop count & exact crop_id inventory (prevents all([]) false pass
            # when crops_manifest.json is missing/truncated for a previously non-zero crop source),
            # AND verify both display_sha256 and ctc_sha256 inside owned subtrees.
            inventory_matches = (
                isinstance(prev_redet, dict)
                and _is_strict_int(prev_redet.get("exported_crop_count"))
                and isinstance(prev_redet.get("expected_crop_ids"), list)
                and len(prev_crops) == int(prev_redet["exported_crop_count"])
                and [c.get("crop_id") for c in prev_crops] == list(prev_redet["expected_crop_ids"])
            )
            crops_intact = False
            if inventory_matches:
                crops_intact = True
                for c in prev_crops:
                    try:
                        disp_p = _assert_within_subtree(out_root / str(c["display_crop"]), display_dir)
                        ctc_p = _assert_within_subtree(out_root / str(c["ctc_crop"]), ctc_dir)
                    except (KeyError, ValueError):
                        crops_intact = False
                        break
                    disp_decl = c.get("display_sha256")
                    ctc_decl = c.get("ctc_sha256")
                    if (
                        not _is_valid_sha256(disp_decl)
                        or not _is_valid_sha256(ctc_decl)
                        or not disp_p.is_file()
                        or not ctc_p.is_file()
                        or sha256_file(disp_p) != disp_decl
                        or sha256_file(ctc_p) != ctc_decl
                    ):
                        crops_intact = False
                        break

            if (
                prev_src["cache_key"] == expected_cache_key
                and prev_norm.get("source_sha256") == src["source_sha256"]
                and prev_norm.get("oriented_sha256") == disk_oriented_sha
                and crops_intact
            ):
                reused_cache = True
                norm_info = prev_norm
                cache_key = expected_cache_key
                counts["reused_from_cache"] += 1
                source_crops = prev_crops
                redet_summary = prev_redet
                for c in source_crops:
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "oriented_sha256": norm_info["oriented_sha256"],
                            "rotation_correction_cw_degrees": cw_deg,
                            "crop_id": c["crop_id"],
                            "stage": "post_rotation_redetection",
                            "resolution_category": c.get("resolution_category"),
                            "orientation_flag": c.get("orientation_flag"),
                            "review_required": bool(c.get("review_required", False)),
                            "overlap_severity": c.get("overlap_severity"),
                            "eligible_for_training": not bool(c.get("review_required", False)),
                            "exclusion_reason": "major_core_overlap" if c.get("review_required") else None,
                        }
                    )
            else:
                cache_invalidated_reason = "cache_key_or_artifact_hash_changed"
                counts["cache_invalidated_rebuilt"] += 1

        if not reused_cache:
            norm_info = normalize_source_image(
                Path(src["source_path"]),
                derived_png,
                expected_source_sha256=src["source_sha256"],
                cw_degrees=cw_deg,
                source_id=sid,
            )
            cache_key = compute_stage_cache_key(
                source_sha256=norm_info["source_sha256"],
                oriented_sha256=norm_info["oriented_sha256"],
                rotation_correction_cw_degrees=cw_deg,
                screening_schema_version=sc["schema_version"],
                prompt_sha256=effective_prompt_sha,
                detector_signature=det_sig,
                identity_signature=id_sig,
            )
            # Clean any stale crop files for this source_id without glob metacharacter interpolation
            prefix = f"{sid}__line"
            for owned_dir in (display_dir, ctc_dir):
                for old_f in list(owned_dir.iterdir()):
                    if old_f.is_file() and old_f.name.startswith(prefix) and old_f.name.endswith(".png"):
                        _assert_within_subtree(old_f, owned_dir).unlink()

            # RE-RUN unchanged YOLO detector + line_crops.process on corrected pixels
            with Image.open(derived_png) as im_oriented:
                oriented_rgb = im_oriented.convert("RGB")
                raw_dets = evaluator.detect_rgb(oriented_rgb)
                ev = evaluate_detections_for_photo(oriented_rgb, raw_dets, rectify_crops=False)

                valid_raw = [d for d in raw_dets if len(d.get("points", [])) == 4]
                processed = (
                    process_lines(valid_raw, oriented_rgb.width, oriented_rgb.height)
                    if valid_raw
                    else {"crops": [], "decisions": [], "conflicts": [], "raw_count": 0, "processed_count": 0}
                )
                line_processing_records.append({"source_id": sid, "oriented_sha256": norm_info["oriented_sha256"], **processed})

                ev_by_id = {r["crop_id"]: r for r in ev["crop_records"]}
                source_crops = []
                line_idx = 0
                for item in processed["crops"]:
                    ev_rec = ev_by_id.get(item["id"], {})
                    res_cat = ev_rec.get("category", "too_small")
                    keep_for_canvas = (res_cat == "accepted") or (pack_borderline and res_cat == "borderline")
                    is_vert = bool(int(item["orientation_flag"]) == 1)
                    ori_flag = 1 if is_vert else 0

                    # Map oriented polygons back to immutable EXIF-upright source coordinate frame
                    src_core_poly = map_oriented_to_source_points(
                        item["core"],
                        norm_info["exif_upright_width"],
                        norm_info["exif_upright_height"],
                        cw_deg,
                    )
                    src_crop_poly = map_oriented_to_source_points(
                        item["crop_polygon"],
                        norm_info["exif_upright_width"],
                        norm_info["exif_upright_height"],
                        cw_deg,
                    )

                    if not keep_for_canvas:
                        crop_quality_rows.append(
                            {
                                **base_identity,
                                "oriented_sha256": norm_info["oriented_sha256"],
                                "rotation_correction_cw_degrees": cw_deg,
                                "crop_id": f"{sid}__{item['id']}",
                                "stage": "post_rotation_redetection",
                                "resolution_category": res_cat,
                                "orientation_flag": ori_flag,
                                "eligible_for_training": False,
                                "exclusion_reason": f"resolution_{res_cat}",
                            }
                        )
                        continue

                    line_idx += 1
                    crop_id = f"{sid}__line{line_idx:02d}"
                    display_rel = f"crops_display/{crop_id}.png"
                    ctc_rel = f"crops_ctc/{crop_id}.png"

                    # Display crop: upright for VLM contact sheets (vertical column stays upright)
                    disp_path = _assert_within_subtree(out_root / display_rel, display_dir)
                    disp_im = _extract_upright_display_crop(oriented_rgb, item["crop_polygon"], is_vert)
                    disp_im.save(disp_path, format="PNG", compress_level=3)
                    display_sha = sha256_file(disp_path)

                    # CTC crop: `rectify` reads along reading axis (applies single CCW step for flag1)
                    ctc_path = _assert_within_subtree(out_root / ctc_rel, ctc_dir)
                    strip_im = rectify(oriented_rgb, item["crop_polygon"])
                    ctc_im, ctc_meta = recognition_input(strip_im)
                    ctc_im.save(ctc_path, format="PNG", compress_level=3)
                    ctc_sha = sha256_file(ctc_path)

                    crop_rec = {
                        **base_identity,
                        "crop_id": crop_id,
                        "source_menu": sid,
                        "source_image": Path(src["source_path"]).name,
                        "oriented_image_rel": f"oriented_sources/{sid}.png",
                        "oriented_sha256": norm_info["oriented_sha256"],
                        "rotation_correction_cw_degrees": cw_deg,
                        "cache_key": cache_key,
                        "detector_class": item["label"],
                        "confidence": round(float(item["confidence"]), 4),
                        "is_vertical": is_vert,
                        "orientation_flag": ori_flag,
                        "display_crop": display_rel,
                        "display_sha256": display_sha,
                        "ctc_crop": ctc_rel,
                        "ctc_sha256": ctc_sha,
                        "display_size": [disp_im.width, disp_im.height],
                        "ctc_size": [ctc_im.width, ctc_im.height],
                        "resolution_category": res_cat,
                        "core_short_px": ev_rec.get("core_short_px"),
                        "core_long_px": ev_rec.get("core_long_px"),
                        "obb_polygon": item["core"],
                        "padded_polygon": item["crop_polygon"],
                        "source_frame_core_polygon": src_core_poly,
                        "source_frame_crop_polygon": src_crop_poly,
                        "source_ids": item["source_ids"],
                        "padding_scale": round(float(item["padding_scale"]), 4),
                        "review_required": bool(item.get("review_required", False)),
                        "legacy_review_required": bool(item.get("legacy_review_required", False)),
                        "overlap_severity": item.get("overlap_severity", "clear"),
                        "minor_overlap_allowed": bool(item.get("minor_overlap_allowed", False)),
                        "minor_overlap_policy_version": item.get("minor_overlap_policy_version"),
                        "overlap_source_ids": item.get("overlap_source_ids", []),
                        **ctc_meta,
                    }
                    source_crops.append(crop_rec)
                    crop_quality_rows.append(
                        {
                            **base_identity,
                            "oriented_sha256": norm_info["oriented_sha256"],
                            "rotation_correction_cw_degrees": cw_deg,
                            "crop_id": crop_id,
                            "stage": "post_rotation_redetection",
                            "resolution_category": res_cat,
                            "orientation_flag": ori_flag,
                            "review_required": crop_rec["review_required"],
                            "overlap_severity": crop_rec["overlap_severity"],
                            "eligible_for_training": not crop_rec["review_required"],
                            "exclusion_reason": "major_core_overlap" if crop_rec["review_required"] else None,
                        }
                    )

            redet_summary = {
                "photo_accepted_after_redetection": bool(ev["photo_accepted"]),
                "decision_reason": ev["decision_reason"],
                "raw_detection_count": ev["raw_detection_count"],
                "processed_line_count": ev["processed_line_count"],
                "counts": ev["counts"],
                "exported_crop_count": len(source_crops),
                "expected_crop_ids": [c["crop_id"] for c in source_crops],
            }

        counts["approved_redetected"] += 1
        for c in source_crops:
            all_crops.append(c)
            counts["eligible_crops_total"] += 1
            if c["orientation_flag"] == 1:
                counts["vertical_crops_total"] += 1
            else:
                counts["horizontal_crops_total"] += 1

        source_entries.append(
            {
                **base_identity,
                "screening": sc,
                "normalization": norm_info,
                "cache_key": cache_key,
                "reused_cache": reused_cache,
                "cache_invalidated_reason": cache_invalidated_reason,
                "redetection": redet_summary,
                "first_round_provisional_preserved": provisional_first_round is not None,
                "first_round_detections_provisional": provisional_first_round,
            }
        )
        source_quality_rows.append(
            {
                **base_identity,
                "oriented_sha256": norm_info["oriented_sha256"],
                "page_decision": sc["page_decision"],
                "effective_decision": sc["effective_decision"],
                "effective_action": sc["effective_action"],
                "effective_reason": sc["effective_reason"],
                "rotation_state": sc["rotation_state"],
                "rotation_correction_cw_degrees": cw_deg,
                "rotation_confidence": sc["rotation_confidence"],
                "eligible_for_crop_labeling": True,
                "exported_crop_count": len(source_crops),
            }
        )

    # Write crops_manifest.json, line_processing.json, source_quality.jsonl, crop_quality.jsonl, orientation_manifest.json
    crops_manifest = {
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "screening_schema_version": SCREENING_SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "detector_signature": det_sig,
        "total_crops": len(all_crops),
        "crops": all_crops,
    }
    write_json_atomic(out_root / "crops_manifest.json", crops_manifest)
    write_json_atomic(out_root / "line_processing.json", {"sources": line_processing_records})

    sq_path = out_root / "source_quality.jsonl"
    sq_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in source_quality_rows),
        encoding="utf-8",
    )
    cq_path = out_root / "crop_quality.jsonl"
    cq_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in crop_quality_rows),
        encoding="utf-8",
    )

    # Pack contact-sheet canvases from regenerated crops (or write empty canvas manifest when 0 eligible crops)
    if all_crops:
        canvas_manifest = pack_canvases(
            all_crops,
            out_root,
            items_per_canvas=items_per_canvas,
            separate_vertical=separate_vertical,
            include_hints=False,
        )
    else:
        canvas_manifest = {
            "total_crops": 0,
            "total_canvases": 0,
            "items_per_canvas": items_per_canvas,
            "separate_vertical": separate_vertical,
            "canvases": [],
        }
        write_json_atomic(out_root / "canvas_manifest.json", canvas_manifest)

    orientation_manifest = {
        "schema_version": NORMALIZATION_SCHEMA_VERSION,
        "screening_schema_version": SCREENING_SCHEMA_VERSION,
        "prompt_sha256": prompt_info["prompt_sha256"],
        "confidence_threshold": float(confidence_threshold),
        "generated_at_utc": _utc_now(),
        "detector_signature": det_sig,
        "counts": counts,
        "canvas_summary": {
            "total_crops": canvas_manifest["total_crops"],
            "total_canvases": canvas_manifest["total_canvases"],
        },
        "sources": source_entries,
    }
    write_json_atomic(existing_manifest_path, orientation_manifest)
    return orientation_manifest
