"""Source-page VLM screening and lossless, provenance-preserving orientation normalization."""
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

from src.data.source_image_io import load_exif_transposed_rgb, sha256_file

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
