"""Versioned recognition manifest schema, legacy adapters, and central CTC preflight validation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.recognition.data import minimum_ctc_steps, output_length
from src.recognition.label_normalization import normalize_digits, normalize_parentheses

SCHEMA_VERSION = "recognition_manifest_v1"
SUPPORTED_BUCKETS = (64, 128, 256, 384, 512)


def _is_strict_int(value: Any) -> bool:
    """Return True iff `value` is an exact integer (rejects bool, float like 0.5, str, None)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_text(text: str) -> str:
    """Apply canonical full-width digit and ASCII parenthesis normalization."""
    return normalize_parentheses(normalize_digits(text))


def ctc_min_frames(canonical_text: str) -> int:
    """Minimum output frames required by CTC for a canonical target string."""
    return minimum_ctc_steps(canonical_text)


def model_output_frames(valid_width: int, width_stride: int = 4) -> int:
    """Actual output sequence length T for a given valid image width and model width stride."""
    if not _is_strict_int(width_stride) or width_stride <= 0:
        raise ValueError(f"width_stride must be a positive integer, got {width_stride!r}")
    if not _is_strict_int(valid_width) or valid_width <= 0:
        raise ValueError(f"valid_width must be a positive integer, got {valid_width!r}")
    if width_stride == 4:
        return output_length(valid_width)
    return (valid_width + width_stride - 1) // width_stride


def min_valid_width_for_ctc(
    canonical_text: str,
    *,
    width_stride: int = 4,
    min_width: int = 16,
    max_width: int = 512,
    safety_frames: int = 1,
) -> int:
    """Compute minimum valid image width guaranteeing `model_output_frames(w) >= ctc_min_frames(text)`."""
    req_frames = ctc_min_frames(canonical_text)
    if req_frames == 0:
        return min_width
    req_w = (req_frames + max(0, safety_frames)) * width_stride
    return min(max_width, max(min_width, req_w))


def choose_bucket(valid_width: int, buckets: tuple[int, ...] = SUPPORTED_BUCKETS) -> int:
    """Select smallest supported bucket >= valid_width."""
    for b in sorted(buckets):
        if valid_width <= b:
            return b
    return max(buckets)


def make_manifest_record(
    *,
    record_id: str,
    original_text: str,
    canonical_text: str | None = None,
    image_rel: str | None = None,
    image_sha256: str | None = None,
    native_width: int | None = None,
    native_height: int | None = None,
    physical_width: int | None = None,
    physical_height: int | None = None,
    valid_width: int | None = None,
    bucket: int | None = None,
    orientation_flag: int = 0,
    split: str = "train",
    source: str = "unknown",
    parent_id: str | None = None,
    provider: str = "generic",
    stream: str = "positive",
    kl_mask: bool = False,
    is_negative: bool = False,
    negative_verified: bool = False,
    negative_verification_source: str | None = None,
    render_seed: int | None = None,
    font_name: str | None = None,
    recipe_version: str | None = None,
    width_adjustment: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a schema-v1 recognition manifest record without silently coercing invalid numeric fields."""
    orig = str(original_text)
    canon = canonicalize_text(orig) if canonical_text is None else str(canonical_text)
    if is_negative:
        kl_mask = False
    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_id": str(record_id),
        "original_text": orig,
        "canonical_text": canon,
        "image_rel": image_rel,
        "image_sha256": image_sha256,
        "native_width": native_width,
        "native_height": native_height,
        "physical_width": physical_width,
        "physical_height": physical_height,
        "valid_width": valid_width,
        "bucket": bucket,
        "orientation_flag": orientation_flag,  # kept raw so preflight catches floats/bools/invalid ints
        "split": str(split),
        "source": str(source),
        "parent_id": parent_id,
        "provider": str(provider),
        "stream": str(stream),
        "kl_mask": bool(kl_mask),
        "is_negative": bool(is_negative),
        "negative_verified": bool(negative_verified),
        "negative_verification_source": negative_verification_source,
        "render_seed": render_seed,
        "font_name": font_name,
        "recipe_version": recipe_version,
        "width_adjustment": width_adjustment,
    }
    if extra:
        rec["extra"] = dict(extra)
    return rec


def adapt_legacy_record(raw: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Adapt legacy V60-V75 or Retty300 manifest dicts into schema-v1 without mutating labels or guessing verification."""
    if raw.get("schema_version") == SCHEMA_VERSION:
        return dict(raw)

    rec_id = str(
        raw.get("record_id")
        or raw.get("crop_id")
        or raw.get("spec_id")
        or raw.get("id")
        or f"legacy_{index:07d}"
    )
    orig = raw.get("original_text", raw.get("text", raw.get("canonical_text", "")))
    canon = raw.get("canonical_text", canonicalize_text(str(orig)))
    is_neg = bool(raw.get("is_negative", False))

    if "orientation_flag" in raw and raw["orientation_flag"] is not None:
        ori = raw["orientation_flag"]  # preserve raw type so preflight rejects 0.5 / True / "0"
    elif "is_vertical" in raw:
        ori = 1 if bool(raw["is_vertical"]) else 0
    else:
        ori = 0

    img_rel = raw.get("image_rel") or raw.get("rel_path")
    vw = raw.get("valid_width")
    bkt = raw.get("bucket", raw.get("canvas"))
    if bkt is None and _is_strict_int(vw) and vw > 0:
        bkt = choose_bucket(vw)

    # NEVER infer negative_verified solely from a stream name! Require explicit verification evidence.
    has_explicit_verdict = raw.get("vlm_verdict") == "TEXT_FREE_OK" and bool(raw.get("vlm_verified_by"))
    neg_verified = bool(raw.get("negative_verified", False) or has_explicit_verdict)
    neg_ver_src = (
        raw.get("negative_verification_source")
        or (str(raw.get("vlm_verified_by")) if has_explicit_verdict else None)
    )

    rec = make_manifest_record(
        record_id=rec_id,
        original_text=str(orig),
        canonical_text=str(canon),
        image_rel=str(img_rel) if img_rel is not None else None,
        image_sha256=raw.get("image_sha256") or raw.get("sha256"),
        native_width=raw.get("native_width", raw.get("width")),
        native_height=raw.get("native_height", raw.get("height")),
        physical_width=raw.get("physical_width", bkt),
        physical_height=raw.get("physical_height", 64 if img_rel else None),
        valid_width=vw,
        bucket=bkt,
        orientation_flag=ori,
        split=str(raw.get("split", "train")),
        source=str(raw.get("source", raw.get("stream", "legacy"))),
        parent_id=raw.get("parent_id", raw.get("restaurant_id")),
        provider=str(raw.get("provider", "legacy")),
        stream=str(raw.get("stream", "legacy")),
        kl_mask=bool(raw.get("kl_mask", False)) and not is_neg,
        is_negative=is_neg,
        negative_verified=neg_verified,
        negative_verification_source=neg_ver_src,
        render_seed=raw.get("render_seed", raw.get("seed")),
        font_name=raw.get("font_name", raw.get("font_override")),
        recipe_version=raw.get("recipe_version", "legacy_adapted"),
        width_adjustment=raw.get("width_adjustment"),
    )
    for opt_k in ("crop_x0", "crop_x1", "aug_mode", "mask_rel", "aux_mask_rel"):
        if raw.get(opt_k) is not None:
            rec[opt_k] = raw[opt_k]
    return rec


def load_manifest_records(path: Path) -> list[dict[str, Any]]:
    """Load JSONL manifest and normalize every record to schema-v1."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        out.append(adapt_legacy_record(json.loads(line), index=idx))
    return out


def write_manifest_records(path: Path, records: list[dict[str, Any]]) -> str:
    """Atomically write schema-v1 JSONL manifest and return its content SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_manifest_content_hash(records: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over all training-affecting record content (not just record count)."""
    h = hashlib.sha256()
    for r in records:
        key_payload = {
            "record_id": r.get("record_id"),
            "canonical_text": r.get("canonical_text"),
            "image_rel": r.get("image_rel"),
            "image_sha256": r.get("image_sha256"),
            "valid_width": r.get("valid_width"),
            "physical_width": r.get("physical_width"),
            "physical_height": r.get("physical_height"),
            "bucket": r.get("bucket"),
            "orientation_flag": r.get("orientation_flag"),
            "stream": r.get("stream"),
            "kl_mask": r.get("kl_mask"),
            "is_negative": r.get("is_negative"),
            "negative_verified": r.get("negative_verified"),
            "recipe_version": r.get("recipe_version"),
        }
        h.update(json.dumps(key_payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class PreflightReport:
    valid: bool
    evidence_type: str
    total_records: int
    positive_records: int
    negative_records: int
    kl_eligible_records: int
    measured_image_count: int
    deduced_only_count: int
    sha256_verified_count: int
    max_min_ctc_frames: int
    width_adjusted_count: int
    error_counts: dict[str, int] = field(default_factory=dict)
    offenders: list[dict[str, Any]] = field(default_factory=list)
    stream_counts: dict[str, int] = field(default_factory=dict)
    orientation_counts: dict[str, int] = field(default_factory=dict)
    manifest_content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "evidence_type": self.evidence_type,
            "total_records": self.total_records,
            "positive_records": self.positive_records,
            "negative_records": self.negative_records,
            "kl_eligible_records": self.kl_eligible_records,
            "measured_image_count": self.measured_image_count,
            "deduced_only_count": self.deduced_only_count,
            "sha256_verified_count": self.sha256_verified_count,
            "max_min_ctc_frames": self.max_min_ctc_frames,
            "width_adjusted_count": self.width_adjusted_count,
            "error_counts": dict(self.error_counts),
            "offenders": list(self.offenders),
            "stream_counts": dict(self.stream_counts),
            "orientation_counts": dict(self.orientation_counts),
            "manifest_content_hash": self.manifest_content_hash,
        }


def _resolve_image_path(images_root: Path, image_rel: str) -> Path:
    p = Path(image_rel)
    if p.is_absolute():
        return p
    cand = images_root / p
    if cand.is_file():
        return cand
    alt = images_root.parent / p
    if alt.is_file():
        return alt
    return cand


def validate_manifest_preflight(
    records: list[dict[str, Any]],
    char_to_id: dict[str, int],
    *,
    images_root: Path | None = None,
    width_stride: int = 4,
    target_height: int = 64,
    max_width: int = 512,
    check_images: bool = True,
    verify_image_sha256: bool = True,
    allow_duplicate_record_ids: bool = False,
    strict_negative_verification: bool = True,
    source_char_to_id: dict[str, int] | None = None,
    num_model_outputs: int | None = None,
    max_offenders: int = 50,
    raise_on_error: bool = False,
) -> PreflightReport:
    """Validate EVERY manifest record for geometry, CTC capacity, vocab/IDs, duplicates, hashes, and negative invariants."""
    errors: Counter[str] = Counter()
    offenders: list[dict[str, Any]] = []
    streams: Counter[str] = Counter()
    oris: Counter[str] = Counter()

    def _add_err(code: str, rec_id: str, detail: str) -> None:
        errors[code] += 1
        if len(offenders) < max_offenders:
            offenders.append({"code": code, "record_id": rec_id, "detail": detail})

    # 1. Strict vocabulary / head compatibility checks (contiguous unique positive IDs 1..V)
    vocab_vals = list(char_to_id.values())
    if not all(_is_strict_int(v) for v in vocab_vals):
        _add_err("non_integer_vocab_id", "__vocab__", "char_to_id contains non-integer IDs")
    else:
        if any(v <= 0 for v in vocab_vals):
            _add_err("blank_or_nonpositive_vocab_id", "__vocab__", "char_to_id maps a character to <= 0 (blank is 0)")
        if len(set(vocab_vals)) != len(vocab_vals):
            _add_err("duplicate_vocab_id", "__vocab__", "char_to_id contains duplicate class IDs")
        elif vocab_vals and set(vocab_vals) != set(range(1, len(vocab_vals) + 1)):
            _add_err("non_contiguous_vocab_ids", "__vocab__", f"expected contiguous 1..{len(vocab_vals)}")

    if num_model_outputs is not None and len(char_to_id) + 1 != num_model_outputs:
        _add_err(
            "vocab_head_size_mismatch",
            "__vocab__",
            f"len(char_to_id)+1={len(char_to_id)+1} != num_model_outputs={num_model_outputs}",
        )
    if source_char_to_id is not None:
        for ch, sid in source_char_to_id.items():
            if char_to_id.get(ch) != sid:
                _add_err(
                    "vocab_prefix_mismatch",
                    "__vocab__",
                    f"source char {ch!r} id={sid} != target id={char_to_id.get(ch)}",
                )
                break

    pos_count = neg_count = kl_count = measured_count = deduced_count = sha_checked_count = width_adj_count = 0
    max_mctc = 0
    max_frames = model_output_frames(max_width, width_stride)
    seen_record_ids: set[str] = set()
    sha_cache: dict[Path, str] = {}

    for idx, raw in enumerate(records):
        r = adapt_legacy_record(raw, index=idx)
        rid = str(r["record_id"])
        if not allow_duplicate_record_ids:
            if rid in seen_record_ids:
                _add_err("duplicate_record_id", rid, f"duplicate record_id={rid!r}")
            seen_record_ids.add(rid)

        streams[str(r.get("stream", "unknown"))] += 1
        ori = r.get("orientation_flag")
        if not _is_strict_int(ori) or ori not in (0, 1):
            _add_err("invalid_orientation_flag", rid, f"orientation_flag={ori!r} must be exact int 0 or 1")
        else:
            oris[str(ori)] += 1

        is_neg = bool(r.get("is_negative", False))
        canon = str(r.get("canonical_text", ""))
        kl_mask = bool(r.get("kl_mask", False))
        if kl_mask:
            kl_count += 1
        if isinstance(r.get("width_adjustment"), dict) and r["width_adjustment"].get("applied"):
            width_adj_count += 1

        if is_neg:
            neg_count += 1
            if canon != "":
                _add_err("negative_nonempty_text", rid, f"negative record has non-empty text={canon!r}")
            if strict_negative_verification and not bool(r.get("negative_verified", False)):
                _add_err("unverified_negative_record", rid, "is_negative=True without explicit negative_verified=True")
            if kl_mask:
                _add_err("negative_kl_mask_true", rid, "verified blank negative must not enable teacher KL")
        else:
            pos_count += 1
            if canon == "":
                _add_err("positive_empty_text", rid, "positive record has empty canonical_text")
            else:
                oov_chars = [c for c in canon if c not in char_to_id]
                if oov_chars:
                    _add_err("oov_character", rid, f"OOV chars={oov_chars[:5]}")
                else:
                    ids = [char_to_id[c] for c in canon]
                    if any((not _is_strict_int(i) or i <= 0) for i in ids):
                        _add_err("blank_or_invalid_id_in_target", rid, f"invalid ids in {ids[:8]}")
                mctc = ctc_min_frames(canon)
                if mctc > max_mctc:
                    max_mctc = mctc
                if mctc > max_frames:
                    _add_err(
                        "ctc_exceeds_max_width_capacity",
                        rid,
                        f"min_ctc_frames={mctc} > max_frames={max_frames} (max_width={max_width})",
                    )

        # Strict numeric dimension validation BEFORE any int coercion
        vw = r.get("valid_width")
        phys_w = r.get("physical_width")
        phys_h = r.get("physical_height")
        bkt = r.get("bucket")

        dim_err = False
        if vw is not None and not _is_strict_int(vw):
            _add_err("non_integer_valid_width", rid, f"valid_width={vw!r} must be exact int")
            dim_err = True
        if phys_w is not None and not _is_strict_int(phys_w):
            _add_err("non_integer_physical_width", rid, f"physical_width={phys_w!r} must be exact int")
            dim_err = True
        if phys_h is not None and not _is_strict_int(phys_h):
            _add_err("non_integer_physical_height", rid, f"physical_height={phys_h!r} must be exact int")
            dim_err = True
        if bkt is not None and not _is_strict_int(bkt):
            _add_err("non_integer_bucket", rid, f"bucket={bkt!r} must be exact int")
            dim_err = True
        if dim_err:
            continue

        if check_images and images_root is not None:
            img_rel = r.get("image_rel")
            if not img_rel:
                _add_err("missing_image_rel", rid, "check_images=True but image_rel is missing")
                continue
            img_path = _resolve_image_path(images_root, str(img_rel))
            if not img_path.is_file():
                _add_err("missing_image_file", rid, f"file not found: {img_path}")
                continue
            try:
                with Image.open(img_path) as im:
                    actual_w, actual_h = im.size
            except Exception as exc:
                _add_err("unreadable_image_file", rid, f"{img_path}: {exc}")
                continue
            measured_count += 1

            expected_sha = r.get("image_sha256")
            if verify_image_sha256 and expected_sha:
                actual_sha = sha_cache.get(img_path)
                if actual_sha is None:
                    actual_sha = _file_sha256(img_path)
                    sha_cache[img_path] = actual_sha
                sha_checked_count += 1
                if actual_sha != str(expected_sha):
                    _add_err("image_sha256_mismatch", rid, f"expected {expected_sha}, got {actual_sha}")

            is_vslice = r.get("crop_x1") is not None
            if is_vslice:
                cx0 = int(r.get("crop_x0", 0))
                cx1 = int(r["crop_x1"])
                if cx0 < 0 or cx1 <= cx0 or cx1 > actual_w:
                    _add_err("invalid_virtual_slice", rid, f"crop_x0={cx0}, crop_x1={cx1} out of parent actual_w={actual_w}")
                eff_w = int(bkt if bkt is not None else (phys_w if phys_w is not None else (cx1 - cx0)))
            else:
                eff_w = actual_w

            if actual_h != target_height:
                _add_err("invalid_image_height", rid, f"actual_h={actual_h} != target_height={target_height}")
            if eff_w <= 0 or eff_w > max_width:
                _add_err("invalid_physical_width", rid, f"actual_w={eff_w} out of bounds (1..{max_width})")
            if vw is None:
                _add_err("missing_valid_width", rid, "valid_width is None")
                continue
            if vw <= 0 or vw > eff_w:
                _add_err("valid_width_exceeds_physical", rid, f"valid_width={vw} not in 1..actual_w({eff_w})")
            if phys_w is not None and phys_w != eff_w:
                _add_err("physical_width_header_mismatch", rid, f"manifest physical_width={phys_w} != actual_w={eff_w}")
            if phys_h is not None and phys_h != actual_h:
                _add_err("physical_height_header_mismatch", rid, f"manifest physical_height={phys_h} != actual_h={actual_h}")
            if bkt is not None and bkt != eff_w:
                _add_err("bucket_physical_width_mismatch", rid, f"bucket={bkt} != actual_w={eff_w}")
            if vw > 0:
                vt = model_output_frames(vw, width_stride)
                if not is_neg and canon:
                    mctc = ctc_min_frames(canon)
                    if vt < mctc:
                        _add_err(
                            "ctc_insufficient_valid_T",
                            rid,
                            f"valid_T={vt} (valid_width={vw}) < min_ctc_frames={mctc} for text={canon!r}",
                        )
        else:
            deduced_count += 1
            if vw is not None:
                if vw <= 0 or vw > max_width:
                    _add_err("invalid_valid_width", rid, f"valid_width={vw} out of bounds (1..{max_width})")
                if phys_w is not None and vw > phys_w:
                    _add_err("valid_width_exceeds_physical", rid, f"valid_width={vw} > physical_width={phys_w}")
                if bkt is not None and phys_w is not None and bkt != phys_w:
                    _add_err("bucket_physical_width_mismatch", rid, f"bucket={bkt} != physical_width={phys_w}")
                if bkt is not None and vw > bkt:
                    _add_err("valid_width_exceeds_bucket", rid, f"valid_width={vw} > bucket={bkt}")
                if vw > 0 and not is_neg and canon:
                    vt = model_output_frames(vw, width_stride)
                    mctc = ctc_min_frames(canon)
                    if vt < mctc:
                        _add_err(
                            "ctc_insufficient_valid_T",
                            rid,
                            f"valid_T={vt} (valid_width={vw}) < min_ctc_frames={mctc} for text={canon!r}",
                        )

    if measured_count > 0 and deduced_count == 0:
        evidence = "measured_image_dimensions"
    elif measured_count == 0:
        evidence = "deduced_formula_lower_bound"
    else:
        evidence = "mixed_measured_and_deduced"

    report = PreflightReport(
        valid=(sum(errors.values()) == 0),
        evidence_type=evidence,
        total_records=len(records),
        positive_records=pos_count,
        negative_records=neg_count,
        kl_eligible_records=kl_count,
        measured_image_count=measured_count,
        deduced_only_count=deduced_count,
        sha256_verified_count=sha_checked_count,
        max_min_ctc_frames=max_mctc,
        width_adjusted_count=width_adj_count,
        error_counts=dict(errors),
        offenders=offenders,
        stream_counts=dict(streams),
        orientation_counts=dict(oris),
        manifest_content_hash=compute_manifest_content_hash(records),
    )
    if raise_on_error and not report.valid:
        raise ValueError(
            f"Manifest preflight failed with {sum(errors.values())} error(s): "
            f"{dict(errors)}; sample_offenders={offenders[:5]}"
        )
    return report
