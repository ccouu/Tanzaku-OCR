"""Mandatory new-CTC-character curriculum gate, provenance ledger, and Stage A/B receipt verification.

Standing rule (default for all automated menu recognition training):
1. New characters are detected ONLY from complete TRAIN-only VLM CTC labels (never culinary LLM
   term lists, trie membership, offline dictionaries, or held-out val/test labels).
2. Any TRAIN crop whose canonical CTC label contains a character absent from the source
   checkpoint's matching CTC vocabulary is quarantined as `new_character_pending` and MUST NOT
   enter ordinary mixed replay or Stage A's old-replay stream.
3. Stage A (4 full epochs by default) trains ONLY the newly introduced/selected classifier rows
   and biases with targeted positive synthetics + source-known replay + 5% verified blanks while
   freezing all student modules, old/blank rows, BN affine, and all 147 BN running-stat buffers.
   Stage A publishes a checksummed `stage_a_receipt.json` proving frozen invariants, nonzero
   updates on all new rows, and per-epoch synthetic coverage.
4. Stage B (2 full epochs by default, all student weights including BN affine learn, ONLY 147 BN
   running-stat buffers frozen) may consume the staged affected real TRAIN crops ONLY when a
   valid, matching `stage_a_receipt.json` is verified against Stage B's exact A-final RAW source
   and target vocabulary, and Stage B maintains mandatory positive synthetic coverage of every
   newly added character.
5. If zero TRAIN-only new characters are discovered, an explicit `no_new_characters` ledger
   records that Stage A is legitimately skipped and Stage B proceeds directly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import unicodedata

from src.recognition.checkpointing import sha256_file
from src.recognition.manifest_schema import canonicalize_text
from src.recognition.render.unified_renderer import discover_fonts, scan_font_cmaps
from src.recognition.vocabulary import extend_vocabulary

LEDGER_SCHEMA_VERSION = "new_character_ledger_v1"
STAGE_A_RECEIPT_VERSION = "new_character_stage_a_receipt_v1"
STAGE_B_RECEIPT_VERSION = "new_character_stage_b_receipt_v1"
ALLOWED_LABEL_SOURCES = frozenset({"complete_vlm_ctc_labels_train_only"})


def _canonical_json_sha256(payload: dict[str, Any], *, exclude_keys: tuple[str, ...] = ()) -> str:
    clean = {k: v for k, v in payload.items() if k not in exclude_keys}
    raw = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_printable_ocr_char(ch: str) -> bool:
    if not ch or len(ch) != 1 or ch.isspace():
        return False
    cat = unicodedata.category(ch)
    if cat.startswith(("C", "Z")):
        return False
    return True


def build_new_character_ledger(
    train_records: list[dict[str, Any]],
    *,
    source_vocab: dict[str, Any],
    source_vocab_sha256: str,
    source_ckpt_sha256: str,
    fonts_dir: Path | None = None,
    supported_chars_override: set[str] | None = None,
    label_source: str = "complete_vlm_ctc_labels_train_only",
    required_stage_a_epochs: int = 4,
    min_synth_per_char_per_epoch: int = 100,
    out_ledger_path: Path | None = None,
    out_target_vocab_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Detect TRAIN-only missing CTC characters and build a provenance-bearing curriculum ledger.

    Returns `(ledger_dict, target_vocab_dict)`.
    """
    if label_source not in ALLOWED_LABEL_SOURCES:
        raise ValueError(
            f"Forbidden label_source={label_source!r}: new-character detection MUST use complete "
            f"TRAIN-only VLM CTC labels ({sorted(ALLOWED_LABEL_SOURCES)}), never LLM terms or trie."
        )

    # Strictly enforce TRAIN-only records (held-out val/test labels may NEVER add IDs or shape targets)
    non_train = [r.get("record_id", "<unknown>") for r in train_records if str(r.get("split", "train")).lower() != "train"]
    if non_train:
        raise ValueError(
            f"build_new_character_ledger received {len(non_train)} non-TRAIN records (e.g. {non_train[:5]}). "
            "Held-out val/test labels cannot add vocabulary IDs or shape synthetic targets."
        )

    src_c2i = dict(source_vocab["char_to_id"])
    missing_counts: dict[str, int] = {}
    missing_record_map: dict[str, list[str]] = {}
    for rec in train_records:
        if rec.get("is_negative", False):
            continue
        rid = str(rec.get("record_id") or rec.get("crop_id") or "")
        canon = canonicalize_text(str(rec.get("canonical_text", rec.get("original_text", ""))))
        for ch in canon:
            if ch not in src_c2i:
                missing_counts[ch] = missing_counts.get(ch, 0) + 1
                missing_record_map.setdefault(ch, []).append(rid)

    # Font support audit
    font_support: dict[str, list[str]] = {}
    if supported_chars_override is not None:
        for ch in missing_counts:
            font_support[ch] = ["override_supported"] if (ch in supported_chars_override and _is_printable_ocr_char(ch)) else []
    elif fonts_dir is not None and missing_counts:
        font_paths = discover_fonts(Path(fonts_dir))
        cmaps = scan_font_cmaps(font_paths, list(missing_counts.keys()))
        for ch in missing_counts:
            if _is_printable_ocr_char(ch):
                font_support[ch] = [Path(fp).name for fp in font_paths if ord(ch) in cmaps[fp]]
            else:
                font_support[ch] = []
    else:
        for ch in missing_counts:
            font_support[ch] = ["printable_assumed"] if _is_printable_ocr_char(ch) else []

    supported_new_chars = sorted([ch for ch in missing_counts if font_support.get(ch)], key=ord)
    quarantined_chars = sorted([ch for ch in missing_counts if not font_support.get(ch)], key=ord)
    supported_set = set(supported_new_chars)
    quarantined_set = set(quarantined_chars)

    if supported_new_chars:
        target_vocab, added_chars = extend_vocabulary(source_vocab, supported_new_chars)
        assert added_chars == supported_new_chars
    else:
        target_vocab = json.loads(json.dumps(source_vocab, ensure_ascii=False))
        added_chars = []

    tgt_c2i = target_vocab["char_to_id"]
    added_ids = [int(tgt_c2i[ch]) for ch in added_chars]

    # Classify affected TRAIN records (pending vs quarantined) with provenance hashes
    pending_records: list[dict[str, Any]] = []
    quarantined_records: list[dict[str, Any]] = []
    for rec in train_records:
        if rec.get("is_negative", False):
            continue
        rid = str(rec.get("record_id") or rec.get("crop_id") or "")
        canon = canonicalize_text(str(rec.get("canonical_text", rec.get("original_text", ""))))
        hit_q = sorted({ch for ch in canon if ch in quarantined_set}, key=ord)
        hit_s = sorted({ch for ch in canon if ch in supported_set}, key=ord)
        if hit_q:
            quarantined_records.append({
                "record_id": rid,
                "image_sha256": str(rec.get("image_sha256", "")),
                "source": str(rec.get("source", "")),
                "original_text": str(rec.get("original_text", "")),
                "canonical_text": canon,
                "quarantined_chars": hit_q,
                "curriculum_status": "quarantined_unsupported_glyph",
            })
        elif hit_s:
            pending_records.append({
                "record_id": rid,
                "image_sha256": str(rec.get("image_sha256", "")),
                "source": str(rec.get("source", "")),
                "original_text": str(rec.get("original_text", "")),
                "canonical_text": canon,
                "new_chars": hit_s,
                "curriculum_status": "new_character_pending",
            })

    if out_target_vocab_path is not None:
        out_target_vocab_path.parent.mkdir(parents=True, exist_ok=True)
        out_target_vocab_path.write_text(json.dumps(target_vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        target_vocab_sha = sha256_file(out_target_vocab_path)
    else:
        target_vocab_sha = _canonical_json_sha256(target_vocab)

    stage_a_required = len(added_chars) > 0
    ledger: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "label_source": label_source,
        "status": "new_characters_pending" if stage_a_required else "no_new_characters",
        "stage_a_required": stage_a_required,
        "required_stage_a_epochs": int(required_stage_a_epochs) if stage_a_required else 0,
        "min_synth_per_char_per_epoch": int(min_synth_per_char_per_epoch),
        "source_ckpt_sha256": source_ckpt_sha256,
        "source_vocab_size": len(src_c2i),
        "source_vocab_sha256": source_vocab_sha256,
        "target_vocab_size": len(tgt_c2i),
        "target_vocab_sha256": target_vocab_sha,
        "added_chars": added_chars,
        "added_ids": added_ids,
        "font_support": {ch: font_support[ch] for ch in added_chars},
        "quarantined_chars": quarantined_chars,
        "pending_record_ids": [r["record_id"] for r in pending_records],
        "pending_records": pending_records,
        "quarantined_record_ids": [r["record_id"] for r in quarantined_records],
        "quarantined_records": quarantined_records,
        "train_records_scanned": len(train_records),
    }
    ledger["ledger_sha256"] = _canonical_json_sha256(ledger, exclude_keys=("ledger_sha256",))

    if out_ledger_path is not None:
        out_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        out_ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ledger, target_vocab


def load_and_verify_ledger(path: Path) -> dict[str, Any]:
    ledger = json.loads(Path(path).read_text(encoding="utf-8"))
    if ledger.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise ValueError(f"Unsupported ledger schema_version={ledger.get('schema_version')!r}")
    if ledger.get("label_source") not in ALLOWED_LABEL_SOURCES:
        raise ValueError(f"Invalid ledger label_source={ledger.get('label_source')!r}")
    expected = _canonical_json_sha256(ledger, exclude_keys=("ledger_sha256",))
    if ledger.get("ledger_sha256") != expected:
        raise ValueError(f"Ledger checksum mismatch: stored={ledger.get('ledger_sha256')} != computed={expected}")
    return ledger


def assert_stage_a_excludes_pending_real_crops(
    manifest_records: list[dict[str, Any]],
    ledger: dict[str, Any],
) -> None:
    """Refuse if any `new_character_pending` or quarantined real crop enters Stage A's training manifest."""
    forbidden_ids = set(ledger.get("pending_record_ids", [])) | set(ledger.get("quarantined_record_ids", []))
    forbidden_hashes = {
        r["image_sha256"]
        for r in (ledger.get("pending_records", []) + ledger.get("quarantined_records", []))
        if r.get("image_sha256")
    }
    bad_ids: list[str] = []
    for rec in manifest_records:
        rid = str(rec.get("record_id", ""))
        src_rid = str(rec.get("source_record_id", ""))
        sha = str(rec.get("image_sha256", ""))
        if rid in forbidden_ids or (src_rid and src_rid in forbidden_ids):
            bad_ids.append(rid)
        elif sha and sha in forbidden_hashes and not str(rec.get("stream", "")).startswith("synth"):
            bad_ids.append(rid)
    if bad_ids:
        raise ValueError(
            f"Stage A new-character gate violation: {len(bad_ids)} pending/quarantined real crops "
            f"(e.g. {bad_ids[:5]}) found in Stage A manifest. Pending real crops must stay in the "
            "isolated Stage B adaptation staging set until Stage A completes."
        )


def build_stage_a_receipt(
    *,
    ledger: dict[str, Any],
    source_ckpt_sha256: str,
    final_ckpt_path: str,
    final_ckpt_sha256: str,
    target_vocab_sha256: str,
    completed_epochs: int,
    required_epochs: int,
    bn_buffers_exact: int,
    frozen_old_weights_exact_raw_and_ema: bool,
    new_row_max_abs_deltas: dict[int, float],
    min_per_epoch_synth_coverage: dict[str, int],
    manifest_content_hash: str,
    config_signature: str,
    out_path: Path | None = None,
) -> dict[str, Any]:
    added_ids = [int(i) for i in ledger["added_ids"]]
    zero_delta_ids = [i for i in added_ids if float(new_row_max_abs_deltas.get(i, 0.0)) <= 0.0]
    all_nonzero = len(zero_delta_ids) == 0 and len(added_ids) > 0
    receipt: dict[str, Any] = {
        "schema_version": STAGE_A_RECEIPT_VERSION,
        "ledger_sha256": ledger["ledger_sha256"],
        "source_ckpt_sha256": source_ckpt_sha256,
        "source_vocab_sha256": ledger["source_vocab_sha256"],
        "target_vocab_sha256": target_vocab_sha256,
        "final_ckpt_path": str(final_ckpt_path),
        "final_ckpt_sha256": final_ckpt_sha256,
        "final_ckpt_arm": "raw",
        "added_chars": list(ledger["added_chars"]),
        "added_ids": added_ids,
        "completed_epochs": int(completed_epochs),
        "required_epochs": int(required_epochs),
        "bn_buffers_exact": int(bn_buffers_exact),
        "frozen_old_weights_exact_raw_and_ema": bool(frozen_old_weights_exact_raw_and_ema),
        "all_new_rows_nonzero_update": all_nonzero,
        "zero_delta_new_row_ids": zero_delta_ids,
        "new_row_max_abs_deltas": {str(k): round(float(v), 8) for k, v in sorted(new_row_max_abs_deltas.items())},
        "min_per_epoch_synth_coverage": dict(sorted(min_per_epoch_synth_coverage.items())),
        "manifest_content_hash": manifest_content_hash,
        "config_signature": config_signature,
    }
    receipt["receipt_sha256"] = _canonical_json_sha256(receipt, exclude_keys=("receipt_sha256",))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_stage_a_receipt(
    receipt_path: Path,
    *,
    ledger: dict[str, Any],
    stage_b_source_ckpt_sha256: str,
    stage_b_source_key: str,
    stage_b_vocab_sha256: str,
    min_required_synth_coverage: int | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of Stage A receipt before Stage B may start."""
    p = Path(receipt_path)
    if not p.is_file():
        raise ValueError(f"Missing required Stage A receipt: {p}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("schema_version") != STAGE_A_RECEIPT_VERSION:
        raise ValueError(f"Unsupported Stage A receipt schema_version={rec.get('schema_version')!r}")
    expected_sha = _canonical_json_sha256(rec, exclude_keys=("receipt_sha256",))
    if rec.get("receipt_sha256") != expected_sha:
        raise ValueError(f"Stage A receipt checksum mismatch: stored={rec.get('receipt_sha256')} != computed={expected_sha}")
    if rec.get("ledger_sha256") != ledger["ledger_sha256"]:
        raise ValueError(
            f"Stale Stage A receipt: ledger_sha256={rec.get('ledger_sha256')} != active ledger {ledger['ledger_sha256']}"
        )
    if rec.get("final_ckpt_sha256") != stage_b_source_ckpt_sha256:
        raise ValueError(
            f"Stage B source checkpoint SHA mismatch vs Stage A receipt: "
            f"stage_b={stage_b_source_ckpt_sha256} != receipt={rec.get('final_ckpt_sha256')}"
        )
    if stage_b_source_key != "raw" or rec.get("final_ckpt_arm") != "raw":
        raise ValueError(
            f"Stage B must load canonical fused Stage A RAW checkpoint (got source_key={stage_b_source_key!r})"
        )
    if rec.get("target_vocab_sha256") != stage_b_vocab_sha256:
        raise ValueError(
            f"Stage B vocab SHA mismatch vs Stage A receipt: "
            f"stage_b={stage_b_vocab_sha256} != receipt={rec.get('target_vocab_sha256')}"
        )
    if list(rec.get("added_ids", [])) != list(ledger["added_ids"]):
        raise ValueError(
            f"Stage A receipt added_ids={rec.get('added_ids')} != ledger added_ids={ledger['added_ids']}"
        )
    if int(rec.get("completed_epochs", 0)) < int(rec.get("required_epochs", 1)):
        raise ValueError(
            f"Incomplete Stage A budget: completed_epochs={rec.get('completed_epochs')} < required={rec.get('required_epochs')}"
        )
    if not rec.get("frozen_old_weights_exact_raw_and_ema"):
        raise ValueError("Stage A receipt failed frozen_old_weights_exact_raw_and_ema check")
    if int(rec.get("bn_buffers_exact", 0)) <= 0:
        raise ValueError(f"Stage A receipt invalid bn_buffers_exact={rec.get('bn_buffers_exact')}")
    if not rec.get("all_new_rows_nonzero_update"):
        raise ValueError(
            f"Stage A receipt shows zero-delta new rows: {rec.get('zero_delta_new_row_ids')}"
        )
    floor = int(min_required_synth_coverage if min_required_synth_coverage is not None else ledger.get("min_synth_per_char_per_epoch", 1))
    cov = rec.get("min_per_epoch_synth_coverage", {})
    low_chars = {ch: cov.get(ch, 0) for ch in ledger["added_chars"] if int(cov.get(ch, 0)) < floor}
    if low_chars:
        raise ValueError(f"Stage A receipt synthetic coverage below floor ({floor}): {low_chars}")
    return rec


def build_stage_b_receipt(
    *,
    ledger: dict[str, Any],
    stage_a_receipt: dict[str, Any] | None,
    final_ckpt_path: str,
    final_ckpt_sha256: str,
    target_vocab_sha256: str,
    completed_epochs: int,
    bn_buffers_exact: int,
    all_modules_and_bn_affine_updated: bool,
    module_max_updates: dict[str, float],
    min_per_epoch_synth_coverage: dict[str, int],
    manifest_content_hash: str,
    config_signature: str,
    out_path: Path | None = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema_version": STAGE_B_RECEIPT_VERSION,
        "ledger_sha256": ledger["ledger_sha256"],
        "stage_a_receipt_sha256": stage_a_receipt["receipt_sha256"] if stage_a_receipt is not None else None,
        "stage_a_skipped_reason": None if stage_a_receipt is not None else "verified_no_new_characters",
        "target_vocab_sha256": target_vocab_sha256,
        "final_ckpt_path": str(final_ckpt_path),
        "final_ckpt_sha256": final_ckpt_sha256,
        "completed_epochs": int(completed_epochs),
        "bn_buffers_exact": int(bn_buffers_exact),
        "all_modules_and_bn_affine_updated": bool(all_modules_and_bn_affine_updated),
        "module_max_updates": {k: round(float(v), 8) for k, v in sorted(module_max_updates.items())},
        "min_per_epoch_synth_coverage": dict(sorted(min_per_epoch_synth_coverage.items())),
        "curriculum_completed_record_ids": list(ledger.get("pending_record_ids", [])),
        "quarantined_record_ids": list(ledger.get("quarantined_record_ids", [])),
        "manifest_content_hash": manifest_content_hash,
        "config_signature": config_signature,
        "eval_status": "pending_local_evaluation",
        "promoted": False,
    }
    receipt["receipt_sha256"] = _canonical_json_sha256(receipt, exclude_keys=("receipt_sha256",))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt
