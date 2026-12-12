#!/usr/bin/env python3
"""Export all 21,122/21,221 (99.53%) already-cached Batch 8 DBNet VLM results (0 API calls)
and merge both DBNet-rebased Batch 8 and Remaining 83 Gold R3-5 datasets into training-ready JSONLs.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ppocrv6_vlm_labeler import crop_contract  # noqa: E402
from src.data.vlm_efficiency import ResultCache  # noqa: E402
from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402

B8_DIR = ROOT / "data/processed/recognition/batch8_r35_dbnet_rebased_20261211"
REM_DIR = ROOT / "data/processed/recognition/remaining_real_r35_dbnet_20261211"
CACHE_DIR = ROOT / "data/processed/recognition/vlm_shared_cache_20261211"
VOCAB_PATH = ROOT / "checkpoints/l5_v08/vocab.json"


def norm_label(s: str) -> str:
    t = normalize_parentheses(normalize_digits(str(s or "").strip()))
    t = t.replace("\uffe5", "\u00a5").replace("\u00b7", "\u30fb").replace("\u5355", "\u5358")
    return t


def export_cached_batch8_vlm() -> dict[str, Any]:
    out_root = B8_DIR / "vlm_conflicts"
    cache = ResultCache(CACHE_DIR)
    manifest = json.loads((out_root / "canvas_manifest.json").read_text(encoding="utf-8"))

    status_counts = Counter()
    labeled_rows: list[dict[str, Any]] = []
    ctc_lines: list[str] = []
    uncached = 0

    for canvas in manifest["canvases"]:
        cid_canvas = canvas["canvas_id"]
        for slot in canvas["slots"]:
            ct = crop_contract(out_root, slot, "gemini-3.8-flash", "menu")
            val = cache.get("crops", ct)
            if val is None:
                uncached += 1
                status_counts["UNCACHED_SKIPPED"] += 1
                continue
            st = str(val.get("status", "UNCERTAIN"))
            txt = str(val.get("text", "")).strip()
            status_counts[st] += 1
            row = {
                **slot,
                "canvas_id": cid_canvas,
                "text": txt,
                "status": st,
                "validated": True,
                "model_name": "gemini-3.8-flash",
            }
            labeled_rows.append(row)
            if st == "OK" and txt:
                ctc_lines.append(f"{slot['ctc_crop']}\t{txt}")

    labeled_p = out_root / "labeled_crops.jsonl"
    ctc_p = out_root / "ctc_labels.txt"
    labeled_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in labeled_rows) + "\n", encoding="utf-8")
    ctc_p.write_text("\n".join(ctc_lines) + "\n", encoding="utf-8")

    parse_summary = {
        "total_slots": len(labeled_rows) + uncached,
        "cached_exported": len(labeled_rows),
        "uncached_skipped": uncached,
        "exported_ctc_lines": len(ctc_lines),
        "status_counts": dict(status_counts),
        "labeled_crops_jsonl": str(labeled_p),
        "ctc_labels_txt": str(ctc_p),
    }
    (out_root / "parse_summary.json").write_text(json.dumps(parse_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return parse_summary


def merge_dataset(
    base_dir: Path,
    auto_jsonl: Path,
    vlm_labeled_jsonl: Path,
    out_jsonl: Path,
    source_tag: str,
    vocab_set: set[str],
) -> dict[str, Any]:
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    origin_counts = Counter()
    oov_chars = Counter()

    def _add(r: dict[str, Any], text: str, origin: str) -> None:
        cid = str(r["crop_id"])
        if cid in seen_ids:
            return
        t = norm_label(text)
        if not t or "\n" in t or "\\n" in t:
            return
        ctc_rel = str(r["ctc_crop"]).replace("../", "")
        ctc_abs = str((base_dir / ctc_rel).resolve())
        if not Path(ctc_abs).is_file():
            return
        seen_ids.add(cid)
        origin_counts[origin] += 1
        for ch in t:
            if ch not in vocab_set and not ch.isspace():
                oov_chars[ch] += 1
        merged.append({
            "crop_id": cid,
            "page_id": str(r.get("page_id") or r.get("source_menu") or ""),
            "source_menu": str(r.get("source_menu") or r.get("page_id") or ""),
            "image_path": ctc_abs,
            "ctc_crop": ctc_rel,
            "text": t,
            "orientation_flag": int(r.get("orientation_flag", 1 if r.get("is_vertical") else 0)),
            "is_vertical": bool(r.get("is_vertical", False)),
            "was_neighbor_masked": bool(r.get("was_neighbor_masked", False)),
            "label_origin": origin,
            "source": source_tag,
        })

    for ln in auto_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        _add(r, r.get("final_text") or r.get("consensus_text") or r.get("auto_text") or "", str(r.get("label_origin", "auto")))

    for ln in vlm_labeled_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("status") == "OK":
            _add(r, r.get("text") or "", "vlm_gemini38_ok")

    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8")
    return {
        "source": source_tag,
        "total_verified_crops": len(merged),
        "origin_counts": dict(origin_counts),
        "unique_oov_chars": len(oov_chars),
        "top_oov_chars": oov_chars.most_common(15),
        "out_jsonl": str(out_jsonl),
    }


def main() -> int:
    vocab_set = set(json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["characters"])
    b8_parse = export_cached_batch8_vlm()
    b8_merge = merge_dataset(
        B8_DIR,
        B8_DIR / "rebased_auto_accepted.jsonl",
        B8_DIR / "vlm_conflicts/labeled_crops.jsonl",
        B8_DIR / "batch8_r35_dbnet_merged_train.jsonl",
        "batch8_r35_dbnet_rebased_20261211",
        vocab_set,
    )
    rem_merge = merge_dataset(
        REM_DIR,
        REM_DIR / "consensus_accepted.jsonl",
        REM_DIR / "vlm_conflicts/labeled_crops.jsonl",
        REM_DIR / "remaining_83_gold_merged_train.jsonl",
        "remaining_83_gold_r35_20261211",
        vocab_set,
    )
    summary = {
        "batch8_vlm_parse_summary": b8_parse,
        "batch8_merged": b8_merge,
        "remaining_83_gold_merged": rem_merge,
        "grand_total_verified_dbnet_crops": b8_merge["total_verified_crops"] + rem_merge["total_verified_crops"],
    }
    out_p = ROOT / "data/processed/recognition/dbnet_rebase_and_rem83_export_summary_20261211.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
