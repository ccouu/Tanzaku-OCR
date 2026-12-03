"""Audit Batch 7 R4-5 labeled_crops.jsonl & term_candidates.jsonl, check OOV chars vs 2,326 vocab,
and materialize batch7_r45_train_ppv6.jsonl, eval_val.jsonl, and eval_test.jsonl.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\profolio\japanese_translation")
OUT_R45 = ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45"
LABELS_JSON = ROOT / "reviews/menu_batch7_manual_labels.json"
VOCAB_2326 = ROOT / "checkpoints/l4_v13/vocab.json"
LEXICON_V4 = ROOT / "data/processed/lexicon/lexicon_index_v4_20261202.json.gz"


def main() -> int:
    labels = {
        v["page_id"]: v
        for v in json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {}).values()
    }
    vocab = set(json.loads(VOCAB_2326.read_text(encoding="utf-8"))["characters"])
    with gzip.open(LEXICON_V4, "rt", encoding="utf-8") as f:
        lex_v4_terms = {
            (e.get("canonical_term") or e.get("display_term") or "").strip()
            for e in json.load(f).get("entries", [])
        }

    by_sp = Counter()
    by_sp_rat = Counter()
    by_sp_hw = Counter()
    oov_chars = Counter()
    train_rows, val_rows, test_rows = [], [], []

    for line in (OUT_R45 / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "OK":
            continue
        txt = str(r.get("text") or "").strip().replace("（", "(").replace("）", ")")
        if not txt:
            continue
        ctc_rel = r.get("ctc_crop") or ""
        img_abs = (OUT_R45 / ctc_rel).resolve()
        if not img_abs.is_file():
            continue
        sp = str(r.get("split") or "train")
        pid = str(r.get("source_page_id") or r.get("source_menu") or r.get("crop_id", "").split("__")[0])
        lrec = labels.get(pid, {})
        rat = str(lrec.get("label") or "?")
        is_hw = bool(lrec.get("heavily_handwritten", False))
        hw_tag = "hw" if is_hw else "std"

        by_sp[sp] += 1
        by_sp_rat[f"{sp}_R{rat}"] += 1
        by_sp_hw[f"{sp}_{hw_tag}"] += 1

        ctc_wh = r.get("ctc_wh")
        if ctc_wh and len(ctc_wh) == 2:
            vw = int(ctc_wh[0])
        else:
            with Image.open(img_abs) as im:
                vw = int(im.width)

        out_rec = {
            "crop_id": r["crop_id"],
            "record_id": r["crop_id"],
            "page_id": pid,
            "parent_id": pid,
            "source_menu": pid,
            "split": sp,
            "manual_rating": rat,
            "heavily_handwritten": is_hw,
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "ctc_crop": ctc_rel,
            "image_rel": str(img_abs),
            "image_abs": str(img_abs),
            "valid_width": vw,
            "native_width": vw,
            "physical_width": next((b for b in (64, 128, 256, 384, 512) if vw <= b), 512),
            "bucket": next((b for b in (64, 128, 256, 384, 512) if vw <= b), 512),
            "text": txt,
            "canonical_text": txt,
            "original_text": txt,
            "provider": "gemini-3.8-flash",
        }
        if sp == "train":
            train_rows.append(out_rec)
            for ch in txt:
                if ch not in vocab and not ch.isspace():
                    oov_chars[ch] += 1
        elif sp == "val":
            val_rows.append(out_rec)
        elif sp == "test":
            test_rows.append(out_rec)

    for fname, rows in (
        ("batch7_r45_train_ppv6.jsonl", train_rows),
        ("eval_val.jsonl", val_rows),
        ("eval_test.jsonl", test_rows),
    ):
        with (OUT_R45 / fname).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Audit term_candidates.jsonl
    tc_path = OUT_R45 / "term_candidates.jsonl"
    tc_lines = 0
    extracted_terms = set()
    translated_terms = set()
    new_vs_v4 = set()
    if tc_path.is_file():
        for line in tc_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tc_lines += 1
            obj = json.loads(line)
            for t in obj.get("terms") or []:
                tt = str(t.get("text") or "").strip()
                if not tt:
                    continue
                extracted_terms.add(tt)
                if str(t.get("translation") or "").strip():
                    translated_terms.add(tt)
                if tt not in lex_v4_terms:
                    new_vs_v4.add(tt)

    summary = {
        "ok_crops_by_split": dict(by_sp),
        "ok_crops_by_split_rating": dict(sorted(by_sp_rat.items())),
        "ok_crops_by_split_hw": dict(sorted(by_sp_hw.items())),
        "train_oov_unique_chars_vs_2326": len(oov_chars),
        "train_oov_total_occurrences": sum(oov_chars.values()),
        "train_oov_top15": oov_chars.most_common(15),
        "term_candidates_lines": tc_lines,
        "unique_extracted_terms": len(extracted_terms),
        "unique_translated_terms": len(translated_terms),
        "new_terms_not_in_lexicon_v4": len(new_vs_v4),
        "sample_new_terms": sorted(new_vs_v4)[:15],
    }
    (OUT_R45 / "batch7_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
