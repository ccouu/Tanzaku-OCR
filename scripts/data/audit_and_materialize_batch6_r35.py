"""Audit Batch 6 R3-5 Gemini VLM labeled_crops.jsonl & term_candidates.jsonl,
and materialize eval_val.jsonl, eval_test.jsonl, and batch6_r35_train_ppv6.jsonl.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\profolio\japanese_translation")
OUT_R35 = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35"
LABELS_JSON = ROOT / "reviews/menu_batch6_manual_labels.json"
VOCAB_JSON = ROOT / "checkpoints/l2_v08/vocab.json"
LEXICON_V3 = ROOT / "data/processed/lexicon/lexicon_index_v3_22112026.json.gz"


def main() -> int:
    labels = {
        v["page_id"]: v
        for v in json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {}).values()
    }
    vocab = set(json.loads(VOCAB_JSON.read_text(encoding="utf-8"))["characters"])

    by_sp: Counter[str] = Counter()
    by_sp_rat: Counter[str] = Counter()
    by_sp_hw: Counter[str] = Counter()
    oov_chars: Counter[str] = Counter()

    train_rows, val_rows, test_rows = [], [], []
    for line in (OUT_R35 / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "OK":
            continue
        txt = str(r.get("text") or "").strip().replace("（", "(").replace("）", ")")
        if not txt:
            continue
        ctc_rel = r.get("ctc_crop") or ""
        img_abs = (OUT_R35 / ctc_rel).resolve()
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
                if ch not in vocab:
                    oov_chars[ch] += 1
        elif sp == "val":
            val_rows.append(out_rec)
        elif sp == "test":
            test_rows.append(out_rec)

    for fname, rows in (
        ("batch6_r35_train_ppv6.jsonl", train_rows),
        ("eval_val.jsonl", val_rows),
        ("eval_test.jsonl", test_rows),
    ):
        p = OUT_R35 / fname
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Audit term_candidates.jsonl vs lexicon_index_v3
    tc_path = OUT_R35 / "term_candidates.jsonl"
    tc_summary = {}
    if tc_path.is_file():
        existing_terms: set[str] = set()
        if LEXICON_V3.is_file():
            with gzip.open(LEXICON_V3, "rt", encoding="utf-8") as f:
                lex = json.load(f)
            if isinstance(lex, dict):
                for k in ("entries", "terms", "index", "by_jp"):
                    if isinstance(lex.get(k), dict):
                        existing_terms.update(lex[k].keys())
                if not existing_terms:
                    existing_terms.update(lex.keys())

        tcs = [json.loads(l) for l in tc_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        t_statuses = Counter(str(t.get("status") or t.get("enrichment_status") or "?") for t in tcs)
        new_candidates = []
        for t in tcs:
            en = str(t.get("translation") or t.get("en") or "").strip()
            jp = str(t.get("term") or t.get("text") or t.get("raw_text") or "").strip()
            if jp and en and jp not in existing_terms:
                new_candidates.append({"jp": jp, "en": en, "status": t.get("status"), "n_crops": len(t.get("crop_ids") or [])})
        new_candidates.sort(key=lambda x: -x["n_crops"])
        tc_summary = {
            "total_rows": len(tcs),
            "statuses": dict(t_statuses),
            "existing_lexicon_v3_size": len(existing_terms),
            "novel_translated_candidates": len(new_candidates),
            "top_15_novel_terms": new_candidates[:15],
        }

    summary = {
        "ok_crops_total": len(train_rows) + len(val_rows) + len(test_rows),
        "by_split": dict(by_sp),
        "by_split_rating": dict(sorted(by_sp_rat.items())),
        "by_split_hw": dict(sorted(by_sp_hw.items())),
        "train_oov_unique_chars": len(oov_chars),
        "train_oov_top15": oov_chars.most_common(15),
        "term_candidates": tc_summary,
    }
    (OUT_R35 / "batch6_r35_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
