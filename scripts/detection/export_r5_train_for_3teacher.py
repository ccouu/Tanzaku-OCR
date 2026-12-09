#!/usr/bin/env python3
"""Export the exact Rank-5 TRAIN page list (with PP-OCRv6 polygons) for 3-teacher fusion.
Excludes any page/restaurant in Gold-16 TEST or Rank-5 TEST.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.train_db_mobilenetv3_r5 import _rest_id, load_r5_dataset, merge_gold_annotations

OUT_DIR = ROOT / "outputs/detection/r5_3teacher_fused_20261208"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GOLD_CLEAN = ROOT / "reviews/det_gold_hw100_clean.json"


def main() -> None:
    tr, va, te = load_r5_dataset(allowed_ratings={"5"})
    # Use identical Gold-16 TEST isolation
    tr_full, _, _, _, gold_test = merge_gold_annotations(
        tr, va, te, GOLD_CLEAN, gold_oversample=1, gold_test_count=15, gold_val_count=0,
    )
    held_rests = {_rest_id(x["page_id"]) for x in te} | {_rest_id(x["page_id"]) for x in gold_test}
    # Only run 3-teacher inference on non-gold Rank-5 TRAIN pages (gold pages already have human labels!)
    non_gold_r5 = [x for x in tr_full if not x.get("gold") and _rest_id(x["page_id"]) not in held_rests]
    # Deduplicate by page_id
    by_pid = {x["page_id"]: x for x in non_gold_r5}
    pages = [by_pid[k] for k in sorted(by_pid.keys())]
    out_path = OUT_DIR / "r5_train_ppv6_base.json"
    out_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(pages)} non-gold Rank-5 TRAIN pages to {out_path}", flush=True)


if __name__ == "__main__":
    main()
