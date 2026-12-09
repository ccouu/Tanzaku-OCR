#!/usr/bin/env python3
"""Audit and materialize the final Retty Batch 8 Rating 3-5 training & evaluation manifests.

Inputs:
  - data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/r35_final_ctc_training_pool.jsonl
  - data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_manifest.jsonl

Outputs (in data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/):
  - batch8_r35_train_ppv6.jsonl       (90% restaurant-grouped train, non-blank)
  - eval_val.jsonl                    (5% restaurant-grouped val, non-blank)
  - eval_test.jsonl                   (5% restaurant-grouped test, non-blank)
  - batch8_r35_verified_blanks.jsonl  (verified blank negatives with split tags)
  - batch8_r35_all_clean_ppv6.jsonl   (all clean non-blank crops)
  - batch8_final_dataset_audit.json   (split/rating/HW/source/OOV/leakage audit)
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
POOL_JSONL = PROC_DIR / "organized_r35/r35_final_ctc_training_pool.jsonl"
CROPS_MANIFEST = PROC_DIR / "ppv6_crops/crops_manifest.jsonl"
OUT_DIR = PROC_DIR / "final_dataset"

STAGE4_TARBALL = ROOT / "outputs/deployment/l4_v15_v180_v6multilang_ipa/l4_v15_v180_v6multilang_stage4_assets.tar.gz"
EXISTING_EVAL_FILES = [
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_val.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/eval_test.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/eval_val.jsonl",
    ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl",
    ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_test.jsonl",
]


def load_vocab_2326() -> set[str]:
    vpath = ROOT / "checkpoints/l4_v13/vocab.json"
    if vpath.is_file():
        return set(json.loads(vpath.read_text(encoding="utf-8"))["characters"])
    with tarfile.open(STAGE4_TARBALL, "r:gz") as tf:
        return set(json.loads(tf.extractfile("vocab.json").read().decode("utf-8"))["characters"])


def assign_restaurant_split(restaurant_id: str) -> str:
    h = int(hashlib.sha256(f"retty_b8_split_v1:{restaurant_id}".encode("utf-8")).hexdigest()[:8], 16)
    bucket = h % 100
    if bucket < 5:
        return "test"
    if bucket < 10:
        return "val"
    return "train"


def main() -> int:
    vocab = load_vocab_2326()

    # Check existing held-out restaurant IDs for zero leakage
    existing_eval_rests: set[str] = set()
    for ef in EXISTING_EVAL_FILES:
        if not ef.is_file():
            continue
        for ln in ef.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("page_id") or r.get("source_menu") or "")
            if pid.startswith("retty_"):
                parts = pid.split("_")
                if len(parts) >= 2:
                    existing_eval_rests.add(parts[1])

    # Load ctc_wh / ctc_crop from crops_manifest
    crop_meta: dict[str, dict[str, Any]] = {}
    for ln in CROPS_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        crop_meta[str(r["crop_id"])] = r

    pool = [json.loads(ln) for ln in POOL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    all_clean_rows: list[dict[str, Any]] = []
    blank_rows: list[dict[str, Any]] = []

    by_sp = Counter()
    by_sp_rat = Counter()
    by_sp_hw = Counter()
    by_sp_src = Counter()
    rest_by_sp: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    oov_chars = Counter()
    missing_files = 0
    eval_overlap_rests: set[str] = set()

    for r in pool:
        cid = str(r["crop_id"])
        cm = crop_meta.get(cid, {})
        pid = str(r.get("page_id") or cm.get("source_page_id") or cid.split("__")[0])
        rid = str(r.get("restaurant_id") or (pid.split("_")[1] if pid.startswith("retty_") and len(pid.split("_")) >= 2 else pid))

        if rid in existing_eval_rests:
            eval_overlap_rests.add(rid)
            sp = "test"
        else:
            sp = assign_restaurant_split(rid)

        ctc_abs = Path(r.get("ctc_abs") or (PROC_DIR / "ppv6_crops" / str(cm.get("ctc_crop", "")))).resolve()
        if not ctc_abs.is_file():
            missing_files += 1
            continue

        ctc_wh = cm.get("ctc_wh")
        if ctc_wh and len(ctc_wh) == 2:
            vw = int(ctc_wh[0])
        else:
            with Image.open(ctc_abs) as im:
                vw = int(im.width)

        raw_txt = str(r.get("final_text") or "").strip()
        txt = raw_txt.replace("（", "(").replace("）", ")")
        rat = str(r.get("menu_rating") or "5")
        is_hw = bool(r.get("menu_heavily_handwritten", False))
        src = str(r.get("label_source") or "")
        orient = int(r.get("orientation_flag", cm.get("orientation_flag", 0)))
        phys_w = next((b for b in (64, 128, 256, 384, 512) if vw <= b), 512)

        out_rec = {
            "crop_id": cid,
            "record_id": cid,
            "page_id": pid,
            "parent_id": pid,
            "source_menu": pid,
            "restaurant_id": rid,
            "prefecture": str(r.get("prefecture") or ""),
            "split": sp,
            "manual_rating": rat,
            "heavily_handwritten": is_hw,
            "orientation_flag": orient,
            "ctc_crop": str(cm.get("ctc_crop") or f"crops_ctc/{cid}.png"),
            "image_rel": str(ctc_abs),
            "image_abs": str(ctc_abs),
            "valid_width": vw,
            "native_width": vw,
            "physical_width": phys_w,
            "bucket": phys_w,
            "text": txt,
            "canonical_text": txt,
            "original_text": raw_txt,
            "label_source": src,
            "provider": "retty_batch8_consensus_vlm38",
        }
        if r.get("pre_bullet_text"):
            out_rec["pre_bullet_text"] = str(r["pre_bullet_text"])

        rest_by_sp[sp].add(rid)
        if not txt:
            blank_rows.append(out_rec)
            by_sp[f"{sp}_blank"] += 1
            continue

        all_clean_rows.append(out_rec)
        by_sp[sp] += 1
        by_sp_rat[f"{sp}_R{rat}"] += 1
        by_sp_hw[f"{sp}_{'hw' if is_hw else 'std'}"] += 1
        by_sp_src[src] += 1

        if sp == "train":
            train_rows.append(out_rec)
            for ch in txt:
                if ch not in vocab and not ch.isspace():
                    oov_chars[ch] += 1
        elif sp == "val":
            val_rows.append(out_rec)
        else:
            test_rows.append(out_rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, data in (
        ("batch8_r35_train_ppv6.jsonl", train_rows),
        ("eval_val.jsonl", val_rows),
        ("eval_test.jsonl", test_rows),
        ("batch8_r35_verified_blanks.jsonl", blank_rows),
        ("batch8_r35_all_clean_ppv6.jsonl", all_clean_rows),
    ):
        with (OUT_DIR / fname).open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_clean_nonblank": len(all_clean_rows),
        "total_verified_blanks": len(blank_rows),
        "missing_image_files": missing_files,
        "existing_eval_restaurant_overlap": len(eval_overlap_rests),
        "restaurants_by_split": {k: len(v) for k, v in rest_by_sp.items()},
        "crops_by_split": dict(by_sp),
        "crops_by_split_rating": dict(sorted(by_sp_rat.items())),
        "crops_by_split_hw": dict(sorted(by_sp_hw.items())),
        "nonblank_by_label_source": dict(by_sp_src.most_common()),
        "train_oov_unique_chars_vs_2326": len(oov_chars),
        "train_oov_total_occurrences": sum(oov_chars.values()),
        "train_oov_top20": oov_chars.most_common(20),
        "out_dir": str(OUT_DIR),
    }
    (OUT_DIR / "batch8_final_dataset_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
