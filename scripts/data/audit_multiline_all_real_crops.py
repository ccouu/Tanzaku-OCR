#!/usr/bin/env python3
"""Run PaddleOCR-VL-1.6 (raw unflattened OCR: preserving \\n) multiline cleaning on ALL used
real menu crops (Batch 8 + Prior Batches 1-7 Replay) that have NOT already been filtered.

Skips:
  - Crops already scanned in `paddle_multiline_audit_qwen_paddle.jsonl` (9,079 crops)
  - Batch 8 crops already filtered by Gemini-3.8-flash v3 MULTILINE rule (`vlm_gemini38_ok*`)

Outputs (in data/processed/recognition/multiline_cleaning_all_real_20261206/):
  - paddle_multiline_all_real.jsonl         (resumable per-crop audit cache)
  - quarantined_multiline_all_real.jsonl    (all crops flagged >=2 lines with raw \\n text)
  - multiline_cleaning_summary.json         (counts by dataset/rating/line_count)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.eval_paddleocr_vl_2000 import load_paddleocr_vl  # noqa: E402

B8_CLEAN = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/batch8_r35_all_clean_ppv6.jsonl"
B8_DISP_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_display"
B8_PRIOR_PADDLE_AUDIT = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/paddle_multiline_audit_qwen_paddle.jsonl"

PRIOR_REAL_SOURCES = [
    ("batch7_r45", ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/batch7_r45_train_ppv6.jsonl", ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45"),
    ("batch6_r35", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/batch6_r35_train_ppv6.jsonl", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35"),
    ("batch5", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/labeled_crops.jsonl", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops"),
    ("phase2_b3b4", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/labeled_crops.jsonl", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops"),
    ("phase1_sel", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/labeled_crops.jsonl", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops"),
]

OUT_DIR = ROOT / "data/processed/recognition/multiline_cleaning_all_real_20261206"


def predict_raw_batch(model, processor, pil_images: list[Image.Image], max_new_tokens: int = 64) -> list[str]:
    texts = []
    for _ in pil_images:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    inputs = processor(text=texts, images=pil_images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def load_upright_for_paddle(img_path: Path, is_display: bool, orient: int) -> Image.Image:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        # If falling back to CTC crop (vertical is rotated 90 deg CCW), rotate 90 deg CW to upright!
        if not is_display and orient == 1:
            rgb = rgb.transpose(Image.Transpose.ROTATE_270)
        w, h = rgb.size
        if max(w, h) > 768:
            sc = 768.0 / max(w, h)
            rgb = rgb.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.BICUBIC)
        return rgb.copy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=20)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_jsonl = OUT_DIR / "paddle_multiline_all_real.jsonl"

    # Load already-scanned Batch 8 Qwen+Paddle crop_ids
    already_scanned_b8: set[str] = set()
    if B8_PRIOR_PADDLE_AUDIT.is_file():
        for ln in B8_PRIOR_PADDLE_AUDIT.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                already_scanned_b8.add(str(json.loads(ln)["crop_id"]))

    # Build unified list of unchecked real menu crops
    targets: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    skipped_already_filtered = Counter()

    # 1. Batch 8 unchecked crops (skip already-scanned Qwen+Paddle & Gemini v3 MULTILINE-filtered OK crops)
    for ln in B8_CLEAN.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        cid = str(r["crop_id"])
        src = str(r.get("label_source") or "")
        if cid in already_scanned_b8:
            skipped_already_filtered["b8_already_paddle_scanned"] += 1
            continue
        if src.startswith("vlm_gemini38_ok"):
            skipped_already_filtered["b8_already_gemini38_v3_filtered"] += 1
            continue
        disp_p = B8_DISP_DIR / f"{cid}.png"
        if disp_p.is_file():
            img_p, is_disp = disp_p, True
        else:
            img_p, is_disp = Path(r["image_abs"]), False
        if not img_p.is_file():
            continue
        key = f"batch8_r35::{cid}"
        seen_keys.add(key)
        targets.append({
            "key": key,
            "dataset": "batch8_r35",
            "crop_id": cid,
            "page_id": str(r.get("page_id") or ""),
            "split": str(r.get("split") or "train"),
            "label_source": src,
            "text": str(r.get("text") or ""),
            "orient": int(r.get("orientation_flag", 0)),
            "img_path": str(img_p.resolve()),
            "is_display": is_disp,
        })

    # 2. All prior real menu replay crops (Batches 1-7)
    seen_prior_paths: set[str] = set()
    for tag, mp, base_dir in PRIOR_REAL_SOURCES:
        if not mp.is_file():
            continue
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if str(r.get("split") or "train") != "train":
                continue
            if "status" in r and str(r.get("status")) != "OK":
                continue
            txt = str(r.get("text") or r.get("canonical_text") or "").strip()
            if not txt:
                continue
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            disp_rel = r.get("display_crop")
            disp_p = (base_dir / disp_rel).resolve() if disp_rel else None
            if disp_p is None or not disp_p.is_file():
                cand_disp = (base_dir / "crops_display" / f"{cid}.png").resolve()
                disp_p = cand_disp if cand_disp.is_file() else None
            ctc_p = Path(r["image_abs"]).resolve() if r.get("image_abs") else (base_dir / str(r.get("ctc_crop") or r.get("image_rel") or "")).resolve()
            if disp_p is not None and disp_p.is_file():
                img_p, is_disp = disp_p, True
            elif ctc_p.is_file():
                img_p, is_disp = ctc_p, False
            else:
                continue
            dedup_p = str(ctc_p) if ctc_p.is_file() else str(img_p)
            if dedup_p in seen_prior_paths:
                continue
            seen_prior_paths.add(dedup_p)
            key = f"{tag}::{cid}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            targets.append({
                "key": key,
                "dataset": tag,
                "crop_id": cid,
                "page_id": str(r.get("page_id") or r.get("source_menu") or ""),
                "split": "train",
                "label_source": tag,
                "text": txt,
                "orient": int(r.get("orientation_flag", 0)),
                "img_path": str(img_p),
                "is_display": is_disp,
            })

    # Load resumable cache
    cached: dict[str, dict[str, Any]] = {}
    if cache_jsonl.is_file():
        for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                cached[str(rec["key"])] = rec

    todo = [t for t in targets if t["key"] not in cached]
    print(
        f"[ALL-REAL-MULTILINE] total_unchecked={len(targets)} | skipped_already_filtered={dict(skipped_already_filtered)} | "
        f"cached={len(cached)} | todo={len(todo)}",
        flush=True,
    )
    print("  By dataset:", dict(Counter(t["dataset"] for t in targets)), flush=True)

    if todo:
        model, processor = load_paddleocr_vl()
        t0 = time.perf_counter()
        with cache_jsonl.open("a", encoding="utf-8") as f:
            for s in range(0, len(todo), args.batch_size):
                chunk = todo[s : s + args.batch_size]
                pil_imgs = [load_upright_for_paddle(Path(it["img_path"]), it["is_display"], it["orient"]) for it in chunk]
                raw_preds = predict_raw_batch(model, processor, pil_imgs)
                for it, raw in zip(chunk, raw_preds):
                    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
                    rec = {
                        "key": it["key"],
                        "dataset": it["dataset"],
                        "crop_id": it["crop_id"],
                        "page_id": it["page_id"],
                        "split": it["split"],
                        "label_source": it["label_source"],
                        "text": it["text"],
                        "raw_paddle": raw.strip(),
                        "num_lines": len(lines),
                        "is_multiline": len(lines) >= 2,
                    }
                    cached[it["key"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done = s + len(chunk)
                if done % (args.batch_size * 50) == 0 or done == len(todo):
                    dt = time.perf_counter() - t0
                    rate = done / max(dt, 1e-3)
                    eta_m = (len(todo) - done) / max(rate, 1e-3) / 60.0
                    ml_n = sum(1 for v in cached.values() if v.get("is_multiline"))
                    print(
                        f"[ALL-REAL-MULTILINE] {done}/{len(todo)} ({rate:.1f} crops/s, ETA {eta_m:.1f}m) | "
                        f"multiline_found={ml_n}/{len(cached)} ({ml_n/max(len(cached),1)*100:.2f}%)",
                        flush=True,
                    )

    results = [cached[t["key"]] for t in targets if t["key"] in cached]
    ml = [r for r in results if r["is_multiline"]]

    quar_path = OUT_DIR / "quarantined_multiline_all_real.jsonl"
    with quar_path.open("w", encoding="utf-8") as f:
        for r in ml:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_scanned": len(results),
        "skipped_already_filtered": dict(skipped_already_filtered),
        "multiline_quarantined_total": len(ml),
        "multiline_pct": round(len(ml) / max(len(results), 1) * 100.0, 2),
        "scanned_by_dataset": dict(Counter(r["dataset"] for r in results)),
        "multiline_by_dataset": dict(Counter(r["dataset"] for r in ml)),
        "line_count_distribution": dict(sorted(Counter(r["num_lines"] for r in ml).items())),
        "quarantined_jsonl": str(quar_path),
    }
    (OUT_DIR / "multiline_cleaning_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
