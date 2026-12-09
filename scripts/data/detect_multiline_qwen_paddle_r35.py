#!/usr/bin/env python3
"""Use PaddleOCR-VL-1.6 (raw unflattened OCR: output) to detect multi-line crops inside
Rating 3-5 `consensus_2of3_qwen_paddle` + `consensus_nospace_2of3_qwen_paddle` crops.

Because `canon_text()` previously flattened `\n` into spaces, running PaddleOCR-VL-1.6
without flattening reveals which Qwen+Paddle agreed crops actually contain 2+ lines
(which would pollute 1D single-line CTC training).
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

GT_READY_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/r35_ground_truth_ready.jsonl"
OUT_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35"
TARGET_SOURCES = {"consensus_2of3_qwen_paddle", "consensus_nospace_2of3_qwen_paddle"}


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-jsonl", type=Path, default=OUT_DIR / "paddle_multiline_audit_qwen_paddle.jsonl")
    args = ap.parse_args()

    rows = [
        json.loads(ln)
        for ln in GT_READY_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    targets = [r for r in rows if r.get("label_source") in TARGET_SOURCES]
    if args.limit > 0:
        targets = targets[: args.limit]

    cached: dict[str, dict[str, Any]] = {}
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                cached[str(r["crop_id"])] = r

    todo = [r for r in targets if str(r["crop_id"]) not in cached]
    print(f"[MULTILINE-AUDIT] total_targets={len(targets)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    if todo:
        model, processor = load_paddleocr_vl()
        t0 = time.perf_counter()
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("a", encoding="utf-8") as f:
            for s in range(0, len(todo), args.batch_size):
                chunk = todo[s : s + args.batch_size]
                pil_imgs = []
                for it in chunk:
                    p = Path(it.get("disp_abs") or it.get("ctc_abs"))
                    with Image.open(p) as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        if max(w, h) > 768:
                            sc = 768.0 / max(w, h)
                            rgb = rgb.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.BICUBIC)
                        pil_imgs.append(rgb.copy())
                raw_preds = predict_raw_batch(model, processor, pil_imgs)
                for it, raw in zip(chunk, raw_preds):
                    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
                    rec = {
                        "crop_id": it["crop_id"],
                        "page_id": it["page_id"],
                        "menu_rating": it["menu_rating"],
                        "label_source": it["label_source"],
                        "final_text": it["final_text"],
                        "pred_l4_v15": it.get("pred_l4_v15", ""),
                        "raw_paddle": raw.strip(),
                        "num_lines": len(lines),
                        "is_multiline": len(lines) >= 2,
                    }
                    cached[str(it["crop_id"])] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done = s + len(chunk)
                if done % (args.batch_size * 25) == 0 or done == len(todo):
                    dt = time.perf_counter() - t0
                    rate = done / max(dt, 1e-3)
                    eta_m = (len(todo) - done) / max(rate, 1e-3) / 60.0
                    ml_so_far = sum(1 for v in cached.values() if v.get("is_multiline"))
                    print(
                        f"[MULTILINE-AUDIT] {done}/{len(todo)} ({rate:.1f} crops/s, ETA {eta_m:.1f}m) | "
                        f"multiline_so_far={ml_so_far}/{len(cached)} ({ml_so_far/max(len(cached),1)*100:.1f}%)",
                        flush=True,
                    )

    # Summary over target set
    results = [cached[str(r["crop_id"])] for r in targets if str(r["crop_id"]) in cached]
    ml = [r for r in results if r["is_multiline"]]
    by_lines = Counter(r["num_lines"] for r in results)
    by_rat = Counter(str(r["menu_rating"]) for r in ml)
    by_src = Counter(r["label_source"] for r in ml)
    summary = {
        "total_checked": len(results),
        "multiline_count": len(ml),
        "multiline_pct": round(len(ml) / max(len(results), 1) * 100.0, 2),
        "single_or_empty_count": len(results) - len(ml),
        "line_count_distribution": dict(sorted(by_lines.items())),
        "multiline_by_rating": dict(by_rat),
        "multiline_by_source": dict(by_src),
        "sample_multiline": [
            {"crop_id": r["crop_id"], "raw_paddle": r["raw_paddle"], "pred_l4_v15": r["pred_l4_v15"]}
            for r in ml[:15]
        ],
    }
    summary_path = OUT_DIR / "paddle_multiline_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sample_multiline"}, indent=2, ensure_ascii=False))
    print("\nSample multiline detected:")
    for s in summary["sample_multiline"][:10]:
        print(f"  {s['crop_id']} | Paddle raw={s['raw_paddle']!r} | L4={s['pred_l4_v15']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
