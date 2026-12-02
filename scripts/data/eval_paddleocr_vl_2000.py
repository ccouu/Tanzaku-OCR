"""Evaluate PaddlePaddle/PaddleOCR-VL-1.6 (bfloat16, ~0.9B) vs L2_v11 RAW on 2,000 stratified held-out
Japanese menu crops (1,000 Rating-5 Std, 400 Rating-4 Std, 200 Rating-3 Std, 400 Heavily Handwritten).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.local_qwen3vl_consensus_labeler import (
    LABELS_2259,
    canon_text,
    prepare_upright_for_vlm,
    run_l2_v11_batch,
    score_subset,
)
from src.stage4.coreml_export import _levenshtein

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
OUT_JSON = ROOT / "outputs/recognition/experiments/l2_v11_clean_singleline_2ep_20261130/evaluation/eval_paddleocr_vl_16_2000.json"

HELDOUT_MANIFESTS = [
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_val.jsonl",
    ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl",
    ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_test.jsonl",
]


def load_paddleocr_vl(model_id: str = MODEL_ID):
    from transformers import AutoModelForCausalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda").eval()
    model.config.use_cache = True
    return model, processor


def predict_batch(model, processor, pil_images: list[Image.Image], max_new_tokens: int = 64) -> list[str]:
    texts = []
    for _ in pil_images:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    inputs = processor(text=texts, images=pil_images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [canon_text(d) for d in decoded]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model-id", default=MODEL_ID)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels_doc = json.loads(LABELS_2259.read_text(encoding="utf-8"))["labels"]
    label_by_pid = {rec["page_id"]: rec for rec in labels_doc.values()}

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mp in HELDOUT_MANIFESTS:
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ip = Path(r.get("image_abs") or (mp.parent / r.get("ctc_crop", "")))
            tr = canon_text(str(r.get("text") or r.get("canonical_text") or ""))
            if not ip.is_file() or not tr:
                continue
            pid = str(r.get("page_id") or r.get("source_menu") or r.get("crop_id", "").split("__")[0])
            lrec = label_by_pid.get(pid, {})
            rat = str(lrec.get("label") or "")
            if rat not in ("3", "4", "5"):
                continue
            is_hw = bool(lrec.get("heavily_handwritten", False))
            disp_rel = r.get("display_crop") or ""
            disp_p = (mp.parent / disp_rel) if disp_rel else None
            if disp_p is not None and not disp_p.is_file():
                disp_p = None
            item = {
                "crop_id": str(r.get("crop_id") or ip.stem),
                "page_id": pid,
                "img_path": ip.resolve(),
                "disp_path": disp_p.resolve() if disp_p is not None else None,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "truth": tr,
                "rating": rat,
                "is_hw": is_hw,
            }
            if is_hw:
                pools["hw"].append(item)
            else:
                pools[f"r{rat}_std"].append(item)

    rng = random.Random(20261130)
    sample = (
        rng.sample(pools["r5_std"], min(1000, len(pools["r5_std"])))
        + rng.sample(pools["r4_std"], min(400, len(pools["r4_std"])))
        + rng.sample(pools["r3_std"], min(200, len(pools["r3_std"])))
        + rng.sample(pools["hw"], min(400, len(pools["hw"])))
    )
    print(
        f"[INIT] Sampled {len(sample)} held-out crops "
        f"(r5_std={sum(not x['is_hw'] and x['rating']=='5' for x in sample)}, "
        f"r4_std={sum(not x['is_hw'] and x['rating']=='4' for x in sample)}, "
        f"r3_std={sum(not x['is_hw'] and x['rating']=='3' for x in sample)}, "
        f"hw={sum(x['is_hw'] for x in sample)}, "
        f"with_disp={sum(x['disp_path'] is not None for x in sample)})",
        flush=True,
    )

    t_l2 = time.perf_counter()
    l2_preds = run_l2_v11_batch(sample, device=device)
    print(f"[L2_v11] Finished {len(sample)} crops in {time.perf_counter() - t_l2:.1f}s", flush=True)

    t_m0 = time.perf_counter()
    model, processor = load_paddleocr_vl(args.model_id)
    vram_load = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[MODEL] Loaded {args.model_id} in {time.perf_counter() - t_m0:.1f}s | peak VRAM={vram_load:.2f} GB", flush=True)

    t_inf = time.perf_counter()
    p_preds: list[str] = []
    for s in range(0, len(sample), args.batch_size):
        chunk = sample[s : s + args.batch_size]
        imgs = [
            prepare_upright_for_vlm(x["disp_path"], 0)
            if x["disp_path"] is not None
            else prepare_upright_for_vlm(x["img_path"], x["orientation_flag"])
            for x in chunk
        ]
        p_preds.extend(predict_batch(model, processor, imgs))
        done = len(p_preds)
        if done % 200 < args.batch_size or done == len(sample):
            dt = time.perf_counter() - t_inf
            rate = done / max(0.01, dt)
            print(f"[PADDLE-VL] {done}/{len(sample)} ({100*done/len(sample):.1f}%) | {rate:.2f} crops/s", flush=True)

    inf_s = time.perf_counter() - t_inf
    vram_peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    def summarize(idxs: list[int]) -> dict[str, Any]:
        p_pairs = [(p_preds[i], sample[i]["truth"]) for i in idxs]
        l2_pairs = [(l2_preds[i], sample[i]["truth"]) for i in idxs]
        agree_idxs = [i for i in idxs if p_preds[i] == l2_preds[i] and p_preds[i] != ""]
        agree_pairs = [(p_preds[i], sample[i]["truth"]) for i in agree_idxs]
        return {
            "total": len(idxs),
            "paddleocr_vl": score_subset(p_pairs),
            "l2_v11_raw": score_subset(l2_pairs),
            "consensus_agree_n": len(agree_idxs),
            "consensus_agree_pct": round(100.0 * len(agree_idxs) / max(1, len(idxs)), 2),
            "consensus_accuracy": score_subset(agree_pairs),
        }

    all_i = list(range(len(sample)))
    disagree_samples = []
    for i in all_i:
        if not sample[i]["is_hw"] and sample[i]["rating"] == "5" and p_preds[i] != sample[i]["truth"]:
            disagree_samples.append({
                "crop_id": sample[i]["crop_id"],
                "ori": sample[i]["orientation_flag"],
                "truth": sample[i]["truth"],
                "paddle_vl": p_preds[i],
                "l2_v11": l2_preds[i],
            })
            if len(disagree_samples) >= 20:
                break

    report = {
        "model_id": args.model_id,
        "dtype": "bfloat16",
        "batch_size": args.batch_size,
        "peak_vram_gb": round(vram_peak, 2),
        "infer_s": round(inf_s, 2),
        "crops_per_sec": round(len(sample) / max(0.01, inf_s), 2),
        "overall_2000": summarize(all_i),
        "rating5_standard_1000": summarize([i for i in all_i if not sample[i]["is_hw"] and sample[i]["rating"] == "5"]),
        "rating4_standard_400": summarize([i for i in all_i if not sample[i]["is_hw"] and sample[i]["rating"] == "4"]),
        "rating3_standard_200": summarize([i for i in all_i if not sample[i]["is_hw"] and sample[i]["rating"] == "3"]),
        "handwritten_400": summarize([i for i in all_i if sample[i]["is_hw"]]),
        "horizontal_ori0": summarize([i for i in all_i if sample[i]["orientation_flag"] == 0]),
        "vertical_ori1": summarize([i for i in all_i if sample[i]["orientation_flag"] == 1]),
        "sample_r5_std_errors": disagree_samples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_r5_std_errors"}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
