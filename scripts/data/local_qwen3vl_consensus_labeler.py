"""Local RTX 3070 (8GB) Qwen3-VL-4B-Instruct (4-bit NF4) + L2_v11 Consensus Labeler.

Modes:
  1. --mode benchmark200:
       Benchmarks Qwen3-VL-4B (4-bit) vs L2_v11 RAW vs their exact-agreement consensus on
       200 held-out Rating-5 crops (100 Standard + 100 Heavily Handwritten, both H and V)
       against verified ground truth, measuring CER, agreement rate, consensus CER, VRAM, and speed.
  2. --mode batch6:
       Runs L2_v11 RAW + Qwen3-VL-4B (4-bit) on all extracted PP-OCRv6 Batch 6 crops with
       incremental JSONL persistence and clean resume support.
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

from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.long_line_inference import owned_tokens, window_ranges
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.deployment.coreml_export import _canonical_greedy_from_logits, _levenshtein
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std

CKPT_V11 = ROOT / "outputs/recognition/training_runs/l2_v11_clean_singleline_2ep_20261130/downloads/l2_v11_2ep/epoch_02.pt"
VOCAB_PATH = ROOT / "checkpoints/l2_v08/vocab.json"
LABELS_2259 = ROOT / "reviews/menu_2259_manual_labels.json"
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"

OCR_PROMPT = (
    "Transcribe the exact text shown in this Japanese restaurant menu crop. "
    "Output ONLY the transcribed text on one line with no explanation, quotes, or markdown. "
    "If there is no readable text, output <BLANK>."
)


def canon_text(s: str) -> str:
    s = s.strip().replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("（", "(").replace("）", ")")
    if s in ("<BLANK>", "BLANK", "なし", "無し"):
        return ""
    return s


def load_l2_v11(device: torch.device) -> tuple[MenuRecognizer, dict[str, int], dict[int, str]]:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    chars = vocab["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    sd, _, _, _ = resolve_checkpoint_state(CKPT_V11, arm_key="raw")
    model = MenuRecognizer(len(chars) + 1, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    load_recognizer_state(model, sd)
    model.to(device).eval()
    return model, c2i, i2c


def run_l2_v11_batch(
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> list[str]:
    model, c2i, i2c = load_l2_v11(device)
    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []

    for idx, it in enumerate(items):
        with Image.open(it["img_path"]) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(1, int(round(rgb.width * 64.0 / rgb.height)))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            w = rgb.width
            ori = int(it["orientation_flag"])
            ranges = window_ranges(w, max_width=512, overlap=100) if w > 512 else [(0, w)]
            item_ranges.append(ranges)
            for win_i, (left, right) in enumerate(ranges):
                crop = rgb if (left == 0 and right == w and w <= 512) else rgb.crop((left, 0, right, 64))
                vw = max(1, min(right - left, 512))
                bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
                t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
                vt = max(1, (vw + 3) // 4)
                by_bucket[bucket].append((idx, win_i, t_in[0], ori, vt))

    item_paths: list[list[list[int]]] = [[[] for _ in r] for r in item_ranges]
    single_preds: dict[int, str] = {}
    with torch.inference_mode():
        for bucket, group in by_bucket.items():
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().numpy()
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    if len(item_ranges[orig_idx]) == 1:
                        single_preds[orig_idx] = canon_text(
                            _canonical_greedy_from_logits(logits[:vt, b_i : b_i + 1, :], c2i, i2c)
                        )
                    else:
                        item_paths[orig_idx][win_i] = logits[:vt, b_i, :].argmax(axis=-1).tolist()

    preds = [""] * len(items)
    for idx in range(len(items)):
        if idx in single_preds:
            preds[idx] = single_preds[idx]
        else:
            toks = owned_tokens(item_paths[idx], item_ranges[idx])
            preds[idx] = canon_text("".join(i2c[t] for t in toks if t in i2c))

    # Free L2_v11 from VRAM before loading Qwen3-VL-4B
    del model
    torch.cuda.empty_cache()
    return preds


def load_qwen3_vl_4bit(model_id: str = MODEL_ID):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return model, processor


def prepare_upright_for_vlm(img_path: Path, orientation_flag: int) -> Image.Image:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        # Vertical CTC crops were rotated 90 deg CCW -> rotate 90 deg CW (ROTATE_270) back to upright!
        if int(orientation_flag) == 1:
            rgb = rgb.transpose(Image.Transpose.ROTATE_270)
        # Upscale very small strips slightly if min side < 56 so vision encoder patches stay crisp
        w, h = rgb.size
        if min(w, h) < 56:
            scale = 56.0 / max(1, min(w, h))
            rgb = rgb.resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), Image.Resampling.BICUBIC)
        # Cap longest side to 768 to keep vision tokens fast and VRAM low
        w, h = rgb.size
        if max(w, h) > 768:
            scale = 768.0 / max(w, h)
            rgb = rgb.resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), Image.Resampling.BICUBIC)
        return rgb.copy()


def qwen3_predict_batch(
    model,
    processor,
    pil_images: list[Image.Image],
    max_new_tokens: int = 64,
) -> list[str]:
    texts = []
    for _ in pil_images:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": OCR_PROMPT},
                ],
            }
        ]
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    inputs = processor(text=texts, images=pil_images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [canon_text(d) for d in decoded]


def score_subset(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    edits = sum(_levenshtein(p, t) for p, t in pairs)
    chars = sum(len(t) for _, t in pairs)
    exact = sum(1 for p, t in pairs if p == t)
    return {
        "n": len(pairs),
        "cer_pct": round(100.0 * edits / max(1, chars), 2),
        "exact_pct": round(100.0 * exact / max(1, len(pairs)), 2),
    }


def run_benchmark200(batch_size: int) -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels_doc = json.loads(LABELS_2259.read_text(encoding="utf-8"))["labels"]
    label_by_pid = {rec["page_id"]: rec for rec in labels_doc.values()}

    manifests = [
        ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl",
        ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl",
    ]
    std_pool, hw_pool = [], []
    for mp in manifests:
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
            if str(lrec.get("label")) != "5":
                continue
            item = {
                "crop_id": r.get("crop_id") or ip.stem,
                "img_path": ip,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "truth": tr,
                "is_hw": bool(lrec.get("heavily_handwritten", False)),
            }
            (hw_pool if item["is_hw"] else std_pool).append(item)

    rng = random.Random(20261130)
    sample = rng.sample(std_pool, min(100, len(std_pool))) + rng.sample(hw_pool, min(100, len(hw_pool)))
    print(f"[BENCH] Sampled {len(sample)} Rating-5 held-out crops (std={sum(not x['is_hw'] for x in sample)}, hw={sum(x['is_hw'] for x in sample)})", flush=True)

    t_l2 = time.perf_counter()
    l2_preds = run_l2_v11_batch(sample, device=device)
    print(f"[BENCH] L2_v11 RAW done in {time.perf_counter() - t_l2:.1f}s", flush=True)

    t_q0 = time.perf_counter()
    model, processor = load_qwen3_vl_4bit()
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[BENCH] Loaded {MODEL_ID} (4-bit NF4) in {time.perf_counter() - t_q0:.1f}s | peak VRAM={vram_gb:.2f} GB", flush=True)

    t_inf = time.perf_counter()
    q_preds: list[str] = []
    for s in range(0, len(sample), batch_size):
        chunk = sample[s : s + batch_size]
        imgs = [prepare_upright_for_vlm(x["img_path"], x["orientation_flag"]) for x in chunk]
        q_preds.extend(qwen3_predict_batch(model, processor, imgs))
    inf_s = time.perf_counter() - t_inf
    vram_peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    def summarize(idxs: list[int]) -> dict[str, Any]:
        q_pairs = [(q_preds[i], sample[i]["truth"]) for i in idxs]
        l2_pairs = [(l2_preds[i], sample[i]["truth"]) for i in idxs]
        agree_idxs = [i for i in idxs if q_preds[i] == l2_preds[i] and q_preds[i] != ""]
        agree_pairs = [(q_preds[i], sample[i]["truth"]) for i in agree_idxs]
        return {
            "total": len(idxs),
            "qwen3_vl_4b": score_subset(q_pairs),
            "l2_v11_raw": score_subset(l2_pairs),
            "consensus_agree_n": len(agree_idxs),
            "consensus_agree_pct": round(100.0 * len(agree_idxs) / max(1, len(idxs)), 2),
            "consensus_accuracy": score_subset(agree_pairs),
        }

    all_i = list(range(len(sample)))
    std_i = [i for i in all_i if not sample[i]["is_hw"]]
    hw_i = [i for i in all_i if sample[i]["is_hw"]]
    h_i = [i for i in all_i if sample[i]["orientation_flag"] == 0]
    v_i = [i for i in all_i if sample[i]["orientation_flag"] == 1]

    report = {
        "model_id": MODEL_ID,
        "quantization": "4bit_nf4_bf16",
        "batch_size": batch_size,
        "peak_vram_gb": round(vram_peak, 2),
        "qwen_infer_s": round(inf_s, 2),
        "crops_per_sec": round(len(sample) / max(0.01, inf_s), 2),
        "overall_200": summarize(all_i),
        "rating5_standard_100": summarize(std_i),
        "rating5_handwritten_100": summarize(hw_i),
        "horizontal_ori0": summarize(h_i),
        "vertical_ori1": summarize(v_i),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = ROOT / "outputs/recognition/training_runs/l2_v11_clean_singleline_2ep_20261130/evaluation/benchmark_qwen3vl4b_200.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


def run_batch6(crops_manifest: Path, out_jsonl: Path, batch_size: int) -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in crops_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_dir = crops_manifest.parent
    items: list[dict[str, Any]] = []
    for r in rows:
        rel = r.get("ctc_crop") or r.get("image_rel") or ""
        ip = Path(r["image_abs"]) if r.get("image_abs") else (base_dir / rel)
        if not ip.is_file():
            ip = ROOT / rel
        if not ip.is_file():
            continue
        disp_rel = r.get("display_crop") or ""
        disp_p = (base_dir / disp_rel) if disp_rel else None
        if disp_p is not None and not disp_p.is_file():
            disp_p = None
        items.append({
            "crop_id": str(r.get("crop_id") or ip.stem),
            "page_id": str(r.get("page_id") or r.get("source_menu") or ip.stem.split("__")[0]),
            "split": str(r.get("split") or "train"),
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "img_path": ip.resolve(),
            "disp_path": disp_p.resolve() if disp_p is not None else None,
            "ctc_crop": str(rel),
        })

    done_ids: set[str] = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(str(json.loads(line)["crop_id"]))
                except Exception:
                    pass

    todo = [it for it in items if it["crop_id"] not in done_ids]
    print(f"[BATCH6] Total crops={len(items)} | Already done={len(done_ids)} | Todo={len(todo)}", flush=True)
    if not todo:
        return 0

    # 1. Fast L2_v11 RAW pass on all remaining Batch 6 crops (~60s)
    t_l2 = time.perf_counter()
    l2_preds = run_l2_v11_batch(todo, device=device)
    print(f"[BATCH6] L2_v11 RAW finished {len(todo)} crops in {time.perf_counter() - t_l2:.1f}s", flush=True)

    # 2. Qwen3-VL-4B (4-bit NF4) incremental labeling pass
    model, processor = load_qwen3_vl_4bit()
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[BATCH6] Loaded {MODEL_ID} (4-bit NF4), peak VRAM={vram_gb:.2f} GB. Starting inference...", flush=True)

    agree_count = 0
    processed = 0
    t_inf = time.perf_counter()
    with out_jsonl.open("a", encoding="utf-8") as f:
        for s in range(0, len(todo), batch_size):
            chunk = todo[s : s + batch_size]
            imgs = [
                prepare_upright_for_vlm(x["disp_path"], 0)
                if x.get("disp_path") is not None
                else prepare_upright_for_vlm(x["img_path"], x["orientation_flag"])
                for x in chunk
            ]
            q_chunk = qwen3_predict_batch(model, processor, imgs)
            for j, (it, q_txt) in enumerate(zip(chunk, q_chunk)):
                l2_txt = l2_preds[s + j]
                exact_agree = bool(q_txt == l2_txt and q_txt != "")
                if exact_agree:
                    agree_count += 1
                ed = _levenshtein(q_txt, l2_txt)
                rec = {
                    "crop_id": it["crop_id"],
                    "page_id": it["page_id"],
                    "split": it["split"],
                    "orientation_flag": it["orientation_flag"],
                    "image_abs": str(it["img_path"]),
                    "ctc_crop": it["ctc_crop"],
                    "qwen3_vl_text": q_txt,
                    "l2_v11_text": l2_txt,
                    "exact_agree": exact_agree,
                    "edit_distance": ed,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                processed += 1
            f.flush()
            if processed % 400 < batch_size or processed == len(todo):
                dt = time.perf_counter() - t_inf
                rate = processed / max(0.01, dt)
                eta_m = (len(todo) - processed) / max(0.01, rate) / 60.0
                print(
                    f"[BATCH6] {processed}/{len(todo)} ({100*processed/len(todo):.1f}%) | "
                    f"agree={agree_count} ({100*agree_count/max(1,processed):.1f}%) | "
                    f"{rate:.2f} crops/s | ETA={eta_m:.1f} min",
                    flush=True,
                )

    print(f"[BATCH6] COMPLETE: {processed} crops labeled in {(time.perf_counter() - t0)/60:.1f} min -> {out_jsonl}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("benchmark200", "batch6"), required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--crops-manifest",
        type=Path,
        default=ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops/crops_manifest.jsonl",
    )
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/local_consensus/batch6_qwen3vl_l2v11.jsonl",
    )
    args = ap.parse_args()
    if args.mode == "benchmark200":
        return run_benchmark200(args.batch_size)
    return run_batch6(args.crops_manifest, args.out_jsonl, args.batch_size)


if __name__ == "__main__":
    raise SystemExit(main())
