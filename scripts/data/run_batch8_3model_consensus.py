#!/usr/bin/env python3
"""3-Model Local Consensus Inference on Batch 8 PP-OCRv6 crops (zero cloud VLM calls).

Runs sequentially on local RTX 3070 (freeing VRAM between models, with full JSONL resume):
  1. Champion L4_v15 (`l4_h4_conformer2`, EMA arm, 2,326 chars)
  2. Local Qwen3-VL-4B-Instruct (4-bit NF4, bfloat16)
  3. Local PaddleOCR-VL-1.6 (bfloat16)

Measures exact agreement rates across all 3 models (3/3, each 2/3 pair, 0/3 disagree)
and saves `consensus_predictions.jsonl` + `consensus_summary.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.eval_paddleocr_vl_2000 import load_paddleocr_vl, predict_batch as paddle_predict_batch  # noqa: E402
from scripts.data.local_qwen3vl_consensus_labeler import (  # noqa: E402
    canon_text,
    load_qwen3_vl_4bit,
    prepare_upright_for_vlm,
    qwen3_predict_batch,
)
from src.deployment.coreml_export import _canonical_greedy_from_logits, _levenshtein  # noqa: E402
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std  # noqa: E402
from src.recognition.checkpointing import resolve_checkpoint_state  # noqa: E402
from src.recognition.long_line_inference import owned_tokens, window_ranges  # noqa: E402
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state  # noqa: E402

DEFAULT_L4_CKPT = ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/train_2ep/epoch_02.pt"
DEFAULT_STAGE4_TARBALL = ROOT / "outputs/deployment/l4_v15_v180_v6multilang_ipa/l4_v15_v180_v6multilang_stage4_assets.tar.gz"


def load_l4_vocab(vocab_path: Path | None) -> tuple[dict[str, int], dict[int, str]]:
    if vocab_path is not None and vocab_path.is_file():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    else:
        with tarfile.open(DEFAULT_STAGE4_TARBALL, "r:gz") as tf:
            vocab = json.loads(tf.extractfile("vocab.json").read().decode("utf-8"))
    chars = vocab["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    return c2i, i2c


def _char_probs_from_logits(logits_tc: "torch.Tensor | Any") -> tuple[float, float]:
    """Compute (min_emitted_char_prob, max_emitted_char_prob) from [T, C] CTC logits."""
    import numpy as np
    arr = np.asarray(logits_tc, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return (1.0, 1.0)
    # Numerically stable softmax over C
    m = arr.max(axis=-1, keepdims=True)
    ex = np.exp(arr - m)
    probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
    ids = arr.argmax(axis=-1)
    # Collapse consecutive identical non-blank spans and take peak prob per emitted char
    char_probs: list[float] = []
    prev = 0
    cur_peak = 0.0
    for t in range(len(ids)):
        cid = int(ids[t])
        p = float(probs[t, cid])
        if cid == 0:
            if prev != 0:
                char_probs.append(cur_peak)
            prev = 0
            cur_peak = 0.0
        elif cid == prev:
            if p > cur_peak:
                cur_peak = p
        else:
            if prev != 0:
                char_probs.append(cur_peak)
            prev = cid
            cur_peak = p
    if prev != 0:
        char_probs.append(cur_peak)
    if not char_probs:
        return (1.0, 1.0)
    return (round(min(char_probs), 4), round(max(char_probs), 4))


def run_l4_v15_all(
    items: list[dict[str, Any]],
    ckpt_path: Path,
    vocab_path: Path | None,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[dict[str, str], dict[str, tuple[float, float]]]:
    c2i, i2c = load_l4_vocab(vocab_path)
    sd, _, _, _ = resolve_checkpoint_state(ckpt_path, arm_key="ema")
    model = MenuRecognizer(len(c2i) + 1, use_bilstm=True, **ARCH_SPECS["l4_h4_conformer2"])
    load_recognizer_state(model, sd)
    model.to(device).eval()

    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []

    for idx, it in enumerate(items):
        with Image.open(it["ctc_abs"]) as im:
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
    item_win_confs: list[list[tuple[float, float]]] = [[] for _ in item_ranges]
    single_preds: dict[int, str] = {}
    single_confs: dict[int, tuple[float, float]] = {}
    with torch.inference_mode():
        for bucket, group in by_bucket.items():
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().numpy()
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    mn_p, mx_p = _char_probs_from_logits(logits[:vt, b_i, :])
                    if len(item_ranges[orig_idx]) == 1:
                        single_preds[orig_idx] = canon_text(
                            _canonical_greedy_from_logits(logits[:vt, b_i : b_i + 1, :], c2i, i2c)
                        )
                        single_confs[orig_idx] = (mn_p, mx_p)
                    else:
                        item_paths[orig_idx][win_i] = logits[:vt, b_i, :].argmax(axis=-1).tolist()
                        item_win_confs[orig_idx].append((mn_p, mx_p))

    out: dict[str, str] = {}
    confs_out: dict[str, tuple[float, float]] = {}
    for idx, it in enumerate(items):
        if idx in single_preds:
            out[it["crop_id"]] = single_preds[idx]
            confs_out[it["crop_id"]] = single_confs[idx]
        else:
            toks = owned_tokens(item_paths[idx], item_ranges[idx])
            out[it["crop_id"]] = canon_text("".join(i2c[t] for t in toks if t in i2c))
            wcs = item_win_confs[idx]
            confs_out[it["crop_id"]] = (
                min((x[0] for x in wcs), default=1.0),
                max((x[1] for x in wcs), default=1.0),
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, confs_out


def load_cache_jsonl(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        out[str(r["crop_id"])] = str(r.get("pred", ""))
    return out


def run_vlm_cached(
    items: list[dict[str, Any]],
    cache_path: Path,
    model_name: str,
    loader_fn,
    predict_fn,
    batch_size: int,
) -> dict[str, str]:
    cache = load_cache_jsonl(cache_path)
    todo = [it for it in items if it["crop_id"] not in cache]
    print(f"[{model_name}] cached={len(cache)}, todo={len(todo)}", flush=True)
    if not todo:
        return cache

    t0 = time.perf_counter()
    model, processor = loader_fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for s in range(0, len(todo), batch_size):
            chunk = todo[s : s + batch_size]
            pil_imgs = []
            for it in chunk:
                disp = it.get("disp_abs")
                if disp and Path(disp).is_file():
                    with Image.open(disp) as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        if max(w, h) > 768:
                            sc = 768.0 / max(w, h)
                            rgb = rgb.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.BICUBIC)
                        pil_imgs.append(rgb.copy())
                else:
                    pil_imgs.append(prepare_upright_for_vlm(Path(it["ctc_abs"]), int(it["orientation_flag"])))
            preds = predict_fn(model, processor, pil_imgs)
            for it, pred in zip(chunk, preds):
                cache[it["crop_id"]] = pred
                f.write(json.dumps({"crop_id": it["crop_id"], "pred": pred}, ensure_ascii=False) + "\n")
            f.flush()
            done = s + len(chunk)
            if done % (batch_size * 20) == 0 or done == len(todo):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-3)
                eta_min = (len(todo) - done) / max(rate, 1e-3) / 60.0
                print(f"[{model_name}] {done}/{len(todo)} ({rate:.1f} crops/s, ETA {eta_min:.1f}m)", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def classify_agreement(p_l4: str, p_qw: str, p_pd: str) -> tuple[str, str]:
    if p_l4 == p_qw == p_pd:
        return ("agree_3of3", p_l4)
    if p_l4 == p_qw:
        return ("agree_2of3_l4_qwen", p_l4)
    if p_l4 == p_pd:
        return ("agree_2of3_l4_paddle", p_l4)
    if p_qw == p_pd:
        return ("agree_2of3_qwen_paddle", p_qw)
    return ("disagree_all", p_l4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crops-manifest", type=Path, required=True)
    ap.add_argument("--pages-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--l4-ckpt", type=Path, default=DEFAULT_L4_CKPT)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--qwen-batch-size", type=int, default=8)
    ap.add_argument("--paddle-batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_root = args.crops_manifest.resolve().parent

    # Index page metadata (restaurant_name, prefecture, area_code)
    page_meta: dict[str, dict[str, Any]] = {}
    for ln in args.pages_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        page_meta[str(r["page_id"])] = r

    items: list[dict[str, Any]] = []
    for ln in args.crops_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("dropped") or r.get("status") == "dropped":
            continue
        ctc_rel = r.get("ctc_crop") or r.get("image_rel") or ""
        disp_rel = r.get("display_crop") or ""
        ctc_abs = Path(r["image_abs"]) if r.get("image_abs") else (crops_root / ctc_rel)
        disp_abs = (crops_root / disp_rel) if disp_rel else None
        if not ctc_abs.is_file():
            continue
        pid = str(r.get("page_id") or r.get("source_menu") or "")
        pm = page_meta.get(pid, {})
        items.append(
            {
                "crop_id": str(r["crop_id"]),
                "page_id": pid,
                "restaurant_id": str(pm.get("restaurant_id") or r.get("restaurant_id") or ""),
                "restaurant_name": str(pm.get("restaurant_name") or ""),
                "prefecture": str(pm.get("prefecture") or ""),
                "area_code": str(pm.get("area_code") or ""),
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "ctc_abs": str(ctc_abs.resolve()),
                "disp_abs": str(disp_abs.resolve()) if (disp_abs and disp_abs.is_file()) else "",
                "polygon": r.get("polygon"),
            }
        )
    if args.limit > 0:
        items = items[: args.limit]
    print(f"[CONSENSUS] Loaded {len(items)} crops across {len({x['page_id'] for x in items})} pages", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Champion L4_v15 (+ per-character min/max softmax confidence)
    l4_cache_path = out_dir / "preds_l4_v15.jsonl"
    l4_conf_path = out_dir / "l4_char_conf.jsonl"
    l4_preds = load_cache_jsonl(l4_cache_path)
    l4_confs: dict[str, tuple[float, float]] = {}
    if l4_conf_path.is_file():
        for ln in l4_conf_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                l4_confs[str(r["crop_id"])] = (float(r.get("min_p", 1.0)), float(r.get("max_p", 1.0)))

    l4_todo = [it for it in items if it["crop_id"] not in l4_preds or it["crop_id"] not in l4_confs]
    if l4_todo:
        t0 = time.perf_counter()
        new_l4, new_confs = run_l4_v15_all(l4_todo, args.l4_ckpt, args.vocab, device=device)
        with l4_cache_path.open("a", encoding="utf-8") as f_p, l4_conf_path.open("a", encoding="utf-8") as f_c:
            for cid, pred in new_l4.items():
                if cid not in l4_preds:
                    l4_preds[cid] = pred
                    f_p.write(json.dumps({"crop_id": cid, "pred": pred}, ensure_ascii=False) + "\n")
                mn_p, mx_p = new_confs.get(cid, (1.0, 1.0))
                l4_confs[cid] = (mn_p, mx_p)
                f_c.write(json.dumps({"crop_id": cid, "min_p": mn_p, "max_p": mx_p}, ensure_ascii=False) + "\n")
        print(f"[L4_v15] {len(new_l4)} crops (+char conf) done in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        print(f"[L4_v15] All {len(l4_preds)} crops + char conf cached", flush=True)

    # 2. Local Qwen3-VL-4B-Instruct (4-bit)
    qwen_preds = run_vlm_cached(
        items,
        out_dir / "preds_qwen3vl.jsonl",
        "Qwen3-VL-4B",
        load_qwen3_vl_4bit,
        qwen3_predict_batch,
        batch_size=args.qwen_batch_size,
    )

    # 3. Local PaddleOCR-VL-1.6
    paddle_preds = run_vlm_cached(
        items,
        out_dir / "preds_paddleocr_vl.jsonl",
        "PaddleOCR-VL-1.6",
        load_paddleocr_vl,
        paddle_predict_batch,
        batch_size=args.paddle_batch_size,
    )

    # 4. Compute exact & pairwise agreement rates
    bucket_counts: Counter[str] = Counter()
    pair_agree: Counter[str] = Counter()
    page_stats: dict[str, Counter[str]] = defaultdict(Counter)
    rows_out: list[dict[str, Any]] = []

    for it in items:
        cid = it["crop_id"]
        p_l4 = l4_preds.get(cid, "")
        p_qw = qwen_preds.get(cid, "")
        p_pd = paddle_preds.get(cid, "")
        bucket, consensus_text = classify_agreement(p_l4, p_qw, p_pd)
        bucket_counts[bucket] += 1
        page_stats[it["page_id"]][bucket] += 1
        page_stats[it["page_id"]]["total"] += 1
        if p_l4 == p_qw:
            pair_agree["l4_qwen"] += 1
        if p_l4 == p_pd:
            pair_agree["l4_paddle"] += 1
        if p_qw == p_pd:
            pair_agree["qwen_paddle"] += 1

        max_ed = max(_levenshtein(p_l4, p_qw), _levenshtein(p_l4, p_pd), _levenshtein(p_qw, p_pd))
        mn_p, mx_p = l4_confs.get(cid, (1.0, 1.0))
        rows_out.append(
            {
                **it,
                "pred_l4_v15": p_l4,
                "pred_qwen3vl": p_qw,
                "pred_paddleocr_vl": p_pd,
                "agreement_bucket": bucket,
                "consensus_text": consensus_text,
                "max_pairwise_ed": max_ed,
                "l4_min_char_prob": mn_p,
                "l4_max_char_prob": mx_p,
            }
        )

    out_jsonl = out_dir / "consensus_predictions.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(1, len(rows_out))
    summary = {
        "total_crops": len(rows_out),
        "total_pages": len(page_stats),
        "buckets": {
            k: {"count": bucket_counts[k], "pct": round(100.0 * bucket_counts[k] / n, 2)}
            for k in ["agree_3of3", "agree_2of3_l4_qwen", "agree_2of3_l4_paddle", "agree_2of3_qwen_paddle", "disagree_all"]
        },
        "pairwise_exact_agreement_pct": {
            k: round(100.0 * pair_agree[k] / n, 2) for k in ["l4_qwen", "l4_paddle", "qwen_paddle"]
        },
        "consensus_predictions_jsonl": str(out_jsonl),
    }
    (out_dir / "consensus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[CONSENSUS DONE] {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
