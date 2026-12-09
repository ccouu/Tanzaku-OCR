#!/usr/bin/env python3
"""Head-to-head evaluation: L4_v16 (Stage B Ep5 EMA, 2,330 chars) vs Champion L4_v15 (Ep2 EMA, 2,326 chars).

Evaluates both models under identical FP32 per_crop_std preprocessing + canonical greedy CTC decode on:
  1. Batch 8 held-out eval_test.jsonl (3,064 crops, BOTH unmasked and neighbor-masked, + test_blank)
  2. Clean Held-Out v3 (Batches 3-7 eval_test/eval_val: Overall, Std vs HW, Rating 5/4/3)
  3. Standing cohorts via `src.recognition.standing_evaluation` (GenAI 101-130, Blank25, BorderBlank200)

Saves report to: outputs/recognition/training_runs/l4_v16_batch8_20261206/evaluation/l4_v16_vs_l4_v15_report.json
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.coreml_export import _canonical_greedy_from_logits, _levenshtein
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.long_line_inference import owned_tokens, window_ranges
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state

L4_V15_CKPT = ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/train_2ep/epoch_02.pt"
L4_V15_VOCAB_TAR = ROOT / "outputs/deployment/l4_v15_v180_v6multilang_ipa/l4_v15_v180_v6multilang_stage4_assets.tar.gz"

L4_V16_DIR = ROOT / "outputs/recognition/training_runs/l4_v16_batch8_20261206"
L4_V16_CKPT = L4_V16_DIR / "checkpoints/stage_b/epoch_05.pt"
L4_V16_VOCAB = L4_V16_DIR / "payload/target_vocab_expanded.json"

B8_TEST = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/eval_test.jsonl"
B8_BLANKS = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/batch8_r35_verified_blanks.jsonl"
B8_MASKED_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_ctc_masked"

CLEAN_HELDOUT_FILES = [
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/eval_test.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/eval_val.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_val.jsonl",
    ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl",
    ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_test.jsonl",
]
LABELS_2259 = ROOT / "reviews/menu_2259_manual_labels.json"
LABELS_B7 = ROOT / "reviews/menu_batch7_manual_labels.json"


def load_model(ckpt_path: Path, vocab_chars: list[str], device: torch.device) -> tuple[MenuRecognizer, dict[int, str]]:
    state, _, _, _ = resolve_checkpoint_state(ckpt_path, arm_key="ema")
    arch = dict(ARCH_SPECS["l4_h4_conformer2"])
    model = MenuRecognizer(len(vocab_chars) + 1, **arch).to(device).eval()
    load_recognizer_state(model, state)
    c2i = {c: i + 1 for i, c in enumerate(vocab_chars)}
    i2c = {i + 1: c for i, c in enumerate(vocab_chars)}
    return model, c2i, i2c


def predict_items(
    model: MenuRecognizer,
    c2i: dict[str, int],
    i2c: dict[int, str],
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> list[str]:
    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []
    for idx, it in enumerate(items):
        p = Path(it["img_path"])
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(1, int(round(rgb.width * 64.0 / rgb.height)))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            w = rgb.width
            ori = int(it.get("orientation_flag", 0))
            ranges = window_ranges(w, max_width=512, overlap=100) if w > 512 else [(0, w)]
            item_ranges.append(ranges)
            for wi, (left, right) in enumerate(ranges):
                crop = rgb if (left == 0 and right == w and w <= 512) else rgb.crop((left, 0, right, 64))
                vw = max(1, min(right - left, 512))
                bkt = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
                t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bkt, valid_width=vw)
                vt = max(1, (vw + 3) // 4)
                by_bucket[bkt].append((idx, wi, t_in[0], ori, vt, left, right))

    single_preds: dict[int, str] = {}
    item_paths: list[list[list[int]]] = [[[] for _ in r] for r in item_ranges]
    with torch.inference_mode():
        for bkt, group in by_bucket.items():
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().numpy()
                for bi, (orig_idx, wi, _, _, vt, left, right) in enumerate(chunk):
                    if len(item_ranges[orig_idx]) == 1:
                        single_preds[orig_idx] = _canonical_greedy_from_logits(logits[:vt, bi : bi + 1, :], c2i, i2c).strip()
                    else:
                        item_paths[orig_idx][wi] = logits[:vt, bi, :].argmax(axis=-1).tolist()
    preds: list[str] = []
    for idx in range(len(items)):
        if idx in single_preds:
            preds.append(single_preds[idx])
        else:
            toks = owned_tokens(item_paths[idx], item_ranges[idx])
            preds.append("".join(i2c.get(int(t), "") for t in toks if int(t) > 0).strip())
    return preds


def score_preds(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    edits = chars = exact = 0
    for it, pr in zip(items, preds):
        gt = str(it["gt"]).strip()
        ed = _levenshtein(pr, gt)
        edits += ed
        chars += len(gt)
        if pr == gt:
            exact += 1
    return {
        "crops": len(items),
        "cer_pct": round(edits / max(chars, 1) * 100.0, 2),
        "exact_pct": round(exact / max(len(items), 1) * 100.0, 2),
    }


def score_blanks(preds: list[str]) -> dict[str, Any]:
    clean = sum(1 for p in preds if not p.strip())
    return {
        "crops": len(preds),
        "blank_retention_pct": round(clean / max(len(preds), 1) * 100.0, 2),
        "false_positives": len(preds) - clean,
    }


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tarfile.open(L4_V15_VOCAB_TAR, "r:gz") as tf:
        v15_chars = list(json.loads(tf.extractfile("vocab.json").read().decode("utf-8"))["characters"])
    v16_chars = list(json.loads(L4_V16_VOCAB.read_text(encoding="utf-8"))["characters"])

    # 1. Load Batch 8 eval_test (unmasked + masked) & test_blank
    b8_unmasked: list[dict[str, Any]] = []
    b8_masked: list[dict[str, Any]] = []
    b8_masked_only_idx: list[int] = []
    for ln in B8_TEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        p_orig = Path(r["image_abs"])
        if not p_orig.is_file():
            continue
        cid = str(r["crop_id"])
        p_mask = B8_MASKED_DIR / f"{cid}.png"
        meta = {
            "crop_id": cid,
            "gt": str(r["text"]).strip(),
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "rating": str(r.get("manual_rating", "5")),
            "hw": bool(r.get("heavily_handwritten", False)),
        }
        b8_unmasked.append({**meta, "img_path": str(p_orig)})
        if p_mask.is_file():
            b8_masked_only_idx.append(len(b8_masked))
            b8_masked.append({**meta, "img_path": str(p_mask)})
        else:
            b8_masked.append({**meta, "img_path": str(p_orig)})

    b8_test_blanks: list[dict[str, Any]] = []
    for ln in B8_BLANKS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if str(r.get("split")) != "test":
            continue
        p = Path(r["image_abs"])
        if p.is_file():
            b8_test_blanks.append({"img_path": str(p), "orientation_flag": int(r.get("orientation_flag", 0)), "gt": ""})

    # 2. Load Clean Held-Out v3 (Batches 3-7 eval_test + eval_val)
    menu_meta: dict[str, dict[str, Any]] = {}
    for lf in (LABELS_2259, LABELS_B7):
        if lf.is_file():
            for v in json.loads(lf.read_text(encoding="utf-8")).get("labels", {}).values():
                menu_meta[str(v.get("page_id", ""))] = v

    clean_v3: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for mf in CLEAN_HELDOUT_FILES:
        if not mf.is_file():
            continue
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            if cid in seen_cids:
                continue
            txt = str(r.get("text") or r.get("canonical_text") or "").strip().replace("（", "(").replace("）", ")")
            if not txt:
                continue
            p = Path(r["image_abs"]) if r.get("image_abs") else (mf.parent / str(r.get("ctc_crop") or r.get("image_rel") or ""))
            if not p.is_file():
                continue
            seen_cids.add(cid)
            pid = str(r.get("page_id") or r.get("source_menu") or cid.split("__")[0])
            mm = menu_meta.get(pid, {})
            rat = str(r.get("manual_rating") or mm.get("label") or "?")
            hw = bool(r.get("heavily_handwritten", mm.get("heavily_handwritten", False)))
            clean_v3.append({
                "crop_id": cid,
                "img_path": str(p),
                "gt": txt,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "rating": rat,
                "hw": hw,
            })

    print(
        f"[EVAL] Loaded: B8_test={len(b8_unmasked)} (masked_overlap={len(b8_masked_only_idx)}), "
        f"B8_test_blanks={len(b8_test_blanks)}, Clean_v3={len(clean_v3)}",
        flush=True,
    )

    report: dict[str, Any] = {}
    for name, ckpt, vchars in [
        ("L4_v15_ep2_ema", L4_V15_CKPT, v15_chars),
        ("L4_v16_ep5_ema", L4_V16_CKPT, v16_chars),
    ]:
        t_m = time.perf_counter()
        model, c2i, i2c = load_model(ckpt, vchars, device)
        print(f"[EVAL] Running {name} ({len(vchars)} chars)...", flush=True)

        p_b8_u = predict_items(model, c2i, i2c, b8_unmasked, device)
        p_b8_m = predict_items(model, c2i, i2c, b8_masked, device)
        p_b8_bl = predict_items(model, c2i, i2c, b8_test_blanks, device)
        p_v3 = predict_items(model, c2i, i2c, clean_v3, device)

        def split_by_hw(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
            std_i, std_p, hw_i, hw_p = [], [], [], []
            for it, pr in zip(items, preds):
                if it["hw"]:
                    hw_i.append(it); hw_p.append(pr)
                else:
                    std_i.append(it); std_p.append(pr)
            return {
                "overall": score_preds(items, preds),
                "printed": score_preds(std_i, std_p),
                "handwritten": score_preds(hw_i, hw_p),
            }

        def r5_r4_hw(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
            buckets = defaultdict(lambda: ([], []))
            for it, pr in zip(items, preds):
                k = f"R{it['rating']}_{'hw' if it['hw'] else 'std'}"
                buckets[k][0].append(it); buckets[k][1].append(pr)
            return {k: score_preds(v[0], v[1]) for k, v in sorted(buckets.items())}

        m_only_items = [b8_masked[i] for i in b8_masked_only_idx]
        m_only_p_unm = [p_b8_u[i] for i in b8_masked_only_idx]
        m_only_p_msk = [p_b8_m[i] for i in b8_masked_only_idx]

        # Standing cohorts (GenAI 101-130, Blank25, BorderBlank200) via shared standing_evaluation
        standing_res: dict[str, Any] = {}
        try:
            from src.recognition.standing_evaluation import evaluate as eval_standing, load_cohorts
            cohorts = load_cohorts()
            standing_res = eval_standing(model, i2c, cohorts, device=device, input_norm_mode="per_crop_std")
        except Exception as e:
            standing_res = {"note": f"standing_evaluation unavailable: {e}"}

        report[name] = {
            "batch8_eval_test_unmasked": split_by_hw(b8_unmasked, p_b8_u),
            "batch8_eval_test_masked": split_by_hw(b8_masked, p_b8_m),
            "batch8_overlap_subset_only": {
                "unmasked_input": score_preds(m_only_items, m_only_p_unm),
                "masked_input": score_preds(m_only_items, m_only_p_msk),
            },
            "batch8_test_blanks": score_blanks(p_b8_bl),
            "clean_heldout_v3": {
                **split_by_hw(clean_v3, p_v3),
                "by_rating_hw": r5_r4_hw(clean_v3, p_v3),
            },
            "standing_cohorts": standing_res,
            "elapsed_sec": round(time.perf_counter() - t_m, 1),
        }
        del model
        torch.cuda.empty_cache()

    out_path = L4_V16_DIR / "evaluation/l4_v16_vs_l4_v15_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
