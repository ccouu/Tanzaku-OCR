#!/usr/bin/env python3
"""Score all unique base real TRAIN crops in l4_v15_batch7_2ep.jsonl (Rank 5/4/3)
with L4_v15 (epoch_02 EMA + Adaptive CharLM v4) and write >80% CER candidates
in the exact schema expected by `serve_high_cer_crop_selector.py`.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_lineage_checkpoint import DEFAULT_VOCAB, _levenshtein, load_arm_arch  # noqa: E402
from scripts.recognition.serve_high_cer_crop_selector import resolve_moved_path  # noqa: E402
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std  # noqa: E402
from src.recognition.canonical_ctc import fold_parenthesis_logits  # noqa: E402
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config  # noqa: E402
from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402
from src.recognition.long_line_inference import stitch_window_logps, window_ranges  # noqa: E402

TRAIN_MANIFEST = ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/manifests/l4_v15_batch7_2ep.jsonl"
CKPT = ROOT / "checkpoints/l4_v15/epoch_02.pt"
CHAR_LM_V4 = ROOT / "data/processed/lexicon/char_lm_4g_v4_2326.json.gz"
OUT_CACHE = ROOT / "outputs/recognition/curation/high_cer_gt80_l4v15_train_20261203/candidates.json"

REVIEW_FILES = (
    ROOT / "reviews/menu_2259_manual_labels.json",
    ROOT / "reviews/menu_batch6_manual_labels.json",
    ROOT / "reviews/menu_batch7_manual_labels.json",
)


def load_menu_ratings() -> tuple[dict[str, int], dict[str, bool]]:
    ratings: dict[str, int] = {}
    hws: dict[str, bool] = {}
    for fp in REVIEW_FILES:
        if not fp.exists():
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        labels = obj.get("labels", {}) if isinstance(obj, dict) else {}
        for _, v in labels.items():
            if not isinstance(v, dict):
                continue
            pid = str(v.get("page_id") or "")
            if not pid:
                continue
            try:
                ratings[pid] = int(v.get("label"))
            except (TypeError, ValueError):
                pass
            if v.get("heavily_handwritten"):
                hws[pid] = True
    return ratings, hws


def make_base_key(r: dict[str, Any]) -> str:
    cid = str(r.get("crop_id") or "").strip()
    if cid:
        return cid
    pid = str(r.get("parent_id") or r.get("source_menu") or "").strip()
    txt = str(r.get("canonical_text") or r.get("text") or "").strip()
    nw = str(r.get("native_width") or "")
    return f"{pid}|{txt}|{nw}"


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    menu_ratings, menu_hws = load_menu_ratings()
    print(f"Loaded {len(menu_ratings)} manual menu ratings.", flush=True)

    # Collect unique base real non-synth TRAIN crops in R5 / R4 / R3
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    with TRAIN_MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            src = str(r.get("source", r.get("split", "")))
            if bool(r.get("is_negative", False)):
                continue
            if any(w in src.lower() for w in ("synth", "renderer", "digits_focus", "l4v11_")):
                continue
            txt = normalize_digits(normalize_parentheses(str(r.get("canonical_text") or r.get("text") or ""))).strip()
            if not txt:
                continue
            bkey = make_base_key(r)
            if bkey in seen_keys:
                continue

            pid = str(r.get("parent_id") or r.get("source_menu") or "")
            rat_raw = r.get("manual_rating", r.get("rating", ""))
            try:
                rating = int(rat_raw)
            except (TypeError, ValueError):
                rating = menu_ratings.get(pid, 0)
            if rating not in (5, 4, 3):
                continue

            raw_img = str(r.get("image_abs") or r.get("image_rel") or "")
            img_p = resolve_moved_path(raw_img)
            if not img_p.exists():
                continue

            seen_keys.add(bkey)
            rows.append(
                {
                    "crop_id": bkey,
                    "split": src,
                    "source_menu": pid,
                    "rating": rating,
                    "is_hw": bool(r.get("heavily_handwritten", False)) or menu_hws.get(pid, False),
                    "orientation_flag": int(r.get("orientation_flag", 0)),
                    "_gt": txt,
                    "_img_path": img_p,
                }
            )

    rank_counts = dict(Counter(f"R{r['rating']}" for r in rows))
    print(
        f"Collected {len(rows)} unique base real R5/R4/R3 TRAIN crops "
        f"({rank_counts}). Scoring with L4_v15...",
        flush=True,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {dev}", flush=True)
    model, c2i, i2c = load_arm_arch(CKPT, "ema", DEFAULT_VOCAB, "l4_h4_conformer2", dev)
    lm_v4 = ImmutableCharNGramLM.load_gz(CHAR_LM_V4)
    dec_cfg = DecodeConfig(
        mode="beam4g_dn",
        alpha_lm=0.30,
        beam_width=5,
        topk_t=6,
        digit_neutral=True,
        routing="r1_short_greedy",
        short_greedy_max_chars=2,
        adaptive_confidence=True,
    )

    # Stream-process in small bucketed chunks so RAM stays <1 GB (never buffer 50k [T,2327] tensors).
    candidates: list[dict[str, Any]] = []
    bucket_buf: dict[int, list[tuple[int, torch.Tensor, int, int]]] = {b: [] for b in V2_RECOGNIZER_BUCKETS}
    processed = 0

    def _score_and_record(row_idx: int, logp: torch.Tensor) -> None:
        r = rows[row_idx]
        pred = normalize_digits(
            normalize_parentheses(str(decode_with_config(logp, i2c, dec_cfg, lm=lm_v4)["text"]))
        ).strip()
        gt = r["_gt"]
        ed = _levenshtein(gt, pred)
        cer = ed / max(1, len(gt))
        if cer > 0.80:
            rel_img = str(r["_img_path"].resolve().relative_to(ROOT.resolve())).replace("\\", "/")
            candidates.append(
                {
                    "crop_id": r["crop_id"],
                    "split": r["split"],
                    "source_menu": r["source_menu"],
                    "rating": r["rating"],
                    "is_hw": r["is_hw"],
                    "gt": gt,
                    "pred": pred,
                    "edits": ed,
                    "gt_len": len(gt),
                    "cer": round(cer, 4),
                    "cer_pct": round(cer * 100.0, 1),
                    "image_rel": rel_img,
                }
            )

    def _flush_bucket(bucket: int) -> None:
        nonlocal processed
        chunk = bucket_buf[bucket]
        if not chunk:
            return
        with torch.inference_mode():
            xs = torch.stack([g[1] for g in chunk], dim=0).to(dev)
            oris = torch.tensor([g[2] for g in chunk], dtype=torch.int64, device=dev)
            vts = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=dev)
            logits = model(xs, oris, vts).detach().cpu().float()
            folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
            for b_i, (row_idx, _, _, vt) in enumerate(chunk):
                lp = F.log_softmax(folded[:vt, b_i, :], dim=-1)
                _score_and_record(row_idx, lp)
        processed += len(chunk)
        bucket_buf[bucket] = []
        if processed % 5000 < 128:
            print(
                f"  scored {processed}/{len(rows)} ({time.perf_counter()-t0:.1f}s) "
                f"gt80_so_far={len(candidates)}",
                flush=True,
            )

    for idx, r in enumerate(rows):
        with Image.open(r["_img_path"]) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(8, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
        w = rgb.width
        ori = r["orientation_flag"]
        if w <= 512:
            vw = max(1, w)
            bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
            t_in, _ = preprocess_crop_per_crop_std(rgb, bucket_width=bucket, valid_width=vw)
            vt = max(1, (vw + 3) // 4)
            bucket_buf[bucket].append((idx, t_in[0], ori, vt))
            if len(bucket_buf[bucket]) >= 128:
                _flush_bucket(bucket)
        else:
            ranges = window_ranges(w, max_width=512, overlap=100)
            win_logps = []
            with torch.inference_mode():
                for left, right in ranges:
                    crop = rgb.crop((left, 0, right, 64))
                    vw = max(1, min(right - left, 512))
                    bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
                    t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
                    vt = max(1, (vw + 3) // 4)
                    logits = model(
                        t_in.to(dev),
                        torch.tensor([ori], dtype=torch.int64, device=dev),
                        torch.tensor([vt], dtype=torch.int64, device=dev),
                    ).detach().cpu().float()
                    folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
                    win_logps.append(F.log_softmax(folded[:vt, 0, :], dim=-1))
            stitched = stitch_window_logps(win_logps, ranges)
            _score_and_record(idx, stitched)
            processed += 1

    for bucket in V2_RECOGNIZER_BUCKETS:
        _flush_bucket(bucket)

    candidates.sort(key=lambda c: (-c["rating"], -c["cer"], c["source_menu"], c["crop_id"]))
    for i, c in enumerate(candidates):
        c["index"] = i

    counts = dict(Counter(f"R{c['rating']}" for c in candidates))
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "checkpoint": str(CKPT.relative_to(ROOT)).replace("\\", "/"),
        "manifest": str(TRAIN_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "cer_threshold": 0.80,
        "total_scored_r3_to_r5": len(rows),
        "total_candidates": len(candidates),
        "counts_by_rank": counts,
        "candidates": candidates,
    }
    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUT_CACHE)
    print(
        f"TRAIN_CANDIDATES_DONE total={len(candidates)} counts={counts} elapsed={payload['elapsed_sec']}s -> {OUT_CACHE}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
