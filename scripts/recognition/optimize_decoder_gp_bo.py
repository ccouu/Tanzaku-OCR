#!/usr/bin/env python3
"""Gaussian Process Bayesian Optimization (Matérn-5/2 + Expected Improvement)
for L4_v19 CharLM v5 + Adaptive Confidence-Gated Beam + Lexicon v6 CTC Recovery.

Strictly optimizes on VAL (`Batch 8 eval_val.jsonl`, 3,794 crops) and evaluates
unbiased generalization on untouched held-out TEST (`Batch 8 eval_test.jsonl`, 3,064 crops)
and `Clean Held-Out v3` (6,812 crops).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import (
    B8_MASKED_DIR,
    B8_TEST,
    CLEAN_HELDOUT_FILES,
    LABELS_2259,
    LABELS_B7,
    load_model,
)
from src.layout.ctc_fuzzy_recovery import _levenshtein, ctc_forward_logprob
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import bucket_image, stitch_window_logps, window_ranges
from src.recognition.preprocessing import normalize_crop_tensor

V19_CKPT = ROOT / "checkpoints/l4_v19/epoch_01.pt"
V19_VOCAB = ROOT / "checkpoints/l4_v19/vocab.json"
CHARLM_V5 = ROOT / "data/processed/lexicon/char_lm_4g_v5_2326.json.gz"
LEXICON_V6 = ROOT / "data/processed/lexicon/lexicon_index_v6_20261204.json.gz"
B8_VAL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/eval_val.jsonl"
OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/l4_v19_decoder_gp_bo_20261206"

PRICE_RE = re.compile(r"^[¥￥$€0-9,.\-+~〜円税込抜\s()（）/]+$")


def canon(text: str) -> str:
    return normalize_digits(normalize_parentheses(text)).strip()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def is_price_or_num(gt: str) -> bool:
    s = canon(gt)
    return bool(s) and any(ch.isdigit() for ch in s) and bool(PRICE_RE.match(s))


def load_b8_items(manifest_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        p_orig = Path(r["image_abs"])
        if not p_orig.is_file():
            continue
        cid = str(r["crop_id"])
        p_mask = B8_MASKED_DIR / f"{cid}.png"
        gt = canon(str(r.get("text") or r.get("canonical_text") or ""))
        if not gt:
            continue
        items.append(
            {
                "crop_id": cid,
                "img_path": str(p_mask if p_mask.is_file() else p_orig),
                "gt": gt,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "rating": str(r.get("manual_rating", "5")),
                "hw": bool(r.get("heavily_handwritten", False)),
            }
        )
    return items


def load_clean_v3_items() -> list[dict[str, Any]]:
    menu_meta: dict[str, dict[str, Any]] = {}
    for lf in (LABELS_2259, LABELS_B7):
        if lf.is_file():
            for v in json.loads(lf.read_text(encoding="utf-8")).get("labels", {}).values():
                menu_meta[str(v.get("page_id", ""))] = v
    items, seen = [], set()
    for mf in CLEAN_HELDOUT_FILES:
        if not mf.is_file():
            continue
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            if cid in seen:
                continue
            gt = canon(str(r.get("text") or r.get("canonical_text") or ""))
            if not gt:
                continue
            p = Path(r["image_abs"]) if r.get("image_abs") else (mf.parent / str(r.get("ctc_crop") or r.get("image_rel") or ""))
            if not p.is_file():
                continue
            seen.add(cid)
            pid = str(r.get("page_id") or r.get("source_menu") or cid.split("__")[0])
            mm = menu_meta.get(pid, {})
            items.append(
                {
                    "crop_id": cid,
                    "img_path": str(p),
                    "gt": gt,
                    "orientation_flag": int(r.get("orientation_flag", 0)),
                    "rating": str(r.get("manual_rating") or mm.get("label") or "?"),
                    "hw": bool(r.get("heavily_handwritten", mm.get("heavily_handwritten", False))),
                }
            )
    return items


@torch.inference_mode()
def cache_canonical_logps(
    model: torch.nn.Module,
    c2i: dict[str, int],
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> list[np.ndarray]:
    """Run L4_v19 once and return list of compact float16 [valid_T, C] canonical log-probs."""
    t0 = time.perf_counter()
    results: list[np.ndarray | None] = [None] * len(items)
    # Group single-window crops by bucket width for fast GPU batching
    by_bucket: dict[int, list[tuple[int, torch.Tensor, int, int]]] = defaultdict(list)
    long_items: list[tuple[int, Image.Image, int]] = []

    for idx, it in enumerate(items):
        with Image.open(it["img_path"]) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                new_w = max(4, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                rgb = rgb.resize((new_w, 64), Image.Resampling.BICUBIC)
            if rgb.width > 512:
                long_items.append((idx, rgb.copy(), int(it["orientation_flag"])))
            else:
                fitted, meta = bucket_image(rgb, max_width=512)
                arr = np.asarray(fitted, dtype=np.float32) / 255.0
                x = normalize_crop_tensor(
                    torch.from_numpy(arr).permute(2, 0, 1),
                    "per_crop_std",
                    std_floor=0.05,
                    valid_width=rgb.width,
                )
                by_bucket[int(meta["canvas"])].append((idx, x, int(it["orientation_flag"]), int(meta["input_length"])))

    for _, group in by_bucket.items():
        for s in range(0, len(group), batch_size):
            chunk = group[s : s + batch_size]
            xs = torch.stack([g[1] for g in chunk], dim=0).to(device)
            oris = torch.tensor([g[2] for g in chunk], dtype=torch.long, device=device)
            lens = torch.tensor([g[3] for g in chunk], dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                raw = model(xs, oris, lens)  # [T_max, B, C]
            raw = raw.float().cpu()
            pooled = fold_parenthesis_logits(raw, c2i, drop_aliases=False)
            lps = pooled.log_softmax(-1)  # [T_max, B, C]
            for b_i, (orig_idx, _, _, valid_t) in enumerate(chunk):
                results[orig_idx] = lps[:valid_t, b_i, :].numpy().astype(np.float16)

    for orig_idx, strip, ori in long_items:
        ranges = window_ranges(strip.width, max_width=512, overlap=100)
        win_lps = []
        for left, right in ranges:
            fitted, meta = bucket_image(strip.crop((left, 0, right, 64)), max_width=512)
            arr = np.asarray(fitted, dtype=np.float32) / 255.0
            x = normalize_crop_tensor(
                torch.from_numpy(arr).permute(2, 0, 1),
                "per_crop_std",
                std_floor=0.05,
                valid_width=right - left,
            )
            valid_t = int(meta["input_length"])
            raw = model(
                x[None].to(device),
                torch.tensor([ori], dtype=torch.long, device=device),
                torch.tensor([valid_t], dtype=torch.long),
            )[:valid_t, 0].float().cpu()
            pooled = fold_parenthesis_logits(raw[:, None, :], c2i, drop_aliases=False)[:, 0]
            win_lps.append(pooled.log_softmax(-1))
        stitched = stitch_window_logps(win_lps, ranges)
        results[orig_idx] = stitched.numpy().astype(np.float16)

    print(f"[CACHE] {len(items)} crops cached in {time.perf_counter() - t0:.1f}s", flush=True)
    return [r for r in results if r is not None]


def evaluate_decode_config(
    logps_f16: list[np.ndarray],
    items: list[dict[str, Any]],
    i2c: dict[int, str],
    lm: ImmutableCharNGramLM,
    cfg: DecodeConfig,
) -> tuple[dict[str, Any], list[str]]:
    t0 = time.perf_counter()
    preds: list[str] = []
    tiers: dict[str, int] = defaultdict(int)
    slices: dict[str, list[int]] = {
        "overall": [0, 0, 0, 0],  # ed, ref_chars, exact, count
        "printed": [0, 0, 0, 0],
        "handwritten": [0, 0, 0, 0],
        "short_le2": [0, 0, 0, 0],
        "price_num": [0, 0, 0, 0],
    }

    for lp_f16, it in zip(logps_f16, items):
        lp_t = torch.from_numpy(lp_f16.astype(np.float32))
        dec = decode_with_config(lp_t, i2c, cfg, lm=lm)
        pred = canon(dec["text"])
        preds.append(pred)
        tiers[str(dec.get("route_used", ""))] += 1
        gt = it["gt"]
        ed = edit_distance(pred, gt)
        ex = int(pred == gt)
        n = len(gt)

        def acc(key: str) -> None:
            s = slices[key]
            s[0] += ed
            s[1] += n
            s[2] += ex
            s[3] += 1

        acc("overall")
        acc("handwritten" if it["hw"] else "printed")
        if n <= 2:
            acc("short_le2")
        if is_price_or_num(gt):
            acc("price_num")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "ms_per_crop": round(elapsed_ms / max(1, len(items)), 3),
        "routes": dict(tiers),
    }
    for k, (ed, ref_c, ex, cnt) in slices.items():
        out[k] = {
            "crops": cnt,
            "cer_pct": round(100.0 * ed / max(1, ref_c), 3),
            "exact_pct": round(100.0 * ex / max(1, cnt), 3),
        }
    return out, preds


def gp_bo_optimize_decoder(
    val_logps: list[np.ndarray],
    val_items: list[dict[str, Any]],
    i2c: dict[int, str],
    lm: ImmutableCharNGramLM,
    n_init: int = 12,
    n_iter: int = 28,
    seed: int = 42,
) -> dict[str, Any]:
    """Matérn-5/2 Gaussian Process + Expected Improvement over 7 continuous adaptive CharLM params."""
    bounds = np.array(
        [
            [0.05, 0.70],  # 0: alpha_lm
            [0.75, 0.99],  # 1: tier0_min_prob
            [1.50, 6.50],  # 2: tier0_min_margin
            [0.35, 0.85],  # 3: tier2_min_prob
            [0.50, 3.50],  # 4: tier2_min_margin
            [1.00, 5.00],  # 5: blank_rescue_margin
            [1.50, 6.50],  # 6: confident_frame_margin
        ],
        dtype=np.float64,
    )
    names = [
        "alpha_lm",
        "tier0_min_prob",
        "tier0_min_margin",
        "tier2_min_prob",
        "tier2_min_margin",
        "blank_rescue_margin",
        "confident_frame_margin",
    ]
    lo, hi = bounds[:, 0], bounds[:, 1]

    def to_unit(x: np.ndarray) -> np.ndarray:
        return (x - lo) / (hi - lo)

    def from_unit(u: np.ndarray) -> np.ndarray:
        return lo + np.clip(u, 0.0, 1.0) * (hi - lo)

    def make_cfg(x: np.ndarray) -> DecodeConfig:
        # Enforce tier2 <= tier0 cleanly
        t0_p = float(x[1])
        t2_p = min(float(x[3]), t0_p - 0.03)
        t0_m = float(x[2])
        t2_m = min(float(x[4]), t0_m - 0.25)
        return DecodeConfig(
            mode="beam4g_dn",
            alpha_lm=round(float(x[0]), 4),
            beam_width=5,
            topk_t=6,
            digit_neutral=True,
            routing="r1_short_greedy",
            short_greedy_max_chars=2,
            adaptive_confidence=True,
            tier0_min_prob=round(t0_p, 4),
            tier0_min_margin=round(t0_m, 4),
            tier2_min_prob=round(t2_p, 4),
            tier2_min_margin=round(t2_m, 4),
            tier2_beam_width=8,
            tier2_topk_t=10,
            blank_skip_logp=-0.005,
            blank_rescue_margin=round(float(x[5]), 4),
            confident_frame_margin=round(float(x[6]), 4),
        )

    baseline_x = np.array([0.30, 0.92, 4.0, 0.60, 1.5, 2.5, 4.0], dtype=np.float64)
    lhs = LatinHypercube(d=len(names), seed=seed)
    init_points = [baseline_x] + [from_unit(u) for u in lhs.random(n=n_init - 1)]

    X_obs: list[np.ndarray] = []
    y_obs: list[float] = []
    history: list[dict[str, Any]] = []

    def eval_point(trial_idx: int, x: np.ndarray, phase: str) -> float:
        cfg = make_cfg(x)
        metrics, _ = evaluate_decode_config(val_logps, val_items, i2c, lm, cfg)
        cer = float(metrics["overall"]["cer_pct"])
        X_obs.append(to_unit(x))
        y_obs.append(cer)
        rec = {
            "trial": trial_idx,
            "phase": phase,
            "val_cer_pct": cer,
            "val_exact_pct": metrics["overall"]["exact_pct"],
            "val_printed_cer": metrics["printed"]["cer_pct"],
            "val_hw_cer": metrics["handwritten"]["cer_pct"],
            "val_price_exact": metrics["price_num"]["exact_pct"],
            "ms_per_crop": metrics["ms_per_crop"],
            "params": {k: round(float(v), 4) for k, v in zip(names, x)},
            "config": asdict(cfg),
        }
        history.append(rec)
        print(
            f"[GP-BO {trial_idx:02d}/{n_init + n_iter - 1:02d} {phase:4s}] "
            f"VAL CER={cer:.3f}% | Ex={metrics['overall']['exact_pct']:.2f}% | "
            f"Prt={metrics['printed']['cer_pct']:.3f}% | HW={metrics['handwritten']['cer_pct']:.3f}% | "
            f"PriceEx={metrics['price_num']['exact_pct']:.2f}% | {metrics['ms_per_crop']:.2f}ms | "
            f"alpha={cfg.alpha_lm:.3f} t0p={cfg.tier0_min_prob:.2f} t2p={cfg.tier2_min_prob:.2f}",
            flush=True,
        )
        return cer

    for i, x in enumerate(init_points):
        eval_point(i, x, "init")

    rng = np.random.default_rng(seed + 100)
    for step in range(n_iter):
        X_arr = np.vstack(X_obs)
        y_arr = np.asarray(y_obs, dtype=np.float64)
        y_mean, y_std = float(y_arr.mean()), max(1e-6, float(y_arr.std()))
        y_norm = (y_arr - y_mean) / y_std

        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(len(names)), length_scale_bounds=(0.05, 5.0), nu=2.5) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1))
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=seed + step)
        gp.fit(X_arr, y_norm)

        # Evaluate Expected Improvement over 4,096 quasi-random candidates + local perturbations around best
        best_idx = int(np.argmin(y_norm))
        cand_global = rng.uniform(0.0, 1.0, size=(3072, len(names)))
        cand_local = np.clip(X_arr[best_idx] + rng.normal(0.0, 0.08, size=(1024, len(names))), 0.0, 1.0)
        cands = np.vstack([cand_global, cand_local])
        mu, sigma = gp.predict(cands, return_std=True)
        sigma = np.maximum(sigma, 1e-9)
        y_best = float(y_norm[best_idx])
        imp = y_best - mu - 0.01  # minimize CER
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
        next_u = cands[int(np.argmax(ei))]
        eval_point(n_init + step, from_unit(next_u), "bo")

    best_rec = min(history, key=lambda r: (r["val_cer_pct"], r["ms_per_crop"]))
    # Also sweep discrete routing & short_greedy_max_chars around the GP-BO winner
    best_cfg = DecodeConfig(**best_rec["config"])
    discrete_checks = []
    for routing in ("r1_short_greedy", "r2_short_and_numeric_guard", "none"):
        for short_max in (1, 2, 3):
            if routing == "none" and short_max != 2:
                continue
            cand_cfg = DecodeConfig(**{**asdict(best_cfg), "routing": routing, "short_greedy_max_chars": short_max})
            m, _ = evaluate_decode_config(val_logps, val_items, i2c, lm, cand_cfg)
            discrete_checks.append(
                {
                    "routing": routing,
                    "short_greedy_max_chars": short_max,
                    "val_cer_pct": m["overall"]["cer_pct"],
                    "val_exact_pct": m["overall"]["exact_pct"],
                    "val_short_cer": m["short_le2"]["cer_pct"],
                    "val_price_exact": m["price_num"]["exact_pct"],
                    "ms_per_crop": m["ms_per_crop"],
                    "config": asdict(cand_cfg),
                }
            )
            print(
                f"[DISCRETE] routing={routing:26s} short_max={short_max} | "
                f"VAL CER={m['overall']['cer_pct']:.3f}% | ShortCER={m['short_le2']['cer_pct']:.3f}% | "
                f"PriceEx={m['price_num']['exact_pct']:.2f}%",
                flush=True,
            )

    winner = min(discrete_checks, key=lambda r: (r["val_cer_pct"], r["ms_per_crop"]))
    return {
        "baseline_val": history[0],
        "gp_bo_best_continuous": best_rec,
        "discrete_sweep": discrete_checks,
        "winner": winner,
        "history": history,
    }


def build_lexicon_index(lex_path: Path, c2i: dict[str, int]) -> tuple[set[str], dict[int, list[str]], dict[tuple[int, str], list[str]]]:
    with gzip.open(lex_path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    terms_set: set[str] = set()
    for e in obj.get("entries", []):
        for t in [e.get("canonical_term", ""), e.get("display_term", ""), *(e.get("aliases") or [])]:
            tc = canon(str(t))
            if len(tc) >= 2 and all(ch in c2i for ch in tc):
                terms_set.add(tc)
    by_len: dict[int, list[str]] = defaultdict(list)
    by_len_char: dict[tuple[int, str], list[str]] = defaultdict(list)
    for t in sorted(terms_set):
        L = len(t)
        by_len[L].append(t)
        # Index by first and last char for fast edit-distance-1 candidate lookup
        by_len_char[(L, t[0])].append(t)
        by_len_char[(L, t[-1])].append(t)
    return terms_set, by_len, by_len_char


def fast_ed1_candidates(query: str, terms_set: set[str], by_len_char: dict[tuple[int, str], list[str]], max_cands: int = 12) -> list[str]:
    if not query or query in terms_set or len(query) < 3:
        return []
    L = len(query)
    pool: set[str] = set()
    for cand_len in (L - 1, L, L + 1):
        if cand_len < 3:
            continue
        pool.update(by_len_char.get((cand_len, query[0]), ()))
        pool.update(by_len_char.get((cand_len, query[-1]), ()))
    out = [t for t in pool if _levenshtein(query, t, max_dist=1) == 1]
    out.sort(key=lambda t: (abs(len(t) - L), t))
    return out[:max_cands]


def precompute_lexicon_ctc_deltas(
    logps_f16: list[np.ndarray],
    preds: list[str],
    c2i: dict[str, int],
    terms_set: set[str],
    by_len_char: dict[tuple[int, str], list[str]],
) -> list[tuple[str, float] | None]:
    """For each crop not already in lexicon, find best ed=1 lexicon term by exact CTC forward log-prob."""
    t0 = time.perf_counter()
    best_per_crop: list[tuple[str, float] | None] = []
    rescored_crops = 0
    for lp_f16, pred in zip(logps_f16, preds):
        if len(pred) < 3 or pred in terms_set or is_price_or_num(pred) or any(ch not in c2i for ch in pred):
            best_per_crop.append(None)
            continue
        cands = fast_ed1_candidates(pred, terms_set, by_len_char)
        if not cands:
            best_per_crop.append(None)
            continue
        rescored_crops += 1
        lp = lp_f16.astype(np.float64)
        base_lp = ctc_forward_logprob(lp, [c2i[c] for c in pred], blank_id=0)
        best_term, best_delta = "", -1e9
        for cand in cands:
            cand_lp = ctc_forward_logprob(lp, [c2i[c] for c in cand], blank_id=0)
            delta = cand_lp - base_lp
            if delta > best_delta:
                best_delta = delta
                best_term = cand
        best_per_crop.append((best_term, float(best_delta)) if best_term else None)
    print(f"[LEX-CTC] Rescored {rescored_crops}/{len(preds)} crops in {time.perf_counter() - t0:.1f}s", flush=True)
    return best_per_crop


def eval_lexicon_policy(
    preds: list[str],
    items: list[dict[str, Any]],
    best_cands: list[tuple[str, float] | None],
    min_delta: float,
    min_len: int,
) -> dict[str, Any]:
    ed_sum, ref_chars, exact, count = 0, 0, 0, len(items)
    changed, improved, degraded = 0, 0, 0
    for pred, it, cand in zip(preds, items, best_cands):
        final = pred
        if cand is not None and len(pred) >= min_len and cand[1] >= min_delta:
            final = cand[0]
            changed += 1
        gt = it["gt"]
        ed_old = edit_distance(pred, gt)
        ed_new = edit_distance(final, gt)
        if ed_new < ed_old:
            improved += 1
        elif ed_new > ed_old:
            degraded += 1
        ed_sum += ed_new
        ref_chars += len(gt)
        exact += int(final == gt)
    return {
        "cer_pct": round(100.0 * ed_sum / max(1, ref_chars), 3),
        "exact_pct": round(100.0 * exact / max(1, count), 3),
        "changed": changed,
        "improved": improved,
        "degraded": degraded,
        "min_delta": round(float(min_delta), 3),
        "min_len": int(min_len),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    model, c2i, i2c = load_model(V19_CKPT, vchars, device)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)
    terms_set, _, by_len_char = build_lexicon_index(LEXICON_V6, c2i)
    print(f"[INIT] L4_v19 ({len(vchars)} chars) + CharLM v5 + Lexicon v6 ({len(terms_set)} terms) on {device}", flush=True)

    val_items = load_b8_items(B8_VAL)
    test_b8_items = load_b8_items(B8_TEST)
    test_v3_items = load_clean_v3_items()
    print(f"[DATA] VAL(b8)={len(val_items)} | TEST(b8)={len(test_b8_items)} | TEST(clean_v3)={len(test_v3_items)}", flush=True)

    val_logps = cache_canonical_logps(model, c2i, val_items, device)
    test_b8_logps = cache_canonical_logps(model, c2i, test_b8_items, device)
    test_v3_logps = cache_canonical_logps(model, c2i, test_v3_items, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage A: GP-BO on VAL for CharLM v5 + Adaptive Beam
    bo_result = gp_bo_optimize_decoder(val_logps, val_items, i2c, lm, n_init=12, n_iter=28)
    best_cfg = DecodeConfig(**bo_result["winner"]["config"])
    greedy_cfg = DecodeConfig(mode="greedy")
    baseline_cfg = DecodeConfig(
        mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True,
        routing="r1_short_greedy", short_greedy_max_chars=2, adaptive_confidence=True,
    )

    # Stage B: Optimize Lexicon v6 CTC-Rescored threshold on VAL
    _, val_best_preds = evaluate_decode_config(val_logps, val_items, i2c, lm, best_cfg)
    val_lex_cands = precompute_lexicon_ctc_deltas(val_logps, val_best_preds, c2i, terms_set, by_len_char)
    lex_grid = []
    for min_len in (3, 4, 5):
        for min_delta in np.linspace(-2.5, 2.0, 19):
            lex_grid.append(eval_lexicon_policy(val_best_preds, val_items, val_lex_cands, float(min_delta), min_len))
    best_lex = min(lex_grid, key=lambda r: (r["cer_pct"], r["degraded"]))
    print(f"[LEX-OPT VAL] Best: {best_lex}", flush=True)

    # Stage C: Unbiased held-out TEST evaluation
    test_report: dict[str, Any] = {}
    for split_name, lps, items in [
        ("batch8_eval_test_masked", test_b8_logps, test_b8_items),
        ("clean_heldout_v3", test_v3_logps, test_v3_items),
    ]:
        m_greedy, _ = evaluate_decode_config(lps, items, i2c, lm, greedy_cfg)
        m_base, _ = evaluate_decode_config(lps, items, i2c, lm, baseline_cfg)
        m_bo, preds_bo = evaluate_decode_config(lps, items, i2c, lm, best_cfg)
        cands_bo = precompute_lexicon_ctc_deltas(lps, preds_bo, c2i, terms_set, by_len_char)
        m_lex = eval_lexicon_policy(preds_bo, items, cands_bo, best_lex["min_delta"], best_lex["min_len"])
        test_report[split_name] = {
            "greedy": m_greedy,
            "baseline_adaptive_charlm_v5": m_base,
            "gp_bo_best_charlm_v5": m_bo,
            "gp_bo_plus_lexicon_v6": m_lex,
        }
        print(
            f"\n=== HELD-OUT TEST: {split_name} ({len(items)} crops) ===\n"
            f"  Greedy:       CER={m_greedy['overall']['cer_pct']:.3f}% Ex={m_greedy['overall']['exact_pct']:.2f}% "
            f"(Prt={m_greedy['printed']['cer_pct']:.3f}% HW={m_greedy['handwritten']['cer_pct']:.3f}% PriceEx={m_greedy['price_num']['exact_pct']:.2f}%)\n"
            f"  Baseline v5:  CER={m_base['overall']['cer_pct']:.3f}% Ex={m_base['overall']['exact_pct']:.2f}% "
            f"(Prt={m_base['printed']['cer_pct']:.3f}% HW={m_base['handwritten']['cer_pct']:.3f}% PriceEx={m_base['price_num']['exact_pct']:.2f}%) [{m_base['ms_per_crop']:.2f}ms]\n"
            f"  GP-BO Best:   CER={m_bo['overall']['cer_pct']:.3f}% Ex={m_bo['overall']['exact_pct']:.2f}% "
            f"(Prt={m_bo['printed']['cer_pct']:.3f}% HW={m_bo['handwritten']['cer_pct']:.3f}% PriceEx={m_bo['price_num']['exact_pct']:.2f}%) [{m_bo['ms_per_crop']:.2f}ms]\n"
            f"  + Lexicon v6: CER={m_lex['cer_pct']:.3f}% Ex={m_lex['exact_pct']:.2f}% "
            f"(changed={m_lex['changed']} improved={m_lex['improved']} degraded={m_lex['degraded']})",
            flush=True,
        )

    final = {
        "model": str(V19_CKPT.relative_to(ROOT)),
        "charlm": str(CHARLM_V5.relative_to(ROOT)),
        "lexicon": str(LEXICON_V6.relative_to(ROOT)),
        "val_optimization": bo_result,
        "lexicon_val_best": best_lex,
        "heldout_test": test_report,
    }
    out_json = OUT_DIR / "gp_bo_decoder_report.json"
    out_json.write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved report -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
