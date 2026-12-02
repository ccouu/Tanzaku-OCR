"""Build CharLM v3 (2,326-char vocab) from existing Lexicon + HotPepper + ALL TRAIN-only
VLM-extracted culinary terms (Batch 6 + Phase 1/2/Batch 5, zero VAL/TEST leakage) and
benchmark CharLM v3 (R1 & R2) vs CharLM v2 (R1 & R2) vs Greedy on promoted L2_v14 (ep02 EMA)
across all 13,414 strictly held-out real menu crops.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.recognition.experiments.l2_v13_oov76_a4b2_20261130.eval_l2_v13 import (
    BATCH6_MANIFESTS,
    LABELS_2259,
    LABELS_BATCH6,
    LEDGER_P,
    PRIOR_MANIFESTS,
    load_arm_with_vocab,
    preload,
)
from outputs.recognition.experiments.l2_v14_r35_321_4ep_20261130.eval_l2_v14_charlm import (
    score_group,
    stitch_window_logps,
)
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import (
    DecodeConfig,
    ImmutableCharNGramLM,
    _extract_terms,
    clean_hotpepper_title,
    decode_with_config,
)
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import window_ranges
from src.stage4.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std

CKPT_V14 = ROOT / "checkpoints/l2_v14/epoch_02.pt"
VOCAB_V14 = ROOT / "checkpoints/l2_v14/vocab.json"
LEX_PATH = ROOT / "data/processed/lexicon/menu_lexicon_16112026.json"
HP_JSONL = ROOT / "data/raw/hotpepper_menus/hotpepper_menus.jsonl"
HP_1010 = ROOT / "data/processed/lexicon_cleaned_argon/hotpepper_1010_cleaned.json"
B6_TERMS = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/term_candidates.jsonl"
P12B5_TERMS = ROOT / "data/processed/recognition/p1_p2_b5_train_term_candidates_20261201.jsonl"
CHAR_LM_V2_PATH = ROOT / "outputs/recognition/validation/char_lm_followup_20261119/candidates/char_lm_4g_hp1010_v2.json.gz"
CHAR_LM_V3_PATH = ROOT / "outputs/recognition/experiments/l2_v14_r35_321_4ep_20261130/char_lm_4g_v3_2326.json.gz"
OUT_REPORT = ROOT / "outputs/recognition/experiments/l2_v14_r35_321_4ep_20261130/evaluation/report_l2_v14_charlm_v3_vs_v2.json"


def build_charlm_v3(char_to_id: dict[str, int]) -> tuple[ImmutableCharNGramLM, dict[str, Any]]:
    lex = json.loads(LEX_PATH.read_text(encoding="utf-8"))
    weighted: list[tuple[str, int]] = (
        [(t, 10) for t in _extract_terms(lex.get("terms_521", []))]
        + [(t, 5) for t in _extract_terms(lex.get("approved_terms", []))]
        + [(t, 3) for t in _extract_terms(lex.get("context_phrases", []))]
        + [(t, 1) for t in _extract_terms(lex.get("db_terms", []))]
    )
    n_lex = len(weighted)

    n_hp = 0
    if HP_JSONL.is_file():
        seen: set[tuple[str, str]] = set()
        for line in HP_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ct = clean_hotpepper_title(r["title"], r["tab"])
            if ct and (r["restaurant_id"], ct) not in seen:
                seen.add((r["restaurant_id"], ct))
                weighted.append((ct, 2))
                n_hp += 1
    if HP_1010.is_file():
        hp10 = json.loads(HP_1010.read_text(encoding="utf-8"))
        for t in hp10.get("kept_unique", []):
            if isinstance(t, str) and t.strip():
                weighted.append((t.strip(), 2))
                n_hp += 1

    # Add ALL TRAIN-only VLM-extracted culinary terms & components (Batch 6 + Phase 1/2/Batch 5)
    vlm_term_counts: Counter[str] = Counter()
    vlm_comp_counts: Counter[str] = Counter()
    for tp in (B6_TERMS, P12B5_TERMS):
        if not tp.is_file():
            continue
        for line in tp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            for t in row.get("terms") or []:
                if not isinstance(t, dict):
                    continue
                txt = str(t.get("text") or "").strip().replace("（", "(").replace("）", ")")
                if txt:
                    vlm_term_counts[txt] += 1
                for c in t.get("components") or []:
                    cs = str(c).strip().replace("（", "(").replace("）", ")")
                    if len(cs) >= 2:
                        vlm_comp_counts[cs] += 1

    for t, cnt in vlm_term_counts.items():
        # Cap per-term frequency weight to avoid over-weighting repeated boilerplate
        weighted.append((t, min(12, 3 + cnt)))
    for c, cnt in vlm_comp_counts.items():
        weighted.append((c, min(6, 1 + cnt)))

    prov = {
        "builder": "build_and_eval_charlm_v3.py",
        "vocab_size": len(char_to_id),
        "lexicon_entries": n_lex,
        "hotpepper_entries": n_hp,
        "vlm_train_unique_terms": len(vlm_term_counts),
        "vlm_train_unique_components": len(vlm_comp_counts),
        "split_isolation": "TRAIN_ONLY_VLM_TERMS_ZERO_VAL_TEST",
    }
    lm = ImmutableCharNGramLM.from_weighted_strings(
        weighted,
        char_to_id,
        digit_neutral=True,
        reverse=False,
        provenance=prov,
    )
    CHAR_LM_V3_PATH.parent.mkdir(parents=True, exist_ok=True)
    lm.save_gz(CHAR_LM_V3_PATH)
    return lm, prov


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, c2i, i2c = load_arm_with_vocab(CKPT_V14, "ema", VOCAB_V14, device)

    lm_v3, prov = build_charlm_v3(c2i)
    lm_v2 = ImmutableCharNGramLM.load_gz(CHAR_LM_V2_PATH)
    print(f"[BUILD] Saved CharLM v3 -> {CHAR_LM_V3_PATH} | uni={len(lm_v3.uni)} (vs v2 uni={len(lm_v2.uni)}) | {prov}", flush=True)

    new_chars_set = set(json.loads(LEDGER_P.read_text(encoding="utf-8"))["added_chars"])
    label_by_pid: dict[str, dict[str, Any]] = {}
    for lp in (LABELS_2259, LABELS_BATCH6):
        for rec in json.loads(lp.read_text(encoding="utf-8")).get("labels", {}).values():
            label_by_pid[rec["page_id"]] = rec

    prior_loaded = preload(PRIOR_MANIFESTS, label_by_pid)
    b6_loaded = preload(BATCH6_MANIFESTS, label_by_pid)
    all_loaded = prior_loaded + b6_loaded

    cfg_r1 = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r1_short_greedy", short_greedy_max_chars=2)
    cfg_r2 = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r2_short_and_numeric_guard", short_greedy_max_chars=2)

    modes = ("greedy", "v2_r1", "v2_r2", "v3_r1", "v3_r2")
    all_preds: dict[str, dict[str, list[str]]] = {m: {} for m in modes}

    from collections import defaultdict
    for sname, entries in all_loaded:
        ts = time.perf_counter()
        by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
        item_ranges: list[list[tuple[int, int]]] = []
        for idx, e in enumerate(entries):
            rgb, ori, w = e["rgb"], e["ori"], e["rgb"].width
            ranges = window_ranges(w, max_width=512, overlap=100) if w > 512 else [(0, w)]
            item_ranges.append(ranges)
            for win_i, (left, right) in enumerate(ranges):
                crop = rgb if (left == 0 and right == w and w <= 512) else rgb.crop((left, 0, right, 64))
                vw = max(1, min(right - left, 512))
                bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
                t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
                vt = max(1, (vw + 3) // 4)
                by_bucket[bucket].append((idx, win_i, t_in[0], ori, vt))

        item_logps: list[list[torch.Tensor | None]] = [[None for _ in r] for r in item_ranges]
        with torch.inference_mode():
            for bucket, group in by_bucket.items():
                for s in range(0, len(group), 64):
                    chunk = group[s : s + 64]
                    xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                    oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                    vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                    logits = model(xs, oris, vts).detach().cpu().float()
                    folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
                    for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                        item_logps[orig_idx][win_i] = F.log_softmax(folded[:vt, b_i, :], dim=-1)

        for m in modes:
            all_preds[m][sname] = [""] * len(entries)
        for idx in range(len(entries)):
            lp = stitch_window_logps([x for x in item_logps[idx] if x is not None], item_ranges[idx])
            d_v2_1 = decode_with_config(lp, i2c, cfg_r1, lm=lm_v2)
            d_v2_2 = decode_with_config(lp, i2c, cfg_r2, lm=lm_v2)
            d_v3_1 = decode_with_config(lp, i2c, cfg_r1, lm=lm_v3)
            d_v3_2 = decode_with_config(lp, i2c, cfg_r2, lm=lm_v3)
            all_preds["greedy"][sname][idx] = normalize_digits(normalize_parentheses(d_v2_1["greedy"])).strip()
            all_preds["v2_r1"][sname][idx] = normalize_digits(normalize_parentheses(d_v2_1["text"])).strip()
            all_preds["v2_r2"][sname][idx] = normalize_digits(normalize_parentheses(d_v2_2["text"])).strip()
            all_preds["v3_r1"][sname][idx] = normalize_digits(normalize_parentheses(d_v3_1["text"])).strip()
            all_preds["v3_r2"][sname][idx] = normalize_digits(normalize_parentheses(d_v3_2["text"])).strip()
        print(f"  Decoded {sname} ({len(entries)} crops) in {time.perf_counter() - ts:.1f}s", flush=True)

    report: dict[str, Any] = {
        "checkpoint": str(CKPT_V14),
        "char_lm_v3_path": str(CHAR_LM_V3_PATH),
        "char_lm_v3_unigrams": len(lm_v3.uni),
        "char_lm_v2_unigrams": len(lm_v2.uni),
        "provenance": prov,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "modes": {},
    }
    for m in modes:
        report["modes"][m] = {
            "prior_9832": score_group(prior_loaded, all_preds[m], new_chars_set),
            "batch6_3582": score_group(b6_loaded, all_preds[m], new_chars_set),
            "combined_13414": score_group(all_loaded, all_preds[m], new_chars_set),
        }
        c13 = report["modes"][m]["combined_13414"]
        b6 = report["modes"][m]["batch6_3582"]
        print(
            f"[SUMMARY] {m:8s}: all13k={c13['overall']} | R5_std={c13['rating_x_hw'].get('rating_5__standard')} | "
            f"B6_all={b6['overall']} | B6_R5std={b6['rating_x_hw'].get('rating_5__standard')} | "
            f"HW={c13['by_hw'].get('heavily_handwritten')}",
            flush=True,
        )

    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
