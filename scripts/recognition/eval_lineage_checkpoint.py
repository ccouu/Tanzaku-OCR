"""Parameterized overlap512 evaluator for any MenuRecognizer architecture/lineage checkpoint.

Evaluates ONLY our own MenuRecognizer on:
  - Standing cohorts: HFR (overall, len1, len2), GenAI 101-130, Blank25, BorderBlank200
  - Combined 13,414 held-out real menu crops (Greedy + CharLM v3 R1, <=512 / >512 separated,
    Standard vs Heavily Handwritten, Rating 1-5 x HW, and per-crop OOV76 held-out recall & CER)
  - Optional 147-BN buffer bit-identity verification against a reference checkpoint
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
    preload,
    standing_mod,
)
from outputs.recognition.experiments.l2_v14_r35_321_4ep_20261130.eval_l2_v14_charlm import (
    score_group,
    stitch_window_logps,
)
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.checkpointing import resolve_checkpoint_state, sha256_file
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import window_ranges
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.stage4.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std

DEFAULT_VOCAB = ROOT / "checkpoints/l2_v14/vocab.json"
DEFAULT_CHAR_LM_V3 = ROOT / "outputs/recognition/experiments/l2_v14_r35_321_4ep_20261130/char_lm_4g_v3_2326.json.gz"
PRICE_ALLOWED = set("0123456789円¥,.-〜~()税込税抜%g個本/: ")


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def score_digits(all_loaded, preds_by_split: dict[str, list[str]]) -> dict[str, Any]:
    pure_crops, pure_ed, pure_len, pure_ex = 0, 0, 0, 0
    any_crops, any_dig_ed, any_dig_len, any_dig_ex, any_full_ed, any_full_len = 0, 0, 0, 0, 0, 0
    for sname, entries in all_loaded:
        preds = preds_by_split[sname]
        for e, pr in zip(entries, preds):
            tr = e["text"]
            tr_dig = "".join(c for c in tr if "0" <= c <= "9")
            if not tr_dig:
                continue
            pr_dig = "".join(c for c in pr if "0" <= c <= "9")
            any_crops += 1
            any_dig_ed += _levenshtein(tr_dig, pr_dig)
            any_dig_len += len(tr_dig)
            if tr_dig == pr_dig:
                any_dig_ex += 1
            any_full_ed += _levenshtein(tr, pr)
            any_full_len += len(tr)
            if all(c in PRICE_ALLOWED for c in tr):
                pure_crops += 1
                pure_ed += _levenshtein(tr, pr)
                pure_len += len(tr)
                if tr == pr:
                    pure_ex += 1
    return {
        "pure_digit_price": {
            "crops": pure_crops,
            "cer_pct": round(100.0 * pure_ed / max(1, pure_len), 2),
            "exact_pct": round(100.0 * pure_ex / max(1, pure_crops), 2),
        },
        "any_digit_crops": {
            "crops": any_crops,
            "digit_only_cer_pct": round(100.0 * any_dig_ed / max(1, any_dig_len), 2),
            "digit_exact_pct": round(100.0 * any_dig_ex / max(1, any_crops), 2),
            "full_line_cer_pct": round(100.0 * any_full_ed / max(1, any_full_len), 2),
        },
    }


def load_arm_arch(ckpt_path: Path, arm_key: str, vocab_path: Path, arch_name: str, device: torch.device):
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    chars = list(vocab["characters"])
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}
    spec = {"temporal": True, **ARCH_SPECS[arch_name]}
    model = MenuRecognizer(
        classes=len(chars) + 1,
        pretrained=False,
        orientation=True,
        temporal_norm="batch",
        use_bilstm=True,
        **spec,
    ).to(device)
    resolved = resolve_checkpoint_state(ckpt_path, arm_key=arm_key)
    state = resolved[0] if isinstance(resolved, tuple) else resolved
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, c2i, i2c


def decode_arm(model, all_loaded, c2i, i2c, lm_v3, device, new_chars_set: set[str]):
    cfg_r1 = DecodeConfig(
        mode="beam4g_dn",
        alpha_lm=0.30,
        beam_width=5,
        topk_t=6,
        digit_neutral=True,
        routing="r1_short_greedy",
        short_greedy_max_chars=2,
    )
    preds_g: dict[str, list[str]] = {}
    preds_lm: dict[str, list[str]] = {}
    oov_details: list[dict[str, Any]] = []

    for sname, entries in all_loaded:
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

        pg, pl = [""] * len(entries), [""] * len(entries)
        for idx in range(len(entries)):
            lp = stitch_window_logps([x for x in item_logps[idx] if x is not None], item_ranges[idx])
            d = decode_with_config(lp, i2c, cfg_r1, lm=lm_v3)
            pg[idx] = normalize_digits(normalize_parentheses(d["greedy"])).strip()
            pl[idx] = normalize_digits(normalize_parentheses(d["text"])).strip()
            tr = entries[idx]["text"]
            new_chs = [c for c in tr if c in new_chars_set]
            if new_chs:
                oov_details.append({
                    "split": sname,
                    "new_chars": new_chs,
                    "truth": tr,
                    "greedy": pg[idx],
                    "charlm_v3": pl[idx],
                    "hit_greedy": all(c in pg[idx] for c in new_chs),
                    "hit_charlm_v3": all(c in pl[idx] for c in new_chs),
                })
        preds_g[sname] = pg
        preds_lm[sname] = pl

    return preds_g, preds_lm, oov_details


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", required=True, choices=sorted(ARCH_SPECS.keys()))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--char-lm", default=str(DEFAULT_CHAR_LM_V3))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=["ema", "raw"])
    ap.add_argument("--bn-ref-ckpt", default=None)
    ap.add_argument("--bn-ref-arm", default="ema")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt_p = Path(args.ckpt).resolve()
    vocab_p = Path(args.vocab).resolve()
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.arch}__{ckpt_p.stem}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_chars_set = set(json.loads(LEDGER_P.read_text(encoding="utf-8"))["added_chars"])
    lm_v3 = ImmutableCharNGramLM.load_gz(Path(args.char_lm))

    label_by_pid: dict[str, dict[str, Any]] = {}
    for lp in (LABELS_2259, LABELS_BATCH6):
        for rec in json.loads(lp.read_text(encoding="utf-8")).get("labels", {}).values():
            label_by_pid[rec["page_id"]] = rec

    all_loaded = preload(PRIOR_MANIFESTS, label_by_pid) + preload(BATCH6_MANIFESTS, label_by_pid)
    standing = standing_mod._load_standing_cohorts()
    print(f"[EVAL {tag}] Preloaded {sum(len(e) for _, e in all_loaded)} held-out crops in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.bn_ref_ckpt:
        m_ref, _, _ = load_arm_arch(Path(args.bn_ref_ckpt), args.bn_ref_arm, vocab_p, args.arch, device)
        bn_ref = snapshot_bn_buffers(m_ref)
        del m_ref
    else:
        bn_ref = None

    report: dict[str, Any] = {
        "tag": tag,
        "arch": args.arch,
        "arch_spec": ARCH_SPECS[args.arch],
        "checkpoint": str(ckpt_p),
        "checkpoint_sha256": sha256_file(ckpt_p),
        "vocab": str(vocab_p),
        "arms": {},
    }

    for arm in args.arms:
        model, c2i, i2c = load_arm_arch(ckpt_p, arm, vocab_p, args.arch, device)
        if bn_ref is not None and arm == "ema":
            bn_match = verify_bn_buffers_identical(model, bn_ref)
            report["bn_147_identical_to_ref"] = bn_match
            print(f"[CHECK] 147 BN buffers identical to ref: {bn_match}/147", flush=True)

        st = standing_mod._eval_standing(model, i2c, device, standing)
        pg, pl, oov_det = decode_arm(model, all_loaded, c2i, i2c, lm_v3, device, new_chars_set)
        g_comb = score_group(all_loaded, pg, new_chars_set)
        lm_comb = score_group(all_loaded, pl, new_chars_set)
        g_dig = score_digits(all_loaded, pg)
        lm_dig = score_digits(all_loaded, pl)
        arm_key = f"{tag}_{arm}"
        report["arms"][arm_key] = {
            "standing": {
                "hfr_cer_pct": round(st["hfr"]["overall"]["cer_pct"], 3),
                "hfr_exact_pct": round(st["hfr"]["overall"]["exact_pct"], 2),
                "hfr_len1_cer": round(st["hfr"]["len_1"]["cer_pct"], 2),
                "hfr_len2_cer": round(st["hfr"]["len_2"]["cer_pct"], 2),
                "genai_cer_pct": round(st["genai_101_130"]["overall"]["cer_pct"], 3),
                "genai_exact_pct": round(st["genai_101_130"]["overall"]["exact_pct"], 2),
                "blk25_fpr_pct": round(st["blk25"]["fpr_pct"], 1),
                "bdr_blk200_fpr_pct": round(st["bdr_blk200"]["fpr_pct"], 1),
            },
            "greedy_combined_13414": g_comb,
            "charlm_v3_combined_13414": lm_comb,
            "digits_greedy": g_dig,
            "digits_charlm_v3": lm_dig,
            "oov76_hits_greedy": sum(1 for x in oov_det if x["hit_greedy"]),
            "oov76_hits_charlm_v3": sum(1 for x in oov_det if x["hit_charlm_v3"]),
            "oov76_total": len(oov_det),
            "oov76_details": oov_det,
        }
        print(
            f"[{arm_key}] HFR={st['hfr']['overall']['cer_pct']:.3f}% (l1={st['hfr']['len_1']['cer_pct']:.2f}%) | "
            f"GenAI={st['genai_101_130']['overall']['cer_pct']:.3f}% ({st['genai_101_130']['overall']['exact_pct']:.2f}%ex) | "
            f"Blk25={st['blk25']['fpr_pct']:.1f}% Bdr={st['bdr_blk200']['fpr_pct']:.1f}% | "
            f"Comb13414 Greedy={g_comb['overall']['cer_pct']:.2f}% (<=512 {g_comb['by_width']['le_512']['cer_pct']:.2f}%, >512 {g_comb['by_width']['gt_512']['cer_pct']:.2f}%) | "
            f"CharLMv3={lm_comb['overall']['cer_pct']:.2f}% (R5Std={lm_comb['rating_x_hw']['rating_5__standard']['cer_pct']:.2f}%) | "
            f"Digits(G): pure={g_dig['pure_digit_price']['cer_pct']:.2f}%({g_dig['pure_digit_price']['exact_pct']:.1f}%ex), digCER={g_dig['any_digit_crops']['digit_only_cer_pct']:.2f}%({g_dig['any_digit_crops']['digit_exact_pct']:.1f}%ex) | "
            f"OOV76={report['arms'][arm_key]['oov76_hits_greedy']}/{len(oov_det)}G ({g_comb['oov76_heldout']['cer_pct']:.2f}%), "
            f"{report['arms'][arm_key]['oov76_hits_charlm_v3']}/{len(oov_det)}LM ({lm_comb['oov76_heldout']['cer_pct']:.2f}%)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_p} ({report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
