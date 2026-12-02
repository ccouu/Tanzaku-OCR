"""Evaluate recognition checkpoints on Clean Held-Out Benchmark v2 (13,269 crops, overlap512 + CharLM v3 + Digits)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.recognition.experiments.l2_v13_oov76_a4b2_20261130.eval_l2_v13 import LEDGER_P
from outputs.recognition.experiments.l2_v14_r35_321_4ep_20261130.eval_l2_v14_charlm import score_group
from scripts.recognition.eval_lineage_checkpoint import (
    DEFAULT_CHAR_LM_V3,
    DEFAULT_VOCAB,
    decode_arm,
    load_arm_arch,
    score_digits,
)
from src.recognition.char_lm_beam import ImmutableCharNGramLM
from src.recognition.checkpointing import sha256_file
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.model import ARCH_SPECS

CLEAN_V2_MANIFEST = ROOT / "data/processed/recognition/clean_heldout_v2_20261201/clean_heldout_v2.jsonl"
OUT_REPORT = ROOT / "data/processed/recognition/clean_heldout_v2_20261201/eval_clean_v2_l4v6_l4v5_l2v14.json"


def load_clean_v2(manifest_p: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with manifest_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            with Image.open(r["image_abs"]) as im:
                rgb = im.convert("RGB")
                if rgb.height != 64:
                    nw = max(8, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                    rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            txt = normalize_digits(normalize_parentheses(str(r["text"]))).strip()
            by_split[r["split"]].append({
                "rgb": rgb,
                "ori": int(r["orientation_flag"]),
                "text": txt,
                "rating": str(r.get("rating") or ""),
                "is_hw": bool(r.get("is_hw", False)),
            })
    return [(k, by_split[k]) for k in sorted(by_split.keys())]


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_chars_set = set(json.loads(LEDGER_P.read_text(encoding="utf-8"))["added_chars"])
    lm_v3 = ImmutableCharNGramLM.load_gz(DEFAULT_CHAR_LM_V3)
    all_loaded = load_clean_v2(CLEAN_V2_MANIFEST)
    total_n = sum(len(v) for _, v in all_loaded)
    print(f"[CLEAN V2] Preloaded {total_n} clean held-out crops in {time.perf_counter()-t0:.1f}s", flush=True)

    models = [
        ("l4_v6_ema", ROOT / "checkpoints/l4_v6/epoch_02.pt", "l4_h4_conformer2", "ema"),
        ("l4_v5_ema", ROOT / "checkpoints/l4_v5/epoch_04.pt", "l4_h4_conformer2", "ema"),
        ("l2_v14_ema", ROOT / "checkpoints/l2_v14/epoch_02.pt", "h4_k41", "ema"),
    ]

    report: dict[str, Any] = {
        "benchmark": str(CLEAN_V2_MANIFEST),
        "total_crops": total_n,
        "models": {},
    }

    for tag, ckpt_p, arch, arm in models:
        m, c2i, i2c = load_arm_arch(ckpt_p, arm, DEFAULT_VOCAB, arch, device)
        pg, pl, oov_det = decode_arm(m, all_loaded, c2i, i2c, lm_v3, device, new_chars_set)
        g_comb = score_group(all_loaded, pg, new_chars_set)
        lm_comb = score_group(all_loaded, pl, new_chars_set)
        g_dig = score_digits(all_loaded, pg)
        lm_dig = score_digits(all_loaded, pl)
        report["models"][tag] = {
            "arch": arch,
            "checkpoint": str(ckpt_p),
            "checkpoint_sha256": sha256_file(ckpt_p),
            "greedy": g_comb,
            "charlm_v3": lm_comb,
            "digits_greedy": g_dig,
            "digits_charlm_v3": lm_dig,
            "oov76_hits_greedy": sum(1 for x in oov_det if x["hit_greedy"]),
            "oov76_hits_charlm_v3": sum(1 for x in oov_det if x["hit_charlm_v3"]),
            "oov76_total": len(oov_det),
        }
        print(
            f"[{tag}] Greedy={g_comb['overall']['cer_pct']:.2f}% ({g_comb['overall']['exact_pct']:.2f}%ex | "
            f"<=512 {g_comb['by_width']['le_512']['cer_pct']:.2f}%, >512 {g_comb['by_width']['gt_512']['cer_pct']:.2f}% | "
            f"R5Std {g_comb['rating_x_hw']['rating_5__standard']['cer_pct']:.2f}% ({g_comb['rating_x_hw']['rating_5__standard']['exact_pct']:.2f}%ex)) | "
            f"CharLMv3={lm_comb['overall']['cer_pct']:.2f}% ({lm_comb['overall']['exact_pct']:.2f}%ex | "
            f"R5Std {lm_comb['rating_x_hw']['rating_5__standard']['cer_pct']:.2f}% ({lm_comb['rating_x_hw']['rating_5__standard']['exact_pct']:.2f}%ex) | "
            f"HW {lm_comb['by_hw']['heavily_handwritten']['cer_pct']:.2f}%) | "
            f"Digits(LM): pure={lm_dig['pure_digit_price']['cer_pct']:.2f}%({lm_dig['pure_digit_price']['exact_pct']:.1f}%ex), "
            f"digCER={lm_dig['any_digit_crops']['digit_only_cer_pct']:.2f}%({lm_dig['any_digit_crops']['digit_exact_pct']:.1f}%ex) | "
            f"OOV76={report['models'][tag]['oov76_hits_greedy']}/{len(oov_det)}G, {report['models'][tag]['oov76_hits_charlm_v3']}/{len(oov_det)}LM",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_REPORT} ({report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
