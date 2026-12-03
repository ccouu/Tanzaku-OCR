"""Shared model loading, menu decoding and evaluation metrics."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import torch
from .menu_inference import menu_log_probs
from .char_lm_beam import DecodeConfig, decode_with_config
from .checkpointing import resolve_checkpoint_state
from .data import edit_distance as _levenshtein
from .label_normalization import normalize_digits, normalize_parentheses
from .model import ARCH_SPECS, MenuRecognizer


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB = ROOT / "checkpoints/l2_v14/vocab.json"
from src.recognition.recognition_assets import CHARLM_V3 as DEFAULT_CHAR_LM_V3
PRICE_ALLOWED = set("0123456789円¥,.-〜~()税込税抜%g個本/: ")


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
        probabilities = menu_log_probs(model, entries, c2i, device)
        pg, pl = [""] * len(entries), [""] * len(entries)
        for idx in range(len(entries)):
            lp = probabilities[idx]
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


