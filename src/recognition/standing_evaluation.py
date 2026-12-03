"""Standing held-out recognition cohorts and their canonical greedy evaluation."""
import json
from pathlib import Path

from collections import defaultdict
from PIL import Image
from .eval_bn_swap_diagnostic import _load_cohorts as load_cohorts
from .eval_magazine_experiment import _predict_fp32_canonical_greedy, _canon, _score_rows

REPO = Path(__file__).resolve().parents[2]
NORM_KW = dict(input_norm_mode="per_crop_std", input_norm_std_floor=0.05, input_norm_valid_only=True)

def evaluate(model, i2c, device, standing: dict) -> dict:
    out = {}
    # 1. HFR
    hfr_rows = standing["heldout_font_resize"]
    hfr_pairs = []
    hfr_strata = defaultdict(list)
    len1_widths = []
    for r in hfr_rows:
        with Image.open(r["img_path"]) as im:
            rgb = im.convert("RGB")
            if len(r["gt"]) == 1:
                len1_widths.append(rgb.width)
            ori = int(r.get("ori", 0))
            if bool(r.get("rotate_vert_ccw", False)) and ori == 1 and rgb.height > rgb.width:
                rgb = rgb.transpose(Image.Transpose.ROTATE_90)
            pr = _predict_fp32_canonical_greedy(
                model, i2c, rgb, device, orientation=ori, already_h64_strip=bool(r.get("already_h64", False)), **NORM_KW
            )
        gt = _canon(r["gt"])
        hfr_pairs.append((pr, gt))
        if len(gt) == 1:
            hfr_strata["len_1"].append((pr, gt))
            hfr_strata["short_1_2"].append((pr, gt))
        elif len(gt) == 2:
            hfr_strata["len_2"].append((pr, gt))
            hfr_strata["short_1_2"].append((pr, gt))
        elif len(gt) <= 7:
            hfr_strata["medium_3_7"].append((pr, gt))
        else:
            hfr_strata["long_8plus"].append((pr, gt))
        v = r.get("meta", {}).get("view")
        if v:
            hfr_strata[f"view_{v}"].append((pr, gt))
    out["hfr"] = {"overall": _score_rows(hfr_pairs), **{k: _score_rows(v) for k, v in hfr_strata.items()}}
    if len1_widths:
        out["hfr_len1_width_le64_pct"] = round(100.0 * sum(w <= 64 for w in len1_widths) / len(len1_widths), 1)

    # 2. GenAI 101-130
    g_rows = standing["genai_101_130"]
    g_pairs = []
    g_strata = defaultdict(list)
    for r in g_rows:
        with Image.open(r["img_path"]) as im:
            rgb = im.convert("RGB")
            ori = int(r.get("ori", 0))
            if bool(r.get("rotate_vert_ccw", False)) and ori == 1 and rgb.height > rgb.width:
                rgb = rgb.transpose(Image.Transpose.ROTATE_90)
            pr = _predict_fp32_canonical_greedy(
                model, i2c, rgb, device, orientation=ori, already_h64_strip=bool(r.get("already_h64", False)), **NORM_KW
            )
        gt = _canon(r["gt"])
        g_pairs.append((pr, gt))
        g_strata["vert" if ori == 1 else "horiz"].append((pr, gt))
        exp = r.get("meta", {}).get("exposure")
        if exp:
            g_strata[f"exp_{exp}"].append((pr, gt))
    out["genai_101_130"] = {"overall": _score_rows(g_pairs), **{k: _score_rows(v) for k, v in g_strata.items()}}

    # 3. Blk25 & BdrBlk200
    blk_rows = standing["verified_blanks"]
    fp = 0
    for r in blk_rows:
        with Image.open(r["img_path"]) as im:
            pr = _predict_fp32_canonical_greedy(
                model, i2c, im.convert("RGB"), device, orientation=0, already_h64_strip=bool(r.get("already_h64", False)), **NORM_KW
            )
        if pr != "":
            fp += 1
    out["blk25"] = {"n": len(blk_rows), "fp": fp, "fpr_pct": round(100.0 * fp / max(1, len(blk_rows)), 2)}

    bdr_m = REPO / "outputs/recognition/training_runs/l2_mix25_25_45_5_lr1e4_5e4_20261126/manifests/rendered_border_ink_blanks_2048.jsonl"
    rows = [json.loads(l) for l in bdr_m.read_text(encoding="utf-8").splitlines() if l.strip()][:200]
    fp2 = 0
    base = REPO / "outputs/recognition/training_runs/l2_mix25_25_45_5_lr1e4_5e4_20261126/images"
    for r in rows:
        with Image.open(base / r["image_rel"]) as im:
            pr = _predict_fp32_canonical_greedy(
                model, i2c, im.convert("RGB"), device, orientation=int(r.get("orientation_flag", 0)), already_h64_strip=True, **NORM_KW
            )
        if pr != "":
            fp2 += 1
    out["bdr_blk200"] = {"n": len(rows), "fp": fp2, "fpr_pct": round(100.0 * fp2 / max(1, len(rows)), 2)}
    return out
