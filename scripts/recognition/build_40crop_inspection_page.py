"""Build a self-contained 40-crop HTML inspection page on Clean Held-Out Benchmark v2:
  1. 10 random failures on Heavily Handwritten (is_hw=True, charlm_v3 != truth)
  2. 10 random successes on Heavily Handwritten (is_hw=True, charlm_v3 == truth)
  3. 10 random successes on Rank-5 Standard (rating=5, is_hw=False, charlm_v3 == truth)
  4. 10 random failures on Rank-5 Standard (rating=5, is_hw=False, charlm_v3 != truth)
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import html
import io
import json
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_clean_heldout_v2 import CLEAN_V2_MANIFEST, load_clean_v2
from scripts.recognition.eval_lineage_checkpoint import (
    DEFAULT_CHAR_LM_V3,
    DEFAULT_VOCAB,
    _levenshtein,
    load_arm_arch,
)
from outputs.recognition.experiments.l2_v14_r35_321_4ep_20261130.eval_l2_v14_charlm import stitch_window_logps
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import window_ranges
from src.stage4.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std


def img_to_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="l4_h4_conformer2")
    ap.add_argument("--arm", default="ema")
    ap.add_argument("--tag", default="L4_v8")
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--seed", type=int, default=20261261)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, c2i, i2c = load_arm_arch(Path(args.ckpt), args.arm, DEFAULT_VOCAB, args.arch, device)
    lm_v3 = ImmutableCharNGramLM.load_gz(DEFAULT_CHAR_LM_V3)
    cfg_r1 = DecodeConfig(mode="beam4g_dn", alpha_lm=0.30, beam_width=5, topk_t=6, digit_neutral=True, routing="r1_short_greedy", short_greedy_max_chars=2)

    all_loaded = load_clean_v2(CLEAN_V2_MANIFEST)

    # Filter only Heavily Handwritten + Rank-5 Standard crops
    targets: list[tuple[str, dict[str, Any]]] = []
    for sname, entries in all_loaded:
        for e in entries:
            if bool(e["is_hw"]) or (str(e["rating"]) == "5" and not bool(e["is_hw"])):
                targets.append((sname, e))

    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []
    for idx, (_, e) in enumerate(targets):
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

    hw_fail, hw_ok, r5_ok, r5_fail = [], [], [], []
    for idx, (sname, e) in enumerate(targets):
        lp = stitch_window_logps([x for x in item_logps[idx] if x is not None], item_ranges[idx])
        d = decode_with_config(lp, i2c, cfg_r1, lm=lm_v3)
        pg = normalize_digits(normalize_parentheses(d["greedy"])).strip()
        pl = normalize_digits(normalize_parentheses(d["text"])).strip()
        tr = e["text"]
        ed = _levenshtein(tr, pl)
        item = {
            "split": sname,
            "rating": e["rating"],
            "is_hw": bool(e["is_hw"]),
            "ori": "V" if int(e["ori"]) == 1 else "H",
            "width": int(e["rgb"].width),
            "rgb": e["rgb"],
            "truth": tr,
            "greedy": pg,
            "charlm_v3": pl,
            "ed": ed,
            "cer_pct": round(100.0 * ed / max(1, len(tr)), 1),
        }
        if item["is_hw"]:
            (hw_ok if ed == 0 else hw_fail).append(item)
        else:
            (r5_ok if ed == 0 else r5_fail).append(item)

    rng = random.Random(args.seed)
    s_hw_fail = rng.sample(hw_fail, min(10, len(hw_fail)))
    s_hw_ok = rng.sample(hw_ok, min(10, len(hw_ok)))
    s_r5_ok = rng.sample(r5_ok, min(10, len(r5_ok)))
    s_r5_fail = rng.sample(r5_fail, min(10, len(r5_fail)))

    def render_cards(rows: list[dict[str, Any]], is_success: bool) -> str:
        cards = []
        badge_cls = "ok" if is_success else "fail"
        badge_txt = "EXACT MATCH" if is_success else "FAILURE"
        for i, r in enumerate(rows, 1):
            b64_raw = img_to_b64(r["rgb"])
            up_html = ""
            if r["ori"] == "V":
                b64_up = img_to_b64(r["rgb"].transpose(Image.Transpose.ROTATE_270))
                up_html = f'<div class="up-wrap"><div class="img-label">Upright (reading view)</div><img class="crop-up" src="data:image/png;base64,{b64_up}" /></div>'
            cards.append(f"""
            <div class="card">
              <div class="hdr">
                <span class="rank {badge_cls}">#{i}</span>
                <span class="meta">{html.escape(r['split'])} &middot; R{r['rating']} {'HW' if r['is_hw'] else 'Std'} &middot; <b>{r['ori']}</b> &middot; W={r['width']}px &middot; Ed=<b>{r['ed']}</b> ({r['cer_pct']}%)</span>
                <span class="badge {badge_cls}">{badge_txt}</span>
              </div>
              <div class="imgs">
                <div class="raw-wrap">
                  <div class="img-label">Model Input (H=64{', rotated 90° CCW' if r['ori']=='V' else ''})</div>
                  <img class="crop-raw" src="data:image/png;base64,{b64_raw}" />
                </div>
                {up_html}
              </div>
              <table class="txt">
                <tr><td class="k">Ground Truth</td><td class="v truth">{html.escape(r['truth'])}</td></tr>
                <tr><td class="k">{html.escape(args.tag)} CharLM v3</td><td class="v {'truth' if is_success else 'pred'}">{html.escape(r['charlm_v3'])}</td></tr>
                <tr><td class="k">{html.escape(args.tag)} Greedy</td><td class="v pred-g">{html.escape(r['greedy'])}</td></tr>
              </table>
            </div>
            """)
        return "\n".join(cards)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(args.tag)} — 40-Crop Random Inspection (HW &amp; Rank-5 Standard)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; margin-bottom: 20px; font-size: 13px; }}
  .nav {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 24px; }}
  .nav a {{ background: #1e293b; color: #38bdf8; text-decoration: none; padding: 6px 12px; border-radius: 6px; border: 1px solid #334155; font-size: 13px; }}
  .nav a:hover {{ background: #334155; }}
  h2 {{ margin: 32px 0 12px; font-size: 17px; color: #38bdf8; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }}
  .hdr {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }}
  .rank {{ color: #fff; font-weight: 700; padding: 2px 8px; border-radius: 6px; font-size: 13px; }}
  .rank.ok {{ background: #059669; }}
  .rank.fail {{ background: #dc2626; }}
  .meta {{ font-size: 13px; color: #cbd5e1; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
  .badge.ok {{ background: #064e3b; color: #6ee7b7; }}
  .badge.fail {{ background: #7f1d1d; color: #fca5a5; }}
  .imgs {{ display: flex; gap: 20px; align-items: flex-start; flex-wrap: wrap; margin-bottom: 10px; }}
  .img-label {{ font-size: 11px; color: #94a3b8; margin-bottom: 4px; }}
  .crop-raw {{ height: 80px; width: auto; max-width: 100%; border: 1px solid #475569; border-radius: 4px; background: #000; }}
  .crop-up {{ max-height: 240px; width: auto; border: 1px solid #475569; border-radius: 4px; background: #000; }}
  table.txt {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  table.txt td {{ padding: 4px 8px; border-top: 1px solid #334155; vertical-align: top; }}
  table.txt td.k {{ width: 150px; color: #94a3b8; font-weight: 600; font-size: 12px; }}
  .truth {{ color: #86efac; font-weight: 600; }}
  .pred {{ color: #fca5a5; }}
  .pred-g {{ color: #fdba74; }}
</style>
</head>
<body>
  <h1>{html.escape(args.tag)} (Clean Held-Out v2, overlap512 + CharLM v3) — 40-Crop Random Inspection</h1>
  <div class="sub">Checkpoint: <code>{html.escape(args.ckpt)}</code> &middot; Pools: HW Success={len(hw_ok)}, HW Fail={len(hw_fail)} | R5 Std Success={len(r5_ok)}, R5 Std Fail={len(r5_fail)} (seed={args.seed})</div>
  <div class="nav">
    <a href="#hw-fail">1. HW Failures (10)</a>
    <a href="#hw-ok">2. HW Successes (10)</a>
    <a href="#r5-ok">3. Rank-5 Std Successes (10)</a>
    <a href="#r5-fail">4. Rank-5 Std Failures (10)</a>
  </div>

  <h2 id="hw-fail">1. 10 Random Failures — Heavily Handwritten (pool={len(hw_fail)})</h2>
  {render_cards(s_hw_fail, False)}

  <h2 id="hw-ok">2. 10 Random Successes — Heavily Handwritten (pool={len(hw_ok)})</h2>
  {render_cards(s_hw_ok, True)}

  <h2 id="r5-ok">3. 10 Random Successes — Rank-5 Standard (pool={len(r5_ok)})</h2>
  {render_cards(s_r5_ok, True)}

  <h2 id="r5-fail">4. 10 Random Failures — Rank-5 Standard (pool={len(r5_fail)})</h2>
  {render_cards(s_r5_fail, False)}
</body>
</html>
"""
    out_p = Path(args.out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(page, encoding="utf-8")
    print(f"Wrote {out_p} ({out_p.stat().st_size/1024:.1f} KB) | HW ok={len(hw_ok)} fail={len(hw_fail)} | R5Std ok={len(r5_ok)} fail={len(r5_fail)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
