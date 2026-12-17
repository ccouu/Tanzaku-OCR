#!/usr/bin/env python3
"""Build a new 900-crop Frequency-Based Multi-Style Heavy-HW + Distractors evaluation benchmark.

Uses our upgraded variable blending (alpha, multiply, color_burn, ink_bleed, chalk_screen),
continuous brush physics jitter, mixed KanjiVG (approach_a) & random-font skeletonization (approach_b),
all 5 HEAVY_MODES, menu distractors, and neighbor bleed. Strictly unseen seed (2026121777).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l6_v02_final import vocab
from src.recognition.manifest_schema import canonicalize_text
from src.recognition.render.heavy_appearance import HEAVY_MODES
from src.recognition.render.unified_renderer import (
    RendererConfig,
    discover_fonts,
    render_specs,
    scan_font_cmaps,
)

OUT_DIR = ROOT / "outputs/recognition/evaluation/heavy_hw_freq_multistyle_900_20261217"
IMG_DIR = OUT_DIR / "crops"
MAN_P = OUT_DIR / "heavy_hw_freq_multistyle_900.jsonl"
TERMS_P = ROOT / "outputs/recognition/training_runs/l5b_vs_l6d_clean_ctcslice_20261217/dish_fish_terms_20261217.txt"
JP_CHAR_RE = re.compile(r"^[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]$")


def find_jp_font(size: int = 14):
    for fp in [r"C:\Windows\Fonts\meiryo.ttc", r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\msgothic.ttc"]:
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fonts_dir = ROOT / "data/resources/fonts"
    font_paths = discover_fonts(fonts_dir)
    cmaps = scan_font_cmaps(font_paths, vocab)
    vset = set(vocab)

    # 1. Compute real-menu character frequencies (freq^0.5)
    cf = Counter()
    real_texts = set()
    for mp in (
        ROOT / "data/processed/recognition/batch8_r35_dbnet_rebased_20261211/batch8_r35_dbnet_merged_train.jsonl",
        ROOT / "data/processed/recognition/hw2_gold86_20261210/hw2_gold86_merged_train.jsonl",
    ):
        if not mp.is_file():
            continue
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ct = canonicalize_text(str(json.loads(ln).get("text") or "").strip())
            if ct:
                real_texts.add(ct)
            for ch in ct:
                if ch in vset and JP_CHAR_RE.match(ch):
                    cf[ch] += 1

    menu_chars = [c for c, cnt in cf.items() if cnt >= 15 and any(ord(c) in cm for cm in cmaps.values())]
    char_weights = [float(cf[c]) ** 0.5 for c in menu_chars]

    # 2. Load real Dishes & Fish terms weighted by mean character frequency^0.5
    raw_terms = [t.strip() for t in TERMS_P.read_text(encoding="utf-8").splitlines() if t.strip()]
    dish_terms = []
    dish_weights = []
    for t in raw_terms:
        if 3 <= len(t) <= 10 and any(all(ord(c) in cm for c in t) for cm in cmaps.values()):
            w = sum(float(cf.get(c, 5)) ** 0.5 for c in t) / len(t)
            dish_terms.append(t)
            dish_weights.append(w)

    rng = random.Random(2026121777)
    heavy_modes = sorted(HEAVY_MODES)
    nb_pool = dish_terms[:120]
    prices = ["¥380", "¥480", "¥550", "¥680", "¥780", "¥850", "¥980", "¥1,200", "450円", "600円", "880円", "1,280円"]

    specs = []
    # 450 freq-weighted Dish/Fish phrases + 450 freq-weighted non-vocab 3-6 char strings (15% with price suffix)
    for i in range(900):
        ori = 0 if (i % 2 == 0) else 1
        if i < 450:
            txt = rng.choices(dish_terms, weights=dish_weights, k=1)[0]
            if rng.random() < 0.15 and len(txt) <= 6:
                txt = f"{txt} {rng.choice(prices)}"
            cohort = "freq_dish_fish"
        else:
            L = rng.choice([3, 4, 5, 6])
            txt = None
            for _ in range(30):
                cand = "".join(rng.choices(menu_chars, weights=char_weights, k=L))
                if cand not in real_texts and any(all(ord(c) in cm for c in cand) for cm in cmaps.values()):
                    txt = cand
                    break
            txt = txt or rng.choices(dish_terms, weights=dish_weights, k=1)[0]
            cohort = "freq_nonvocab_3_6ch"

        specs.append({
            "record_id": f"hw_fms_{i:04d}",
            "original_text": txt,
            "orientation_flag": ori,
            "split": "test",
            "stream": cohort,
            "appearance": heavy_modes[i % len(heavy_modes)],
            "bg_tier": rng.choice(["plain", "light_texture", "moderate_texture"]),
            "calligraphic_mode": "approach_a" if (i % 2 == 0) else "approach_b",
            "brush_bucket": "auto",
            "provider": "calligraphic_brush_v1",
            "apply_menu_distractors": True,
            "neighbor_texts": [nb_pool[rng.randrange(len(nb_pool))]] if (rng.random() < 0.60) else [],
            "render_seed": 2026121777 + i * 71,
        })

    print(f"[BUILD] Rendering 900 freq-based multi-style Heavy-HW+Dist crops (450 Dish/Fish + 450 NonVocab)...", flush=True)
    rows, _ = render_specs(
        specs,
        fonts_dir=fonts_dir,
        out_images_dir=IMG_DIR,
        rel_prefix="crops",
        vocab_chars=vocab,
        config=RendererConfig(reuse_cached=False),
        workers=8,
        manifest_out_path=MAN_P,
    )
    print(f"[DONE] Saved {len(rows)} crops -> {MAN_P}", flush=True)

    # Render 24-crop visual preview
    f_lbl = find_jp_font(14)
    sample = rows[:12] + rows[450:462]
    cols, cw, ch = 2, 720, 112
    grid = Image.new("RGB", (cols * cw + 20, (len(sample) // cols) * ch + 40), (246, 247, 250))
    draw = ImageDraw.Draw(grid)
    draw.text((12, 10), "New Heavy-HW+Dist Freq Multi-Style Bench (900) — 12 Dish/Fish + 12 NonVocab Samples", fill=(15, 20, 30), font=f_lbl)
    for idx, r in enumerate(sample):
        ri, ci = divmod(idx, cols)
        x0, y0 = 10 + ci * cw, 38 + ri * ch
        draw.rectangle([x0, y0, x0 + cw - 8, y0 + ch - 8], fill=(255, 255, 255), outline=(190, 198, 212), width=1)
        im = Image.open(OUT_DIR / r["image_rel"]).convert("RGB")
        vw = min(int(r.get("valid_width") or im.width), im.width)
        im_c = im.crop((0, 0, min(im.width, max(64, vw + 12)), im.height))
        sc = min((cw - 20) / im_c.width, 64.0 / im_c.height)
        im_r = im_c.resize((max(1, int(im_c.width * sc)), max(1, int(im_c.height * sc))), Image.BILINEAR)
        grid.paste(im_r, (x0 + 8, y0 + 34))
        ori = "V" if r.get("orientation_flag") == 1 else "H"
        draw.text((x0 + 8, y0 + 8), f"[{r['stream']} {ori}] {r['canonical_text']}", fill=(20, 30, 50), font=f_lbl)
    grid.save(OUT_DIR / "preview_24.png")
    print(f"[SAVED] {OUT_DIR / 'preview_24.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
