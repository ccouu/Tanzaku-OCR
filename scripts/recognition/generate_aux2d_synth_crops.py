#!/usr/bin/env python3
"""Generate 6,000 chaotic 64px synthetic Japanese menu crops with exact pixel-level 2-ch masks
(`0=paper, 1=target stroke, 2=foreign neighbor strokes / washes / red circles / underlines / rules`)
for L5_v08 Auxiliary 2D Spatial Supervision (`AuxSpatialStrokeHead`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.long_line_inference import bucket_image  # noqa: E402
from src.recognition.manifest_schema import SCHEMA_VERSION  # noqa: E402

RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v08_aux2d_synth6k_20261211"
FONTS_DIR = ROOT / "outputs/recognition/training_runs/l4_v16_batch8_20261206/payload/fonts/train"
VOCAB_PATH = ROOT / "outputs/recognition/training_runs/l5_v08_aux2d_gate_20261211/payload/vocab.json"
PHRASE_SOURCES = [
    ROOT / "outputs/recognition/training_runs/l5_v07_hw2_gold86_20261211/manifests/hw2_gold86_v7_rgbm.jsonl",
    ROOT / "outputs/recognition/training_runs/l5_v07_hw2_gold86_20261211/manifests/l5_v06_train_rebased.jsonl",
]

LIGHT_PAPERS = [
    (242, 236, 224), (248, 245, 236), (235, 224, 202), (228, 215, 192),
    (250, 248, 242), (238, 232, 218), (222, 208, 182), (245, 238, 228),
]
DARK_BOARDS = [
    (28, 30, 34), (36, 44, 38), (42, 34, 28), (24, 26, 30), (48, 38, 32),
]
LIGHT_INKS = [
    (22, 22, 24), (38, 36, 34), (58, 54, 50), (18, 26, 46),
    (175, 28, 26), (195, 45, 28), (150, 30, 30), (32, 65, 42),
]
DARK_INKS = [
    (242, 240, 234), (248, 232, 145), (245, 165, 165), (225, 72, 62),
    (175, 225, 245), (240, 195, 120),
]
WASH_COLORS_LIGHT = [
    (145, 142, 138), (168, 164, 158), (230, 140, 75), (235, 185, 85),
    (215, 85, 75), (125, 155, 135), (195, 110, 95),
]
WASH_COLORS_DARK = [
    (95, 95, 102), (120, 70, 65), (75, 98, 82), (110, 95, 65),
]


def can_ctc_fit(text: str, valid_width: int, stride: int = 4) -> bool:
    if not text:
        return True
    t_frames = valid_width // stride
    min_req = len(text) + sum(1 for a, b in zip(text, text[1:]) if a == b)
    return t_frames >= min_req + 1


def load_fonts_and_cmaps() -> list[tuple[str, set[int]]]:
    out = []
    for p in sorted(FONTS_DIR.glob("*")):
        if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
            continue
        try:
            tt = TTFont(str(p), fontNumber=0)
            cm = set((tt.getBestCmap() or {}).keys())
            if len(cm) > 500:
                out.append((str(p), cm))
        except Exception:
            pass
    return out


def load_phrases(vocab_set: set[str]) -> list[str]:
    phrases: list[str] = []
    for sp in PHRASE_SOURCES:
        if not sp.is_file():
            continue
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            t = str(r.get("canonical_text", "")).strip()
            if 1 <= len(t) <= 14 and all((c.isspace() or c in vocab_set) for c in t):
                phrases.append(t)
    return list(dict.fromkeys(phrases))


def _render_text_mask(text: str, font_path: str, font_size: int, is_vert: bool, jitter: bool, rng: random.Random) -> Image.Image:
    """Render crisp grayscale alpha mask of `text` (horizontal if not is_vert, else vertical)."""
    font = ImageFont.truetype(font_path, font_size)
    if not is_vert:
        # Render per-char with slight baseline/scale jitter for handwritten feel
        glyphs = []
        total_w = 4
        max_h = font_size + 12
        for ch in text:
            sz = max(14, int(round(font_size * rng.uniform(0.90, 1.10)))) if jitter else font_size
            f = ImageFont.truetype(font_path, sz) if sz != font_size else font
            bb = f.getbbox(ch)
            if not bb:
                total_w += sz // 2
                continue
            gw, gh = max(2, bb[2] - bb[0] + 4), max(2, bb[3] - bb[1] + 4)
            gm = Image.new("L", (gw, gh), 0)
            ImageDraw.Draw(gm).text((-bb[0] + 2, -bb[1] + 2), ch, fill=255, font=f)
            if jitter and rng.random() < 0.45:
                gm = gm.rotate(rng.uniform(-6.0, 6.0), resample=Image.Resampling.BILINEAR, expand=True)
            dy = rng.randint(-4, 4) if jitter else 0
            glyphs.append((total_w, dy, gm))
            total_w += gm.width + rng.randint(-2, 3)
            max_h = max(max_h, gm.height + 12)
        canvas = Image.new("L", (max(16, total_w + 6), max(20, max_h)), 0)
        for gx, dy, gm in glyphs:
            gy = max(0, (canvas.height - gm.height) // 2 + dy)
            canvas.paste(gm, (gx, gy), gm)
        return canvas
    else:
        # Vertical text: stack top-to-bottom, then rotate 90 deg CCW (matching MenuRecognizer vertical convention!)
        glyphs = []
        total_h = 4
        max_w = font_size + 12
        for ch in text:
            sz = max(14, int(round(font_size * rng.uniform(0.90, 1.10)))) if jitter else font_size
            f = ImageFont.truetype(font_path, sz) if sz != font_size else font
            bb = f.getbbox(ch)
            if not bb:
                total_h += sz // 2
                continue
            gw, gh = max(2, bb[2] - bb[0] + 4), max(2, bb[3] - bb[1] + 4)
            gm = Image.new("L", (gw, gh), 0)
            ImageDraw.Draw(gm).text((-bb[0] + 2, -bb[1] + 2), ch, fill=255, font=f)
            if jitter and rng.random() < 0.40:
                gm = gm.rotate(rng.uniform(-6.0, 6.0), resample=Image.Resampling.BILINEAR, expand=True)
            dx = rng.randint(-4, 4) if jitter else 0
            glyphs.append((dx, total_h, gm))
            total_h += gm.height + rng.randint(-2, 3)
            max_w = max(max_w, gm.width + 12)
        canvas = Image.new("L", (max(20, max_w), max(16, total_h + 6)), 0)
        for dx, gy, gm in glyphs:
            gx = max(0, (canvas.width - gm.width) // 2 + dx)
            canvas.paste(gm, (gx, gy), gm)
        return canvas.transpose(Image.Transpose.ROTATE_90)


def generate_one(
    idx: int,
    phrases: list[str],
    fonts: list[tuple[str, set[int]]],
    out_rgb_dir: Path,
    out_mask_dir: Path,
) -> dict[str, Any] | None:
    rng = random.Random(2026121100 + idx)
    text = rng.choice(phrases)
    # Pick a font covering all chars in `text`
    cand_fonts = [fp for fp, cm in fonts if all((c.isspace() or ord(c) in cm) for c in text)]
    if not cand_fonts:
        return None
    font_path = rng.choice(cand_fonts)
    is_vert = rng.random() < 0.38
    font_size = rng.randint(28, 44)
    jitter = rng.random() < 0.70

    fg_alpha_raw = _render_text_mask(text, font_path, font_size, is_vert, jitter, rng)
    # Fit target height into ~42..54px inside 64px strip
    target_h = rng.randint(36, 54)
    sc = target_h / max(1.0, float(fg_alpha_raw.height))
    tw = max(12, int(round(fg_alpha_raw.width * sc)))
    if tw > 480:
        sc2 = 480.0 / tw
        tw = 480
        target_h = max(20, int(round(target_h * sc2)))
    pad_l = rng.randint(4, 14)
    pad_r = rng.randint(4, 14)
    W = min(512, tw + pad_l + pad_r)
    H = 64
    if not can_ctc_fit(text, W):
        return None

    fg_resized = fg_alpha_raw.resize((min(tw, W - pad_l), target_h), Image.Resampling.BICUBIC)
    fg_full = Image.new("L", (W, H), 0)
    y_off = max(0, min(H - target_h, (H - target_h) // 2 + rng.randint(-4, 4)))
    fg_full.paste(fg_resized, (pad_l, y_off))

    # 1. Background canvas (paper or dark chalkboard + subtle gradient & grain)
    is_dark = rng.random() < 0.22
    base_col = np.array(rng.choice(DARK_BOARDS if is_dark else LIGHT_PAPERS), dtype=np.float32)
    bg = np.broadcast_to(base_col[None, None, :], (H, W, 3)).copy()
    # Illumination gradient
    gx = np.linspace(rng.uniform(-16, 16), rng.uniform(-16, 16), W, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), H, dtype=np.float32)[:, None, None]
    noise = np.random.default_rng(2026121100 + idx).normal(0, rng.uniform(2.0, 7.0), (H, W, 3)).astype(np.float32)
    bg = np.clip(bg + gx + gy + noise, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(bg, mode="RGB")

    # Track exact class-2 (foreign / distractor) pixel mask
    dist_mask = np.zeros((H, W), dtype=np.uint8)

    # 2. Paint UNDER-TEXT distractors (sumi-e gray washes, translucent highlighters, watercolor blobs)
    if rng.random() < 0.55:
        wash_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        wd = ImageDraw.Draw(wash_layer)
        n_w = rng.randint(1, 3)
        wcol = rng.choice(WASH_COLORS_DARK if is_dark else WASH_COLORS_LIGHT)
        for _ in range(n_w):
            x0 = rng.randint(-10, max(0, W - 20))
            x1 = min(W + 10, x0 + rng.randint(25, max(40, W)))
            y0 = rng.randint(2, H - 18)
            y1 = min(H - 2, y0 + rng.randint(8, 26))
            al = rng.randint(75, 165)
            if rng.random() < 0.6:
                wd.line([(x0, (y0 + y1) // 2 + rng.randint(-5, 5)), (x1, (y0 + y1) // 2 + rng.randint(-5, 5))],
                        fill=(*wcol, al), width=rng.randint(8, 22))
            else:
                wd.ellipse([x0, y0, x1, y1], fill=(*wcol, al))
        if rng.random() < 0.5:
            wash_layer = wash_layer.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.2)))
        wa = np.asarray(wash_layer)[:, :, 3]
        dist_mask[wa >= 45] = 1
        canvas = Image.alpha_composite(canvas.convert("RGBA"), wash_layer).convert("RGB")

    # 3. Paint INTRUDING NEIGHBOR LINE strokes (top rows 0..18 and/or bottom rows 46..64)
    ink_col = rng.choice(DARK_INKS if is_dark else LIGHT_INKS)
    if rng.random() < 0.65:
        nb_text = rng.choice(phrases)
        nb_fonts = [fp for fp, cm in fonts if all((c.isspace() or ord(c) in cm) for c in nb_text)]
        if nb_fonts:
            nb_alpha = _render_text_mask(nb_text, rng.choice(nb_fonts), rng.randint(26, 42), is_vert, True, rng)
            nb_h = rng.randint(32, 48)
            nb_w = max(12, int(round(nb_alpha.width * (nb_h / max(1.0, float(nb_alpha.height))))))
            nb_res = nb_alpha.resize((nb_w, nb_h), Image.Resampling.BICUBIC)
            # 60% SAME color as target line (hardest real HW case!), 40% contrasting ink
            nb_col = ink_col if rng.random() < 0.60 else rng.choice(DARK_INKS if is_dark else LIGHT_INKS)
            nb_canvas = Image.new("L", (W, H), 0)
            sides = rng.choice(["top", "bot", "both"])
            if sides in ("top", "both"):
                ny = rng.randint(-nb_h + 6, -nb_h + 18)
                nx = rng.randint(-10, max(0, W // 2))
                nb_canvas.paste(nb_res, (nx, ny))
            if sides in ("bot", "both"):
                ny = rng.randint(H - 18, H - 6)
                nx = rng.randint(-10, max(0, W // 2))
                nb_canvas.paste(nb_res, (nx, ny))
            nb_arr = np.asarray(nb_canvas)
            dist_mask[nb_arr >= 45] = 1
            col_im = Image.new("RGB", (W, H), nb_col)
            canvas = Image.composite(col_im, canvas, nb_canvas)

    # 4. Paint TARGET LINE foreground strokes (class = 1, ALWAYS takes priority over under-text wash!)
    fg_col_im = Image.new("RGB", (W, H), ink_col)
    canvas = Image.composite(fg_col_im, canvas, fg_full)

    # 5. Paint OVER-TEXT distractors (same-color underlines, red circles, thin table rules/borders)
    if rng.random() < 0.45:
        ov_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov_layer)
        kind = rng.choice(["underline", "double_underline", "red_circle", "rule_border"])
        if kind in ("underline", "double_underline"):
            ucol = ink_col if rng.random() < 0.7 else (195, 38, 32)
            uy = min(H - 4, y_off + target_h + rng.randint(-2, 4))
            od.line([(pad_l, uy), (W - pad_r, uy + rng.randint(-2, 2))], fill=(*ucol, 220), width=rng.randint(2, 4))
            if kind == "double_underline" and uy + 5 < H:
                od.line([(pad_l, uy + 4), (W - pad_r, uy + 4)], fill=(*ucol, 210), width=2)
        elif kind == "red_circle":
            ccol = rng.choice([(205, 35, 30), (225, 85, 35), (35, 95, 190)])
            od.ellipse([2, 2, W - 3, H - 3], outline=(*ccol, 210), width=rng.randint(2, 4))
        else:
            rcol = ink_col if rng.random() < 0.5 else (110, 105, 100)
            if rng.random() < 0.5:
                od.line([(0, rng.randint(1, 5)), (W, rng.randint(1, 5))], fill=(*rcol, 200), width=rng.randint(1, 3))
            if rng.random() < 0.5:
                od.line([(0, rng.randint(H - 6, H - 2)), (W, rng.randint(H - 6, H - 2))], fill=(*rcol, 200), width=rng.randint(1, 3))
        ova = np.asarray(ov_layer)[:, :, 3]
        dist_mask[ova >= 50] = 1
        canvas = Image.alpha_composite(canvas.convert("RGBA"), ov_layer).convert("RGB")

    # Mild camera blur (p=0.25)
    if rng.random() < 0.25:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))

    # Build final 3-class pixel mask: 0=paper, 1=target stroke, 2=foreign/distractor
    fg_arr = np.asarray(fg_full)
    cls_mask = np.zeros((H, W), dtype=np.uint8)
    cls_mask[dist_mask > 0] = 2
    cls_mask[fg_arr >= 45] = 1  # Target stroke always labeled 1

    padded_rgb, bmeta = bucket_image(canvas, max_width=512)
    bw, bh = padded_rgb.width, padded_rgb.height
    vw = int(bmeta["valid_width"])
    padded_am = np.zeros((bh, bw), dtype=np.uint8)
    padded_am[:, :vw] = cls_mask[:, :vw]

    rid = f"aux2d_synth_{idx:05d}"
    rgb_dst = out_rgb_dir / f"{rid}.png"
    am_dst = out_mask_dir / f"{rid}.png"
    padded_rgb.save(rgb_dst)
    Image.fromarray(padded_am, mode="L").save(am_dst)

    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": rid,
        "original_text": text,
        "canonical_text": text,
        "image_rel": f"images/synth_aux_rgb/{rid}.png",
        "aux_mask_rel": f"images/synth_aux_masks/{rid}.png",
        "image_sha256": hashlib.sha256(rgb_dst.read_bytes()).hexdigest(),
        "native_width": W,
        "native_height": H,
        "physical_width": bw,
        "physical_height": bh,
        "valid_width": vw,
        "bucket": bw,
        "orientation_flag": 1 if is_vert else 0,
        "split": "train",
        "source": "aux2d_cluttered_synth_6k",
        "parent_id": rid,
        "provider": "aux2d_synth_v1",
        "stream": "aux2d_cluttered_synth",
        "aug_mode": "none",
        "kl_mask": False,
        "is_negative": False,
        "negative_verified": False,
        "negative_verification_source": None,
    }


def main() -> int:
    t0 = time.perf_counter()
    out_rgb_dir = RUN_DIR / "images/synth_aux_rgb"
    out_mask_dir = RUN_DIR / "images/synth_aux_masks"
    out_rgb_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "manifests").mkdir(parents=True, exist_ok=True)

    vocab_set = set(json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["characters"])
    fonts = load_fonts_and_cmaps()
    phrases = load_phrases(vocab_set)
    print(f"[INIT] Loaded {len(fonts)} fonts, {len(phrases)} verified menu phrases", flush=True)

    target_n = 6000
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(generate_one, i, phrases, fonts, out_rgb_dir, out_mask_dir) for i in range(target_n + 400)]
        for f in futs:
            r = f.result()
            if r is not None:
                records.append(r)
                if len(records) >= target_n:
                    break

    out_m = RUN_DIR / "manifests/aux2d_synth_6k.jsonl"
    out_m.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    n_v = sum(1 for r in records if r["orientation_flag"] == 1)
    print(f"[DONE] Generated {len(records)} cluttered 64px synth crops (H={len(records)-n_v}, V={n_v}) in {time.perf_counter()-t0:.1f}s -> {out_m}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
