"""Bounded, legibility-checked heavy synthetic appearance perturbations for H=64 RGB strips.

Targets the dominant real-world magazine failure modes:
  - heavy_low_contrast: ink-background luminance contrast ~10-60/255 (dark-on-light & light-on-dark)
  - heavy_uneven_bg: smooth illumination gradient (0.55-1.25) + low-frequency shadow/highlight field
  - heavy_blur: Gaussian defocus (sigma 0.3-1.0px, bounded extreme <=10% up to 1.25px) or 2-3px directional motion
  - heavy_combined: moderate combination (never stacking max severity simultaneously)

Guarantees finite RGB uint8 output, anti-aliasing preservation, no hard binarization, and >=8/255
ink-vs-background luminance contrast so unreadable/blank positives are never emitted.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

HEAVY_MODES = (
    "heavy_low_contrast",
    "heavy_uneven_bg",
    "heavy_blur",
    "heavy_combined",
    "heavy_menu_glare",
)


def _luma(rgb_f: np.ndarray) -> np.ndarray:
    return 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]


def _motion_blur_rgb(arr_f: np.ndarray, k: int, angle_mode: str) -> np.ndarray:
    """Short 2-3px directional motion blur using pure NumPy (zero OpenCV dependency on Colab)."""
    if k <= 1:
        return arr_f
    padded = np.pad(arr_f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w, _ = arr_f.shape
    if angle_mode == "horiz":
        if k == 2:
            return 0.5 * (arr_f + padded[1 : h + 1, 2 : w + 2, :])
        return (padded[1 : h + 1, 0:w, :] + arr_f + padded[1 : h + 1, 2 : w + 2, :]) / 3.0
    if angle_mode == "vert":
        if k == 2:
            return 0.5 * (arr_f + padded[2 : h + 2, 1 : w + 1, :])
        return (padded[0:h, 1 : w + 1, :] + arr_f + padded[2 : h + 2, 1 : w + 1, :]) / 3.0
    # slight diagonal
    if k == 2:
        return 0.5 * (arr_f + padded[2 : h + 2, 2 : w + 2, :])
    return (padded[0:h, 0:w, :] + arr_f + padded[2 : h + 2, 2 : w + 2, :]) / 3.0


def _apply_low_contrast(
    arr_f: np.ndarray,
    fg_mask: np.ndarray,
    bg_mask: np.ndarray,
    alpha_f: np.ndarray,
    target_contrast: float,
) -> np.ndarray:
    """Pull foreground strokes smoothly toward local background color to achieve `target_contrast` (in 0..255 luma)."""
    lum = _luma(arr_f)
    fg_l = float(lum[fg_mask].mean())
    bg_l = float(lum[bg_mask].mean())
    cur_c = abs(fg_l - bg_l)
    if cur_c <= target_contrast or cur_c < 1e-3:
        return arr_f
    # Keep fraction `keep = target_contrast / cur_c` of stroke contrast relative to mean bg color
    keep = max(0.08, min(1.0, target_contrast / cur_c))
    bg_rgb = arr_f[bg_mask].mean(axis=0, keepdims=True)  # [1, 3]
    # Soft spatial blend weighted by stroke alpha so background texture stays natural
    w = np.clip(alpha_f, 0.0, 1.0)[:, :, None] * (1.0 - keep)
    return arr_f * (1.0 - w) + bg_rgb[None, :, :] * w


def _apply_uneven_illumination(
    arr_f: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    lo_mul: float,
    hi_mul: float,
) -> tuple[np.ndarray, float, float]:
    h, w, _ = arr_f.shape
    # Smooth linear gradient + 1-2 broad Gaussian shadow/highlight blobs
    m0 = rng.uniform(lo_mul, hi_mul)
    m1 = rng.uniform(lo_mul, hi_mul)
    gx = np.linspace(m0, m1, w, dtype=np.float32)[None, :]
    v0 = rng.uniform(0.90, 1.08)
    v1 = rng.uniform(0.90, 1.08)
    gy = np.linspace(v0, v1, h, dtype=np.float32)[:, None]
    field = gx * gy

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.randint(1, 2)):
        cx = rng.uniform(0.0, float(w))
        cy = rng.uniform(0.0, float(h))
        sx = rng.uniform(max(18.0, 0.18 * w), max(36.0, 0.55 * w))
        sy = rng.uniform(16.0, 48.0)
        amp = rng.uniform(-0.22, 0.18)
        blob = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
        field = field + amp * blob

    field = np.clip(field, lo_mul, hi_mul)
    out = np.clip(arr_f * field[:, :, None], 0.0, 255.0)
    return out, float(field.min()), float(field.max())


def _apply_blur(arr_f: np.ndarray, rng: random.Random, *, min_sigma: float, max_sigma: float) -> tuple[np.ndarray, float]:
    if rng.random() < 0.72:
        sigma = rng.uniform(min_sigma, max_sigma)
        im = Image.fromarray(np.clip(arr_f, 0, 255).astype(np.uint8), mode="RGB")
        im = im.filter(ImageFilter.GaussianBlur(radius=sigma))
        return np.asarray(im, dtype=np.float32), round(sigma, 3)
    k = rng.choice([2, 3])
    angle = rng.choice(["horiz", "vert", "diag"])
    return _motion_blur_rgb(arr_f, k, angle), round(0.45 * k, 3)


def apply_heavy_appearance(
    strip_rgb: np.ndarray,
    alpha_full: np.ndarray,
    mode: str,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    is_extreme: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply bounded, legibility-verified heavy perturbation to an H=64 RGB strip without mutating input."""
    if mode not in HEAVY_MODES:
        raise ValueError(f"Unknown heavy mode: {mode!r}. Expected one of {HEAVY_MODES}")
    if strip_rgb.dtype != np.uint8 or strip_rgb.ndim != 3 or strip_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 [H,W,3], got {strip_rgb.dtype}, {strip_rgb.shape}")

    arr_orig = strip_rgb.astype(np.float32)
    arr = arr_orig.copy()
    alpha_f = alpha_full.astype(np.float32) / 255.0
    fg_mask = alpha_full > 48
    bg_mask = alpha_full < 16
    if int(fg_mask.sum()) < 8 or int(bg_mask.sum()) < 16:
        # Degenerate mask fallback: return unperturbed clean strip
        return strip_rgb.copy(), {
            "mode": mode,
            "is_extreme": False,
            "fallback_clean": True,
            "post_contrast_luma": 0.0,
            "blur_sigma": 0.0,
            "illum_min": 1.0,
            "illum_max": 1.0,
            "clip_black_frac": 0.0,
            "clip_white_frac": 0.0,
        }

    extreme = (rng.random() < 0.08) if is_extreme is None else bool(is_extreme)
    blur_sigma = 0.0
    illum_min, illum_max = 1.0, 1.0

    if mode == "heavy_low_contrast":
        target_c = rng.uniform(34.0, 46.0) if extreme else rng.uniform(44.0, 82.0)
        arr = _apply_low_contrast(arr, fg_mask, bg_mask, alpha_f, target_c)
        # Subtle sensor/paper noise (2-5/255)
        arr = np.clip(arr + np_rng.normal(0.0, rng.uniform(1.5, 4.5), size=arr.shape).astype(np.float32), 0.0, 255.0)
    elif mode == "heavy_uneven_bg":
        lo_m = 0.55 if extreme else 0.65
        hi_m = 1.25 if extreme else 1.18
        arr, illum_min, illum_max = _apply_uneven_illumination(arr, rng, np_rng, lo_mul=lo_m, hi_mul=hi_m)
    elif mode == "heavy_blur":
        lo_s = 0.95 if extreme else 0.35
        hi_s = 1.25 if extreme else 0.95
        arr, blur_sigma = _apply_blur(arr, rng, min_sigma=lo_s, max_sigma=hi_s)
    elif mode == "heavy_combined":
        # Moderate combination (never stacking all extremes simultaneously)
        target_c = rng.uniform(38.0, 52.0) if extreme else rng.uniform(48.0, 85.0)
        arr = _apply_low_contrast(arr, fg_mask, bg_mask, alpha_f, target_c)
        arr, illum_min, illum_max = _apply_uneven_illumination(arr, rng, np_rng, lo_mul=0.72, hi_mul=1.15)
        arr, blur_sigma = _apply_blur(arr, rng, min_sigma=0.30, max_sigma=0.80 if extreme else 0.70)
        arr = np.clip(arr + np_rng.normal(0.0, rng.uniform(1.0, 3.5), size=arr.shape).astype(np.float32), 0.0, 255.0)
    elif mode == "heavy_menu_glare":
        # Targeted synthetic menu augmentations:
        # 1. Alpha-blended textured background (wood grain / laminated glossy paper / warm izakaya tint)
        h, w, _ = arr.shape
        bg_kind = rng.choice(["wood_grain", "laminated_glossy", "warm_izakaya"])
        bg_layer = arr.copy()
        if bg_kind == "wood_grain":
            coords = np.arange(h, dtype=np.float32) if rng.random() < 0.5 else np.arange(w, dtype=np.float32)
            wave = np.sin(coords * rng.uniform(0.10, 0.28) + rng.uniform(0.0, 6.28)) * rng.uniform(8.0, 18.0)
            tint = np.array([rng.uniform(0.95, 1.08), rng.uniform(0.84, 0.96), rng.uniform(0.68, 0.84)], dtype=np.float32)
            bg_layer = bg_layer * tint[None, None, :] + (wave[:, None, None] if len(wave) == h else wave[None, :, None])
        elif bg_kind == "laminated_glossy":
            bg_layer += np_rng.normal(0.0, rng.uniform(3.0, 7.0), size=(h, w, 3)).astype(np.float32)
        else:  # warm_izakaya
            tint = np.array([rng.uniform(1.02, 1.12), rng.uniform(0.90, 1.00), rng.uniform(0.72, 0.88)], dtype=np.float32)
            bg_layer = bg_layer * tint[None, None, :] + np_rng.normal(0.0, rng.uniform(2.5, 6.0), size=(h, w, 3)).astype(np.float32)
        bg_blend = np.clip(1.0 - alpha_f, 0.0, 1.0)[:, :, None] * rng.uniform(0.45, 0.85)
        arr = np.clip(arr * (1.0 - bg_blend) + bg_layer * bg_blend, 0.0, 255.0)
        # 2. Bounded low-contrast (min 0.45 so strokes remain human-readable) & gamma shifts
        c_factor = rng.uniform(0.45, 0.85)
        mean_val = arr.mean(axis=(0, 1), keepdims=True)
        arr = np.clip((arr - mean_val) * c_factor + mean_val, 0.0, 255.0)
        gamma = rng.uniform(0.60, 1.80)
        arr = np.clip(((arr / 255.0) ** gamma) * 255.0, 0.0, 255.0)
        # 3. Spatial lighting gradient + overhead spotlight glare on glossy menu
        arr, illum_min, illum_max = _apply_uneven_illumination(arr, rng, np_rng, lo_mul=0.68, hi_mul=1.22)
        if rng.random() < 0.75:
            cx = rng.uniform(0.15, 0.85) * w
            cy = rng.uniform(0.10, 0.90) * h
            sx = rng.uniform(0.18, 0.45) * max(16.0, float(w))
            sy = rng.uniform(0.35, 0.85) * float(h)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            glare = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
            arr = np.clip(arr + glare[:, :, None] * rng.uniform(22.0, 68.0), 0.0, 255.0)
        # 4. Mild Gaussian blur (sigma 0.3-1.0) matching phone camera focus
        arr, blur_sigma = _apply_blur(arr, rng, min_sigma=0.30, max_sigma=1.00)

    # Legibility safety floor: ensure post-perturbation ink-vs-background luminance contrast >= 30.0/255
    lum_post = _luma(arr)
    post_c = abs(float(lum_post[fg_mask].mean()) - float(lum_post[bg_mask].mean()))
    if post_c < 30.0:
        # Blend gently back toward clean strip until contrast >= 32.0/255
        for blend in (0.20, 0.35, 0.50, 0.65, 0.80, 1.0):
            cand = arr * (1.0 - blend) + arr_orig * blend
            lc = _luma(cand)
            c_val = abs(float(lc[fg_mask].mean()) - float(lc[bg_mask].mean()))
            if c_val >= 32.0 or blend == 1.0:
                arr = cand
                post_c = c_val
                break

    arr = np.clip(arr, 0.0, 255.0)
    assert np.isfinite(arr).all(), f"Non-finite heavy augmentation output for mode={mode}"
    out_u8 = np.rint(arr).astype(np.uint8)
    meta = {
        "mode": mode,
        "is_extreme": extreme,
        "fallback_clean": False,
        "post_contrast_luma": round(post_c, 2),
        "blur_sigma": blur_sigma,
        "illum_min": round(illum_min, 3),
        "illum_max": round(illum_max, 3),
        "clip_black_frac": round(float((out_u8 == 0).mean()), 4),
        "clip_white_frac": round(float((out_u8 == 255).mean()), 4),
    }
    return out_u8, meta
