"""Reusable opt-in synthetic eight-stressor benchmark renderer (inference-only stress test).

Renders paired clean + single-stressor + combined-stressor H=64 RGB line strips from the
EXACT same base glyph alpha mask, font, and text (common 2105 vocab, heldout fonts).

Eight stressors (all pixel measurements in final H=64 content space before right-padding):
  1. rotation: +/-3..10 deg (bins 3-5, 6-8, 9-10) on enlarged canvas with full glyph containment
  2. low_contrast: 8..24/255 measured Y-luminance contrast (bins 8-12, 13-18, 19-24), both polarities
  3. ink_bg_noise: plain bg + bg-colored correlated noise patches ON ink alpha (10/25/40% occluded)
  4. thin_strokes: same-font-size soft SDF alpha thinning (~15/30/45% ink mass reduction)
  5. severe_erosion: mask-only morphological erosion (1px/2px H64-equiv); flags unreadable extremes
  6. low_res_upsample: downsample height to 8/12/16px then upsample to H=64 (+ optional mild defocus)
  7. saturated_color: plain yellow/gold/red/orange/green paper + sepia/brown ink (luma vs isoluminant)
  8. border_sliver: exact 2px or 3px neighbor glyph sliver at border without clipping target glyphs
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter

from src.recognition.manifest_schema import choose_bucket, SUPPORTED_BUCKETS
from src.recognition.render.renderer_v65 import _render_mask
from src.recognition.render.renderer_v66 import _render_vertical_mask

STRESSOR_NAMES = (
    "rotation",
    "low_contrast",
    "ink_bg_noise",
    "thin_strokes",
    "severe_erosion",
    "low_res_upsample",
    "saturated_color",
    "border_sliver",
)

SATURATED_BGS: dict[str, tuple[int, int, int]] = {
    "yellow": (247, 216, 59),   # #F7D83B
    "gold": (212, 175, 55),     # #D4AF37
    "red": (214, 52, 42),       # #D6342A
    "orange": (242, 133, 34),   # #F28522
    "green": (58, 166, 85),     # #3AA655
}

WARM_INKS: list[tuple[str, tuple[int, int, int]]] = [
    ("dark_sepia", (59, 35, 20)),     # #3B2314
    ("umber_brown", (84, 52, 28)),    # #54341C
    ("warm_sepia", (112, 72, 40)),    # #704828
    ("chestnut", (130, 78, 42)),      # #824E2A
]


def _rgb_luma(rgb: tuple[int, int, int] | np.ndarray) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def _luma_img(arr_f: np.ndarray) -> np.ndarray:
    return 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]


def render_base_glyph_mask(
    text: str,
    font_path: str,
    font_cmap: set[int],
    orientation_flag: int,
    rng: random.Random,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render tight base glyph alpha mask (already rotated 90 CCW if vertical, matching H=64 recognizer frame)."""
    if orientation_flag == 1:
        step = min(44, max(28, int(round(440.0 / max(1, len(text))))))
        vmask = _render_vertical_mask(text, font_path, step, font_cmap)
        rot_mask = np.asarray(Image.fromarray(vmask).transpose(Image.Transpose.ROTATE_90))
        mh, mw = rot_mask.shape
        target_h = rng.randint(36, 48)
        scale = min(target_h / float(max(1, mh)), 460.0 / float(max(1, mw)))
        sw = max(6, int(round(mw * scale)))
        sh = max(6, min(50, int(round(mh * scale))))
        alpha = np.asarray(Image.fromarray(rot_mask).resize((sw, sh), Image.Resampling.BICUBIC), dtype=np.uint8)
    else:
        font_size = rng.randint(32, 46)
        hmask = _render_mask(text, font_path, font_size)
        mh, mw = hmask.shape
        target_h = rng.randint(36, 48)
        scale = min(target_h / float(max(1, mh)), 460.0 / float(max(1, mw)))
        sw = max(6, int(round(mw * scale)))
        sh = max(6, min(50, int(round(mh * scale))))
        alpha = np.asarray(Image.fromarray(hmask).resize((sw, sh), Image.Resampling.BICUBIC), dtype=np.uint8)

    # Guarantee crisp anti-aliased peak
    if int(alpha.max()) > 0 and int(alpha.max()) < 220:
        alpha = np.clip(alpha.astype(np.float32) * (240.0 / float(alpha.max())), 0, 255).astype(np.uint8)

    # Place centered on H=64 strip with generous margins (8..14px)
    lm = rng.randint(10, 14)
    rm = rng.randint(10, 14)
    valid_w = min(512, max(24, sw + lm + rm))
    if sw + lm > valid_w:
        lm = max(0, (valid_w - sw) // 2)
    y_off = max(4, min(64 - sh - 4, (64 - sh) // 2))
    alpha_64 = np.zeros((64, valid_w), dtype=np.uint8)
    end_x = min(valid_w, lm + sw)
    alpha_64[y_off : y_off + sh, lm:end_x] = alpha[:, : end_x - lm]
    return alpha_64, {
        "glyph_wh": [sw, sh],
        "valid_w": valid_w,
        "y_off": y_off,
        "left_margin": lm,
        "base_alpha_mass": float(alpha_64.astype(np.float32).sum()),
    }


def _composite_rgb(
    alpha_64: np.ndarray,
    bg_rgb: tuple[int, int, int],
    ink_rgb: tuple[int, int, int],
    sliver_alpha: np.ndarray | None = None,
    sliver_rgb: tuple[int, int, int] | None = None,
) -> np.ndarray:
    h, w = alpha_64.shape
    out = np.empty((h, w, 3), dtype=np.float32)
    out[:, :, 0] = bg_rgb[0]
    out[:, :, 1] = bg_rgb[1]
    out[:, :, 2] = bg_rgb[2]
    if sliver_alpha is not None and sliver_rgb is not None:
        sa = (sliver_alpha.astype(np.float32) / 255.0)[:, :, None]
        sc = np.array(sliver_rgb, dtype=np.float32)[None, None, :]
        out = out * (1.0 - sa) + sc * sa
    a = (alpha_64.astype(np.float32) / 255.0)[:, :, None]
    ic = np.array(ink_rgb, dtype=np.float32)[None, None, :]
    out = out * (1.0 - a) + ic * a
    return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)


def _apply_rotation_on_mask(alpha_64: np.ndarray, angle_deg: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate glyph alpha mask on enlarged canvas so ZERO target pixels are clipped, then fit into H=64."""
    ys, xs = np.nonzero(alpha_64 > 16)
    if len(xs) == 0:
        return alpha_64.copy(), {"angle_deg": angle_deg, "scale_applied": 1.0}
    tight = alpha_64[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    pad = 8
    padded = np.pad(tight, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    rot_im = Image.fromarray(padded, mode="L").rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
    rot_np = np.asarray(rot_im, dtype=np.uint8)
    rys, rxs = np.nonzero(rot_np > 12)
    if len(rxs) == 0:
        return alpha_64.copy(), {"angle_deg": angle_deg, "scale_applied": 1.0}
    rcrop = rot_np[rys.min() : rys.max() + 1, rxs.min() : rxs.max() + 1]
    rh, rw = rcrop.shape
    scale = min(1.0, 56.0 / float(max(1, rh)), 492.0 / float(max(1, rw)))
    if scale < 1.0:
        nw = max(4, int(round(rw * scale)))
        nh = max(4, int(round(rh * scale)))
        rcrop = np.asarray(Image.fromarray(rcrop, mode="L").resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.uint8)
        rh, rw = rcrop.shape
    new_w = min(512, max(alpha_64.shape[1], rw + 16))
    out = np.zeros((64, new_w), dtype=np.uint8)
    y0 = max(2, (64 - rh) // 2)
    x0 = max(4, (new_w - rw) // 2)
    out[y0 : y0 + rh, x0 : x0 + rw] = rcrop
    return out, {"angle_deg": round(angle_deg, 2), "scale_applied": round(scale, 3)}


def _apply_ink_bg_noise(alpha_64: np.ndarray, target_occ_frac: float, np_rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Modulate ONLY ink alpha with smooth correlated background-colored patches (plain background untouched)."""
    h, w = alpha_64.shape
    scale_px = float(np_rng.uniform(1.0, 2.2))
    field = gaussian_filter(np_rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), sigma=scale_px)
    fg = alpha_64 > 32
    if int(fg.sum()) < 8:
        return alpha_64.copy(), {"occluded_ink_frac": 0.0, "noise_scale_px": round(scale_px, 2)}
    thresh = float(np.quantile(field[fg], target_occ_frac))
    # Smooth sigmoid transition so anti-aliasing is preserved (not hard binary erosion)
    sd = float(np.std(field[fg])) + 1e-6
    keep_prob = 1.0 / (1.0 + np.exp(-(field - thresh) / (0.28 * sd)))
    out_f = alpha_64.astype(np.float32) * keep_prob
    out = np.rint(np.clip(out_f, 0.0, 255.0)).astype(np.uint8)
    occ = 1.0 - float(out.astype(np.float32).sum()) / max(1.0, float(alpha_64.astype(np.float32).sum()))
    return out, {"occluded_ink_frac": round(occ, 3), "noise_scale_px": round(scale_px, 2)}


def _apply_soft_thin(alpha_64: np.ndarray, target_reduction: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Same-font-size soft SDF alpha thinning preserving glyph bounding box and anti-aliasing."""
    fg_bin = alpha_64 > 24
    if int(fg_bin.sum()) < 8:
        return alpha_64.copy(), {"retained_alpha_frac": 1.0, "thin_gamma": 0.0}
    dist = distance_transform_edt(fg_bin).astype(np.float32)
    # Normalize distance relative to local stroke half-width (90th percentile of fg distances)
    d_ref = max(1.2, float(np.percentile(dist[fg_bin], 90)))
    d_norm = np.clip(dist / d_ref, 0.0, 1.0)
    # Power-law attenuation thins outer stroke edges continuously while preserving centerlines & AA
    gamma = max(0.35, target_reduction * 2.6)
    att = np.power(d_norm, gamma)
    out = np.rint(np.clip(alpha_64.astype(np.float32) * att, 0.0, 255.0)).astype(np.uint8)
    ret = float(out.astype(np.float32).sum()) / max(1.0, float(alpha_64.astype(np.float32).sum()))
    return out, {"retained_alpha_frac": round(ret, 3), "thin_gamma": round(gamma, 3)}


def _apply_severe_erosion(alpha_64: np.ndarray, radius_px: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask-only morphological erosion at H=64 scale; preserves and flags destroyed/alpha-empty cases honestly."""
    fg_bin = alpha_64 > 64
    dist = distance_transform_edt(fg_bin).astype(np.float32)
    keep = dist > radius_px
    out = np.where(keep, alpha_64, 0).astype(np.uint8)
    # Slight smooth edge so not purely aliased if strokes remain
    if int((out > 32).sum()) > 0:
        out = np.minimum(alpha_64, np.asarray(Image.fromarray(out, mode="L").filter(ImageFilter.GaussianBlur(0.35))))
    ret = float(out.astype(np.float32).sum()) / max(1.0, float(alpha_64.astype(np.float32).sum()))
    fg_px = int((out > 32).sum())
    unreadable = bool(ret < 0.12 or fg_px < 12)
    return out, {
        "erosion_radius_px": radius_px,
        "retained_alpha_frac": round(ret, 3),
        "remaining_fg_px": fg_px,
        "is_unreadable_extreme": unreadable,
    }


def _make_border_sliver(
    valid_w: int,
    side: str,
    penetration_px: int,
    neighbor_text: str,
    font_path: str,
    rng: random.Random,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render separate neighbor glyph mask so EXACTLY `penetration_px` (2 or 3) intrude at the chosen border."""
    assert penetration_px in (2, 3), f"penetration_px must be 2 or 3, got {penetration_px}"
    nmask = _render_mask(neighbor_text, font_path, rng.randint(30, 42))
    # Resize to ~H=38
    nh, nw = nmask.shape
    sc = 38.0 / float(max(1, nh))
    nm = np.asarray(Image.fromarray(nmask).resize((max(8, int(round(nw * sc))), 38), Image.Resampling.BICUBIC), dtype=np.uint8)
    sliver = np.zeros((64, valid_w), dtype=np.uint8)
    if side == "top":
        w_use = min(valid_w - 4, nm.shape[1])
        x0 = rng.randint(2, max(2, valid_w - w_use - 2))
        sliver[0:penetration_px, x0 : x0 + w_use] = nm[-penetration_px:, :w_use]
    elif side == "bottom":
        w_use = min(valid_w - 4, nm.shape[1])
        x0 = rng.randint(2, max(2, valid_w - w_use - 2))
        sliver[64 - penetration_px : 64, x0 : x0 + w_use] = nm[:penetration_px, :w_use]
    elif side == "left":
        h_use = min(56, nm.shape[0])
        y0 = max(4, (64 - h_use) // 2)
        sliver[y0 : y0 + h_use, 0:penetration_px] = nm[:h_use, -penetration_px:]
    else:  # right
        h_use = min(56, nm.shape[0])
        y0 = max(4, (64 - h_use) // 2)
        sliver[y0 : y0 + h_use, valid_w - penetration_px : valid_w] = nm[:h_use, :penetration_px]

    # Measure exact penetration depth on final H=64 mask
    if side == "top":
        actual_p = int(np.any(sliver > 16, axis=1).nonzero()[0].max() + 1) if (sliver > 16).any() else 0
    elif side == "bottom":
        actual_p = int(64 - np.any(sliver > 16, axis=1).nonzero()[0].min()) if (sliver > 16).any() else 0
    elif side == "left":
        actual_p = int(np.any(sliver > 16, axis=0).nonzero()[0].max() + 1) if (sliver > 16).any() else 0
    else:
        actual_p = int(valid_w - np.any(sliver > 16, axis=0).nonzero()[0].min()) if (sliver > 16).any() else 0
    return sliver, {
        "sliver_side": side,
        "requested_penetration_px": penetration_px,
        "actual_penetration_px": actual_p,
        "sliver_alpha_px": int((sliver > 16).sum()),
        "neighbor_text": neighbor_text,
    }


def apply_stressors_to_base(
    alpha_64_base: np.ndarray,
    stressors: list[str],
    severity: str,
    font_path: str,
    seed: int,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply 0 (clean), 1 (single), or 2-3 (combined) stressors to the exact same base glyph mask.

    Returns (bucketed_H64_PIL_RGB, provenance_meta) without mutating `alpha_64_base`.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    alpha = alpha_64_base.copy()

    # Default clean plain paper + crisp dark ink (high contrast, clean RGB)
    bg_rgb = (244, 240, 232)
    ink_rgb = (24, 24, 26)
    meta: dict[str, Any] = {
        "stressors": list(stressors),
        "severity": severity,
        "seed": seed,
        "is_unreadable_extreme": False,
        "details": {},
    }

    # 1. Geometry / Mask-stage stressors first
    if "rotation" in stressors:
        lo, hi = {"mild": (3.0, 5.0), "medium": (6.0, 8.0), "severe": (9.0, 10.0)}[severity]
        ang = rng.uniform(lo, hi) * rng.choice([-1.0, 1.0])
        alpha, r_meta = _apply_rotation_on_mask(alpha, ang)
        meta["details"]["rotation"] = r_meta

    if "thin_strokes" in stressors:
        red = {"mild": 0.15, "medium": 0.30, "severe": 0.45}[severity]
        alpha, t_meta = _apply_soft_thin(alpha, red)
        meta["details"]["thin_strokes"] = t_meta

    if "severe_erosion" in stressors:
        rad = {"mild": 1.0, "medium": 1.4, "severe": 2.0}[severity]
        alpha, e_meta = _apply_severe_erosion(alpha, rad)
        meta["details"]["severe_erosion"] = e_meta
        if e_meta["is_unreadable_extreme"]:
            meta["is_unreadable_extreme"] = True

    if "ink_bg_noise" in stressors:
        occ = {"mild": 0.12, "medium": 0.25, "severe": 0.40}[severity]
        alpha, n_meta = _apply_ink_bg_noise(alpha, occ, np_rng)
        meta["details"]["ink_bg_noise"] = n_meta

    # 2. Color & Contrast selection
    if "saturated_color" in stressors:
        cname = rng.choice(list(SATURATED_BGS.keys()))
        bg_rgb = SATURATED_BGS[cname]
        iname, ink_rgb = rng.choice(WARM_INKS)
        dy = abs(_rgb_luma(bg_rgb) - _rgb_luma(ink_rgb))
        meta["details"]["saturated_color"] = {
            "bg_family": cname,
            "bg_hex": f"#{bg_rgb[0]:02X}{bg_rgb[1]:02X}{bg_rgb[2]:02X}",
            "ink_name": iname,
            "ink_hex": f"#{ink_rgb[0]:02X}{ink_rgb[1]:02X}{ink_rgb[2]:02X}",
            "luma_diff": round(dy, 2),
            "contrast_regime": "near_isoluminant" if dy < 35.0 else "reasonable_luma",
        }

    if "low_contrast" in stressors:
        lo_c, hi_c = {"mild": (19.0, 24.0), "medium": (13.0, 18.0), "severe": (8.0, 12.0)}[severity]
        target_dy = rng.uniform(lo_c, hi_c)
        if "saturated_color" not in stressors:
            # Choose both polarities (dark-on-light & light-on-dark)
            dark_bg = rng.random() < 0.40
            if dark_bg:
                b0 = rng.randint(42, 85)
                bg_rgb = (b0, int(b0 * rng.uniform(0.92, 1.05)), int(b0 * rng.uniform(0.88, 1.04)))
                ink_rgb = tuple(int(np.clip(c + target_dy, 0, 255)) for c in bg_rgb)
                pol = "light_on_dark"
            else:
                b0 = rng.randint(190, 238)
                bg_rgb = (b0, int(b0 * rng.uniform(0.94, 1.02)), int(b0 * rng.uniform(0.90, 1.00)))
                ink_rgb = tuple(int(np.clip(c - target_dy, 0, 255)) for c in bg_rgb)
                pol = "dark_on_light"
        else:
            # Pull warm ink toward saturated bg to reach target_dy
            cur_dy = max(1.0, abs(_rgb_luma(bg_rgb) - _rgb_luma(ink_rgb)))
            frac = min(1.0, target_dy / cur_dy)
            ink_rgb = tuple(int(round(bg_rgb[k] + (ink_rgb[k] - bg_rgb[k]) * frac)) for k in range(3))
            pol = "saturated_low_contrast"
        meta["details"]["low_contrast"] = {
            "polarity": pol,
            "target_luma_diff": round(target_dy, 2),
            "actual_luma_diff": round(abs(_rgb_luma(bg_rgb) - _rgb_luma(ink_rgb)), 2),
        }

    # 3. Neighbor border sliver (2 or 3px)
    sliver_alpha = None
    if "border_sliver" in stressors:
        side = rng.choice(["top", "bottom", "left", "right"])
        pen = 2 if severity == "mild" else (3 if severity == "severe" else rng.choice([2, 3]))
        nb_txt = rng.choice(["おすすめ定食", "税込880円", "生ビール", "特製ラーメン", "本日限定"])
        sliver_alpha, sl_meta = _make_border_sliver(alpha.shape[1], side, pen, nb_txt, font_path, rng)
        meta["details"]["border_sliver"] = sl_meta

    # 4. Composite RGB
    strip = _composite_rgb(alpha, bg_rgb, ink_rgb, sliver_alpha=sliver_alpha, sliver_rgb=ink_rgb)

    # 5. Low-resolution source downsample (8/12/16px) + upsample blur
    if "low_res_upsample" in stressors:
        src_h = {"mild": 16, "medium": 12, "severe": 8}[severity]
        h0, w0 = strip.shape[:2]
        src_w = max(4, int(round(w0 * (src_h / 64.0))))
        im_s = Image.fromarray(strip, mode="RGB")
        im_dn = im_s.resize((src_w, src_h), Image.Resampling.BILINEAR)
        up_method = rng.choice(["bicubic", "bilinear"])
        up_res = Image.Resampling.BICUBIC if up_method == "bicubic" else Image.Resampling.BILINEAR
        im_up = im_dn.resize((w0, 64), up_res)
        defoc = round(rng.uniform(0.3, 0.7), 2) if rng.random() < 0.5 else 0.0
        if defoc > 0.0:
            im_up = im_up.filter(ImageFilter.GaussianBlur(radius=defoc))
        strip = np.asarray(im_up, dtype=np.uint8)
        meta["details"]["low_res_upsample"] = {
            "source_height_px": src_h,
            "source_width_px": src_w,
            "upsample_kernel": up_method,
            "extra_defocus_sigma": defoc,
        }

    # Measure final alpha retention & ink-bg luminance contrast
    valid_w = int(strip.shape[1])
    fg_m = alpha > 48
    bg_m = alpha < 16
    if int(fg_m.sum()) >= 8 and int(bg_m.sum()) >= 16:
        lm = _luma_img(strip.astype(np.float32))
        meas_c = abs(float(lm[fg_m].mean()) - float(lm[bg_m].mean()))
    else:
        meas_c = 0.0
        meta["is_unreadable_extreme"] = True
    meta["valid_width"] = valid_w
    meta["measured_luma_contrast"] = round(meas_c, 2)
    meta["retained_alpha_vs_base"] = round(
        float(alpha.astype(np.float32).sum()) / max(1.0, float(alpha_64_base.astype(np.float32).sum())), 3
    )

    # Right-edge pad to canonical bucket width
    bkt = choose_bucket(valid_w, SUPPORTED_BUCKETS)
    if valid_w < bkt:
        strip = np.pad(strip, ((0, 0), (0, bkt - valid_w), (0, 0)), mode="edge")
    meta["bucket"] = bkt
    return Image.fromarray(strip, mode="RGB"), meta
