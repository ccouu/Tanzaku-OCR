"""Unified configurable menu-line renderer with central CTC-width capacity enforcement and cache validation.

Reuses `menu_background_v58`, `renderer_v65`, and `renderer_v66` appearance/mask helpers without
hardcoding experiment paths, provider names, character inventories, or global mutable job IDs.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.recognition.manifest_schema import (
    SCHEMA_VERSION,
    SUPPORTED_BUCKETS,
    canonicalize_text,
    choose_bucket,
    ctc_min_frames,
    make_manifest_record,
    min_valid_width_for_ctc,
    model_output_frames,
    write_manifest_records,
)
from src.recognition.render.calligraphic_brush import (
    CALLIGRAPHIC_MODES,
    apply_menu_distractors_and_blur,
    composite_packed_neighbors_into_strip,
    render_calligraphic_mask,
)
from src.recognition.render.heavy_appearance import HEAVY_MODES, apply_heavy_appearance
from src.recognition.render.stressor_bench import _make_border_sliver, apply_stressors_to_base
from src.recognition.render.menu_background_v58 import BG_FAMILIES, BG_TIERS
from src.recognition.render.renderer_v65 import (
    WEAK_TRAIN_BRUSH_FONTS,
    _render_mask,
    check_font_covers,
    load_font_cmap,
)
from src.recognition.render.renderer_v66 import _apply_appearance_and_composite, _render_vertical_mask

RECIPE_VERSION = "unified_menu_v1"

_W_FONT_PATHS: list[str] = []
_W_FONT_CMAPS: dict[str, set[int]] = {}
_W_OUT_DIR: Path = Path(".")
_W_REL_PREFIX: str = ""
_W_CONFIG: dict[str, Any] = {}
_W_FONT_HASHES: dict[str, str] = {}


@dataclass(frozen=True)
class RendererConfig:
    recipe_version: str = RECIPE_VERSION
    buckets: tuple[int, ...] = SUPPORTED_BUCKETS
    width_stride: int = 4
    target_height: int = 64
    min_width: int = 16
    max_width: int = 512
    enforce_ctc_min_width: bool = True
    ctc_safety_frames: int = 1
    base_seed: int = 20261122
    weak_brush_fonts: tuple[str, ...] = tuple(sorted(WEAK_TRAIN_BRUSH_FONTS))
    bg_families: tuple[str, ...] = tuple(BG_FAMILIES)
    bg_tiers: tuple[str, ...] = tuple(BG_TIERS)
    reuse_cached: bool = True

    def __post_init__(self) -> None:
        if self.target_height != 64:
            raise ValueError(f"Unified renderer requires target_height=64 (menu_background_v58/renderer_v66 H64), got {self.target_height}")
        if self.max_width > 512 or self.max_width < 64:
            raise ValueError(f"max_width must be in 64..512, got {self.max_width}")
        if self.min_width < 16 or self.min_width > self.max_width:
            raise ValueError(f"min_width must be in 16..{self.max_width}, got {self.min_width}")
        if self.width_stride <= 0:
            raise ValueError(f"width_stride must be positive, got {self.width_stride}")
        if not self.buckets or max(self.buckets) > self.max_width:
            raise ValueError(f"buckets {self.buckets} must be non-empty and <= max_width ({self.max_width})")

    def config_hash(self) -> str:
        payload = asdict(self)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def derive_record_seed(record_id: str, base_seed: int = 20261122) -> int:
    """Deterministic 32-bit seed derived from arbitrary string `record_id` and `base_seed`."""
    h = hashlib.sha256(f"{base_seed}:{record_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_fonts(fonts_dir: Path) -> list[str]:
    return sorted(
        str(p)
        for p in Path(fonts_dir).iterdir()
        if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc")
    )


def scan_font_cmaps(font_paths: list[str], vocab_chars: list[str]) -> dict[str, set[int]]:
    """Verify actual glyph support for every font binary against `vocab_chars`."""
    return {fp: load_font_cmap(fp, vocab_chars) for fp in font_paths}


def _spec_cache_key(spec: dict[str, Any], cfg_hash: str, font_pool_hash: str, recipe_version: str) -> str:
    payload = {
        "recipe_version": recipe_version,
        "record_id": str(spec["record_id"]),
        "original_text": str(spec.get("original_text", spec.get("text", ""))),
        "orientation_flag": spec.get("orientation_flag", 1 if spec.get("is_vertical", False) else 0),
        "is_negative": bool(spec.get("is_negative", False)),
        "slot": spec.get("slot"),
        "appearance": spec.get("appearance"),
        "bg_family": spec.get("bg_family"),
        "bg_tier": spec.get("bg_tier"),
        "target_gh_bin": spec.get("target_gh_bin"),
        "font_override": spec.get("font_override"),
        "font_name": spec.get("font_name"),
        "render_seed": spec.get("render_seed", spec.get("seed")),
        "cfg_hash": cfg_hash,
        "font_pool_hash": font_pool_hash,
    }
    if spec.get("stressor_list"):
        payload["stressor_list"] = list(spec["stressor_list"])
        payload["stressor_severity"] = str(spec.get("stressor_severity", "medium"))
    if spec.get("blank_mode"):
        payload["blank_mode"] = str(spec["blank_mode"])
        if spec.get("border_sliver_px") is not None:
            payload["border_sliver_px"] = int(spec["border_sliver_px"])
    if spec.get("calligraphic_mode"):
        payload["calligraphic_mode"] = str(spec["calligraphic_mode"])
        payload["brush_bucket"] = str(spec.get("brush_bucket", "auto"))
    if spec.get("apply_menu_distractors") or spec.get("menu_distractors"):
        payload["apply_menu_distractors"] = True
    if spec.get("neighbor_texts"):
        payload["neighbor_texts"] = list(spec["neighbor_texts"])
    if spec.get("emit_aux_mask"):
        payload["emit_aux_mask"] = True
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _save_or_verify_cached_png(img: Image.Image, out_p: Path, expected_size: tuple[int, int], reuse_cached: bool) -> str:
    """Save PNG + trusted `.sha256` receipt, or verify existing cached PNG against its receipt (fail on corruption)."""
    receipt_p = out_p.with_suffix(out_p.suffix + ".sha256")
    if reuse_cached and out_p.is_file():
        if not receipt_p.is_file():
            raise ValueError(f"Cached image {out_p} missing trusted receipt {receipt_p}; refusing unverified reuse")
        with Image.open(out_p) as ex_im:
            if ex_im.size != expected_size:
                raise ValueError(f"Cached image {out_p} size mismatch: {ex_im.size} != {expected_size}")
        actual_sha = _file_sha256(out_p)
        expected_sha = receipt_p.read_text(encoding="utf-8").strip()
        if actual_sha != expected_sha:
            raise ValueError(f"Cached image {out_p} SHA-256 mismatch (corrupted cache): {actual_sha} != {expected_sha}")
        return actual_sha
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.png")
    img.save(tmp_p, format="PNG")
    sha = _file_sha256(tmp_p)
    tmp_p.replace(out_p)
    receipt_p.write_text(sha + "\n", encoding="utf-8")
    return sha


def _apply_random_texture(
    arr: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Synthesize diverse non-text surface textures (paper, wood, linen, slate, speckled, gradient)."""
    h, w = arr.shape[:2]
    tex = rng.choice(["paper_grain", "wood_grain", "linen_weave", "speckled_stone", "chalkboard_slate", "gradient_vignette"])
    out = arr.astype(np.float32)
    if tex == "paper_grain":
        fine = np_rng.normal(0.0, rng.uniform(3.0, 9.0), size=(h, w, 1)).astype(np.float32)
        coarse_h, coarse_w = max(2, h // 6), max(2, w // 6)
        coarse = np_rng.normal(0.0, rng.uniform(4.0, 11.0), size=(coarse_h, coarse_w, 1)).astype(np.float32)
        coarse_up = np.asarray(
            Image.fromarray(np.clip(coarse[:, :, 0] + 128.0, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )[:, :, None] - 128.0
        out += fine + coarse_up
    elif tex == "wood_grain":
        axis = rng.choice([0, 1])
        freq = rng.uniform(0.08, 0.25)
        phase = rng.uniform(0.0, 6.28)
        coords = np.arange(h if axis == 0 else w, dtype=np.float32)
        wave = np.sin(coords * freq + phase) * rng.uniform(6.0, 16.0)
        if axis == 0:
            out += wave[:, None, None]
        else:
            out += wave[None, :, None]
        out += np_rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
    elif tex == "linen_weave":
        step = rng.randint(3, 6)
        amp = rng.uniform(4.0, 10.0)
        y_grid = (np.arange(h) % step == 0).astype(np.float32)[:, None, None]
        x_grid = (np.arange(w) % step == 0).astype(np.float32)[None, :, None]
        out += (y_grid + x_grid - 0.5) * amp + np_rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
    elif tex == "speckled_stone":
        out += np_rng.normal(0.0, rng.uniform(4.0, 8.0), size=(h, w, 3)).astype(np.float32)
        sp = np_rng.random((h, w))
        out[sp < 0.015] -= rng.uniform(18.0, 42.0)
        out[sp > 0.985] += rng.uniform(14.0, 32.0)
    elif tex == "chalkboard_slate":
        base_dark = np.array([rng.randint(28, 65), rng.randint(32, 68), rng.randint(30, 64)], dtype=np.float32)
        out = np.broadcast_to(base_dark, (h, w, 3)).copy()
        out += np_rng.normal(0.0, rng.uniform(4.0, 10.0), size=(h, w, 3)).astype(np.float32)
    else:  # gradient_vignette
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        vig = -(xx * xx + yy * yy) * rng.uniform(8.0, 22.0)
        out += vig[:, :, None] + np_rng.normal(0.0, 3.5, size=(h, w, 3)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), tex


def _render_procedural_blank(
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    is_vertical: bool,
    target_height: int,
    buckets: tuple[int, ...],
    blank_mode: str = "default",
    border_sliver_px: int | None = None,
    font_path: str | None = None,
) -> tuple[Image.Image, int, int, int, int, dict[str, Any]]:
    if is_vertical:
        nat_w = rng.randint(36, 72)
        nat_h = rng.randint(96, 260)
    else:
        nat_w = rng.randint(96, 280)
        nat_h = rng.randint(36, 72)

    palettes = (
        (242, 236, 224),
        (248, 248, 245),
        (228, 214, 190),
        (42, 48, 44),
        (68, 48, 34),
        (165, 130, 92),
        (215, 222, 228),
        (235, 205, 110),
        (198, 178, 152),
        (92, 74, 58),
    )
    base = np.array(rng.choice(palettes), dtype=np.float32)
    base = np.clip(base + np_rng.uniform(-16, 16, size=(3,)).astype(np.float32), 15, 250)
    arr = np.broadcast_to(base, (nat_h, nat_w, 3)).copy()
    gx = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), nat_w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(-12, 12), rng.uniform(-12, 12), nat_h, dtype=np.float32)[:, None, None]
    arr = np.clip(arr + gx + gy + np_rng.normal(0.0, rng.uniform(1.5, 6.5), size=(nat_h, nat_w, 3)).astype(np.float32), 0, 255).astype(np.uint8)

    meta: dict[str, Any] = {"blank_mode": blank_mode, "texture_family": "basic_gradient", "border_intrusion_px": 0}
    if blank_mode in ("textured", "textured_border_ink_2_3px"):
        arr, tex_name = _apply_random_texture(arr, rng, np_rng)
        meta["texture_family"] = tex_name

    img = Image.fromarray(arr, mode="RGB")
    if blank_mode != "textured_border_ink_2_3px" and rng.random() < 0.35:
        dr = ImageDraw.Draw(img)
        lc = tuple(int(np.clip(c + rng.choice([-45, 45]), 10, 245)) for c in base)
        if is_vertical:
            x = rng.choice([rng.randint(2, 6), nat_w - rng.randint(3, 7)])
            dr.line([(x, 0), (x, nat_h)], fill=lc, width=rng.randint(1, 2))
        else:
            y = rng.choice([rng.randint(2, 6), nat_h - rng.randint(3, 7)])
            dr.line([(0, y), (nat_w, y)], fill=lc, width=rng.randint(1, 2))
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))

    if is_vertical:
        img = img.transpose(Image.Transpose.ROTATE_90)
    w, h = img.size
    valid_w = min(max(buckets), max(16, round(w * (float(target_height) / max(1, h)))))
    img = img.resize((valid_w, target_height), Image.Resampling.BICUBIC)
    arr_h64 = np.asarray(img, dtype=np.uint8).copy()

    # Explicit user override stream: ONLY 2-3 px cropped neighboring ink at one outer border
    if blank_mode == "textured_border_ink_2_3px":
        pen = int(border_sliver_px) if border_sliver_px is not None else rng.choice([2, 3])
        if pen not in (2, 3):
            raise ValueError(f"border_sliver_px must be strictly 2 or 3 for textured_border_ink_2_3px, got {pen}")
        if not font_path:
            raise ValueError("font_path is required for textured_border_ink_2_3px")
        side = rng.choice(["top", "bottom", "left", "right"])
        nb_txt = rng.choice(["おすすめ定食", "税込880円", "生ビール", "特製ラーメン", "本日限定", "焼き鳥"])
        sliver_alpha, sl_meta = _make_border_sliver(valid_w, side, pen, nb_txt, font_path, rng)
        # Strict interior-zero guarantee: zero out anything > pen px from the chosen outer border
        mask_allowed = np.zeros_like(sliver_alpha, dtype=bool)
        if side == "top":
            mask_allowed[:pen, :] = True
        elif side == "bottom":
            mask_allowed[target_height - pen :, :] = True
        elif side == "left":
            mask_allowed[:, :pen] = True
        else:
            mask_allowed[:, max(0, valid_w - pen) :] = True
        sliver_alpha = np.where(mask_allowed, sliver_alpha, 0).astype(np.uint8)
        assert int((sliver_alpha[~mask_allowed] > 0).sum()) == 0
        # Choose contrasting dark or light ink relative to border background
        mean_luma = float(arr_h64.mean())
        ink_rgb = np.array([rng.randint(15, 55)] * 3, dtype=np.float32) if mean_luma >= 115.0 else np.array([rng.randint(200, 242)] * 3, dtype=np.float32)
        a = (sliver_alpha.astype(np.float32) / 255.0)[:, :, None]
        arr_h64 = np.clip(arr_h64.astype(np.float32) * (1.0 - a) + ink_rgb[None, None, :] * a, 0, 255).astype(np.uint8)
        meta["border_intrusion_px"] = pen
        meta["border_side"] = side
        meta["border_sliver_meta"] = sl_meta
        meta["interior_ink_pixels"] = 0

    bkt = choose_bucket(valid_w, buckets)
    if valid_w < bkt:
        pad = np.repeat(arr_h64[:, -1:, :], bkt - valid_w, axis=1)
        arr_h64 = np.concatenate([arr_h64, pad], axis=1)
    return Image.fromarray(arr_h64, mode="RGB"), nat_w, nat_h, valid_w, bkt, meta


def _sample_target_gh(bin_name: str, rng: random.Random) -> int:
    if bin_name == "small":
        return rng.randint(28, 37)
    if bin_name == "medium":
        return rng.randint(38, 47)
    if bin_name == "large":
        return rng.randint(48, 56)
    return rng.randint(36, 54)


def _init_pool_worker(
    font_paths: list[str],
    font_cmaps: dict[str, set[int]],
    font_hashes: dict[str, str],
    out_dir: str,
    rel_prefix: str,
    cfg_dict: dict[str, Any],
) -> None:
    global _W_FONT_PATHS, _W_FONT_CMAPS, _W_FONT_HASHES, _W_OUT_DIR, _W_REL_PREFIX, _W_CONFIG
    _W_FONT_PATHS = font_paths
    _W_FONT_CMAPS = font_cmaps
    _W_FONT_HASHES = font_hashes
    _W_OUT_DIR = Path(out_dir)
    _W_REL_PREFIX = rel_prefix
    _W_CONFIG = cfg_dict


def _render_one_spec(spec: dict[str, Any]) -> dict[str, Any]:
    cfg = RendererConfig(**_W_CONFIG)
    cfg_hash = cfg.config_hash()

    rec_id = str(spec["record_id"])
    orig_text = str(spec.get("original_text", spec.get("text", "")))
    canon_text = canonicalize_text(orig_text)
    is_neg = bool(spec.get("is_negative", False))
    raw_ori = spec.get("orientation_flag", 1 if spec.get("is_vertical", False) else 0)
    if not isinstance(raw_ori, int) or isinstance(raw_ori, bool) or raw_ori not in (0, 1):
        raise ValueError(f"record_id={rec_id!r} has invalid orientation_flag={raw_ori!r} (must be exact int 0 or 1)")
    ori_flag = raw_ori
    font_pool_hash = hashlib.sha256(
        json.dumps(sorted(_W_FONT_HASHES.items()), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    seed_val = (
        int(spec["render_seed"])
        if spec.get("render_seed") is not None
        else (int(spec["seed"]) if spec.get("seed") is not None else derive_record_seed(rec_id, cfg.base_seed))
    )
    rng = random.Random(seed_val)
    np_rng = np.random.default_rng(seed_val)

    if is_neg:
        if canon_text != "":
            raise ValueError(f"Negative spec {rec_id!r} must have empty text, got {canon_text!r}")
        blank_mode = str(spec.get("blank_mode", "default"))
        border_px = int(spec["border_sliver_px"]) if spec.get("border_sliver_px") is not None else None
        neg_font = rng.choice(_W_FONT_PATHS) if (blank_mode == "textured_border_ink_2_3px" and _W_FONT_PATHS) else None
        cache_key = _spec_cache_key(spec, cfg_hash, "proc_blank", cfg.recipe_version)
        safe_id = hashlib.sha1(rec_id.encode("utf-8")).hexdigest()[:12]
        fname = f"neg_{safe_id}_{cache_key}.png"
        out_p = _W_OUT_DIR / fname
        rel_p = f"{_W_REL_PREFIX}/{fname}".lstrip("/") if _W_REL_PREFIX else fname

        img, nat_w, nat_h, valid_w, bkt, bmeta = _render_procedural_blank(
            rng,
            np_rng,
            is_vertical=(ori_flag == 1),
            target_height=cfg.target_height,
            buckets=cfg.buckets,
            blank_mode=blank_mode,
            border_sliver_px=border_px,
            font_path=neg_font,
        )
        sha = _save_or_verify_cached_png(img, out_p, (bkt, cfg.target_height), cfg.reuse_cached)
        default_ver_src = (
            "user_override_border_ink_2_3px_only"
            if blank_mode == "textured_border_ink_2_3px"
            else ("procedural_textured_blank" if blank_mode == "textured" else "procedural_text_free")
        )
        rec = make_manifest_record(
            record_id=rec_id,
            original_text="",
            canonical_text="",
            image_rel=rel_p,
            image_sha256=sha,
            native_width=nat_w,
            native_height=nat_h,
            physical_width=bkt,
            physical_height=cfg.target_height,
            valid_width=valid_w,
            bucket=bkt,
            orientation_flag=ori_flag,
            split=str(spec.get("split", "train")),
            source=str(spec.get("source", "unified_renderer")),
            parent_id=spec.get("parent_id"),
            provider=str(spec.get("provider", "generic")),
            stream=str(spec.get("stream", "proc_blank_negative")),
            kl_mask=False,
            is_negative=True,
            negative_verified=True,
            negative_verification_source=str(spec.get("negative_verification_source", default_ver_src)),
            render_seed=seed_val,
            font_name=Path(neg_font).name if neg_font else None,
            recipe_version=cfg.recipe_version,
            width_adjustment={"applied": False},
        )
        rec["blank_meta"] = bmeta
        return rec

    # Positive text record
    if not canon_text or not canon_text.strip():
        raise ValueError(f"Positive spec {rec_id!r} has empty or whitespace-only text={orig_text!r}")
    mctc = ctc_min_frames(canon_text)
    max_frames = model_output_frames(cfg.max_width, cfg.width_stride)
    if mctc > max_frames:
        raise ValueError(
            f"Positive spec {rec_id!r} requires {mctc} CTC frames > max_frames={max_frames} "
            f"(max_width={cfg.max_width}); split source text rather than inflating T"
        )

    eligible_fonts = [f for f in _W_FONT_PATHS if check_font_covers(f, orig_text, _W_FONT_CMAPS)]
    if not eligible_fonts:
        raise ValueError(f"No supporting font covers text={orig_text!r} for record_id={rec_id!r}")

    font_override = spec.get("font_override") or spec.get("font_name")
    if font_override:
        matches = [f for f in eligible_fonts if Path(f).name == font_override or f == font_override]
        if not matches:
            raise ValueError(f"Requested font {font_override!r} does not cover {orig_text!r} for record_id={rec_id!r}")
        font_path = matches[0]
    else:
        weak_set = set(cfg.weak_brush_fonts)
        if spec.get("slot") in ("short_1char", "short_2char", "price"):
            non_weak = [f for f in eligible_fonts if Path(f).name not in weak_set]
            if non_weak and rng.random() < 0.80:
                eligible_fonts = non_weak
        font_path = rng.choice(eligible_fonts)

    font_name = Path(font_path).name
    cache_key = _spec_cache_key(spec, cfg_hash, font_pool_hash, cfg.recipe_version)
    safe_id = hashlib.sha1(rec_id.encode("utf-8")).hexdigest()[:12]
    fname = f"pos_{safe_id}_{cache_key}.png"
    out_p = _W_OUT_DIR / fname
    rel_p = f"{_W_REL_PREFIX}/{fname}".lstrip("/") if _W_REL_PREFIX else fname

    appearance = str(spec.get("appearance") or rng.choice(["clean", "clean", "mild", "dilate", "erode"]))
    bg_family = str(spec.get("bg_family") or rng.choice(cfg.bg_families))
    bg_tier = str(spec.get("bg_tier") or rng.choice(cfg.bg_tiers))
    target_gh = _sample_target_gh(str(spec.get("target_gh_bin", "replay")), rng)

    calli_mode = spec.get("calligraphic_mode")
    brush_bucket = str(spec.get("brush_bucket", "auto"))
    if calli_mode is not None and str(calli_mode) not in CALLIGRAPHIC_MODES:
        raise ValueError(f"Unsupported calligraphic_mode={calli_mode!r}; expected one of {CALLIGRAPHIC_MODES}")

    if calli_mode:
        mask_arr = render_calligraphic_mask(
            orig_text,
            font_path=font_path,
            mode=str(calli_mode),
            brush_bucket=brush_bucket,
            is_vertical=(ori_flag == 1),
            seed=seed_val,
        )
        if ori_flag == 1:
            rot_mask = np.asarray(Image.fromarray(mask_arr).transpose(Image.Transpose.ROTATE_90))
            rh, rw = rot_mask.shape
            nat_w, nat_h = int(mask_arr.shape[1]), int(mask_arr.shape[0])
            target_h = min(56, max(28, target_gh))
            scale = min(target_h / float(max(1, rh)), 488.0 / float(max(1, rw)))
            scaled_w = max(4, int(round(rw * scale)))
            scaled_h = max(4, min(58, int(round(rh * scale))))
            alpha_im = Image.fromarray(rot_mask).resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
            y_off = max(2, min(cfg.target_height - scaled_h - 2, (cfg.target_height - scaled_h) // 2 + rng.randint(-2, 2)))
        else:
            mh, mw = mask_arr.shape
            nat_w, nat_h = int(mw), int(mh)
            scale = min(target_gh / float(max(1, mh)), 488.0 / float(max(1, mw)))
            scaled_w = max(4, int(round(mw * scale)))
            scaled_h = max(4, min(58, int(round(mh * scale))))
            alpha_im = Image.fromarray(mask_arr).resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
            y_off = max(2, min(cfg.target_height - scaled_h - 2, (cfg.target_height - scaled_h) // 2 + rng.randint(-3, 3)))
    elif ori_flag == 1:
        step = min(46, max(28, int(round(460.0 / max(1, len(orig_text))))))
        mask_arr = _render_vertical_mask(orig_text, font_path, step, _W_FONT_CMAPS[font_path])
        if appearance == "dilate":
            mask_arr = np.asarray(Image.fromarray(mask_arr).filter(ImageFilter.MaxFilter(3)))
        elif appearance == "erode" and min(mask_arr.shape) >= 28:
            eroded = np.asarray(Image.fromarray(mask_arr).filter(ImageFilter.MinFilter(3)))
            if int((eroded > 128).sum()) >= 16:
                mask_arr = eroded
        rot_mask = np.asarray(Image.fromarray(mask_arr).transpose(Image.Transpose.ROTATE_90))
        rh, rw = rot_mask.shape
        nat_w, nat_h = int(mask_arr.shape[1]), int(mask_arr.shape[0])
        target_h = min(56, max(28, target_gh))
        scale = min(target_h / float(max(1, rh)), 488.0 / float(max(1, rw)))
        scaled_w = max(4, int(round(rw * scale)))
        scaled_h = max(4, min(58, int(round(rh * scale))))
        alpha_im = Image.fromarray(rot_mask).resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
        y_off = max(2, min(cfg.target_height - scaled_h - 2, (cfg.target_height - scaled_h) // 2 + rng.randint(-2, 2)))
    else:
        font_size = rng.randint(28, 48)
        mask_arr = _render_mask(orig_text, font_path, font_size)
        if appearance == "dilate":
            mask_arr = np.asarray(Image.fromarray(mask_arr).filter(ImageFilter.MaxFilter(3)))
        elif appearance == "erode" and font_size >= 26:
            eroded = np.asarray(Image.fromarray(mask_arr).filter(ImageFilter.MinFilter(3)))
            if int((eroded > 128).sum()) >= 16:
                mask_arr = eroded
        mh, mw = mask_arr.shape
        nat_w, nat_h = int(mw), int(mh)
        scale = min(target_gh / float(max(1, mh)), 488.0 / float(max(1, mw)))
        scaled_w = max(4, int(round(mw * scale)))
        scaled_h = max(4, min(58, int(round(mh * scale))))
        alpha_im = Image.fromarray(mask_arr).resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
        y_off = max(2, min(cfg.target_height - scaled_h - 2, (cfg.target_height - scaled_h) // 2 + rng.randint(-3, 3)))

    alpha_64 = np.zeros((cfg.target_height, scaled_w), dtype=np.uint8)
    alpha_64[y_off : y_off + scaled_h, :] = np.asarray(alpha_im)
    if int((alpha_64 > 64).sum()) < 8 and int(alpha_64.max()) > 0:
        alpha_64 = np.clip(alpha_64.astype(np.float32) * (220.0 / float(alpha_64.max())), 0, 255).astype(np.uint8)

    left_margin = rng.randint(4, 12)
    right_margin = rng.randint(4, 12)
    natural_valid_w = min(cfg.max_width, max(cfg.min_width, scaled_w + left_margin + right_margin))

    # Central CTC-width capacity enforcement (fixes narrow/repeated punctuation & numeral defect!)
    width_adj: dict[str, Any] = {"applied": False, "natural_valid_width": natural_valid_w}
    valid_w = natural_valid_w
    if cfg.enforce_ctc_min_width:
        req_min_w = min_valid_width_for_ctc(
            canon_text,
            width_stride=cfg.width_stride,
            min_width=cfg.min_width,
            max_width=cfg.max_width,
            safety_frames=cfg.ctc_safety_frames,
        )
        if valid_w < req_min_w:
            valid_w = req_min_w
            extra_pad = valid_w - (scaled_w + left_margin + right_margin)
            if extra_pad > 0:
                left_margin += extra_pad // 2
            width_adj = {
                "applied": True,
                "natural_valid_width": natural_valid_w,
                "adjusted_valid_width": valid_w,
                "min_ctc_frames": mctc,
                "reason": "ctc_min_frames_capacity",
            }

    bkt = choose_bucket(valid_w, cfg.buckets)
    if scaled_w + left_margin > valid_w:
        left_margin = max(0, valid_w - scaled_w)

    # Composite using shared stressor_bench (opt-in) or renderer_v66 + optional heavy appearance
    stressor_list = spec.get("stressor_list")
    if stressor_list:
        alpha_full = np.zeros((cfg.target_height, valid_w), dtype=np.uint8)
        end_x = min(valid_w, left_margin + scaled_w)
        alpha_full[:, left_margin:end_x] = alpha_64[:, : end_x - left_margin]
        stressor_severity = str(spec.get("stressor_severity", "medium"))
        rgb_im, st_meta = apply_stressors_to_base(
            alpha_full,
            list(stressor_list),
            stressor_severity,
            font_path,
            seed_val,
        )
        valid_w = int(st_meta["valid_width"])
        bkt = int(st_meta["bucket"])
        sha = _save_or_verify_cached_png(rgb_im, out_p, (bkt, cfg.target_height), cfg.reuse_cached)
    else:
        is_thin = scaled_h < 38
        is_heavy = appearance in HEAVY_MODES
        base_appearance = "clean" if is_heavy else appearance
        strip, _, _, _, _, _ = _apply_appearance_and_composite(
            alpha_64,
            scaled_w,
            left_margin,
            valid_w,
            base_appearance,
            bg_family,
            bg_tier,
            is_thin,
            rng,
            np_rng,
        )
        emit_aux = bool(spec.get("emit_aux_mask", False))
        nb_texts = [str(t) for t in (spec.get("neighbor_texts") or []) if str(t).strip()]
        want_distractors = bool(spec.get("apply_menu_distractors") or spec.get("menu_distractors"))

        alpha_full = None
        if is_heavy or nb_texts or emit_aux:
            alpha_full = np.zeros((cfg.target_height, valid_w), dtype=np.uint8)
            end_x = min(valid_w, left_margin + scaled_w)
            alpha_full[:, left_margin:end_x] = alpha_64[:, : end_x - left_margin]
        if is_heavy:
            strip, _ = apply_heavy_appearance(strip, alpha_full, appearance, rng, np_rng)

        nb_mask = np.zeros((cfg.target_height, valid_w), dtype=np.uint8)
        if nb_texts:
            nb_alphas: list[np.ndarray] = []
            for nb_i, nb_txt in enumerate(nb_texts[:2]):
                nb_mode = str(calli_mode) if calli_mode else ("approach_a" if ((seed_val + nb_i) % 2 == 0) else "approach_b")
                nb_raw = render_calligraphic_mask(
                    nb_txt,
                    font_path=font_path,
                    mode=nb_mode,
                    brush_bucket=brush_bucket if brush_bucket != "auto" else rng.choice(["medium", "thick", "extra_thick"]),
                    is_vertical=(ori_flag == 1),
                    seed=seed_val + 997 * (nb_i + 1),
                )
                if ori_flag == 1:
                    nb_raw = np.asarray(Image.fromarray(nb_raw).transpose(Image.Transpose.ROTATE_90))
                nh, nw = nb_raw.shape
                n_sc = min(50.0 / float(max(1, nh)), 420.0 / float(max(1, nw)))
                nb_im = Image.fromarray(nb_raw).resize((max(8, int(round(nw * n_sc))), max(8, int(round(nh * n_sc)))), Image.Resampling.BICUBIC)
                nb_alphas.append(np.asarray(nb_im, dtype=np.uint8))
            strip, nb_mask = composite_packed_neighbors_into_strip(strip, alpha_full, nb_alphas, rng=np_rng)

        dist_mask = np.zeros((cfg.target_height, valid_w), dtype=np.uint8)
        if want_distractors:
            if emit_aux:
                strip, dist_mask = apply_menu_distractors_and_blur(
                    strip, is_vertical=(ori_flag == 1), rng=np_rng, return_distractor_mask=True
                )
            else:
                strip = apply_menu_distractors_and_blur(strip, is_vertical=(ori_flag == 1), rng=np_rng)

        if valid_w < bkt:
            strip = np.pad(strip, ((0, 0), (0, bkt - valid_w), (0, 0)), mode="edge")
        rgb_im = Image.fromarray(strip, mode="RGB")
        sha = _save_or_verify_cached_png(rgb_im, out_p, (bkt, cfg.target_height), cfg.reuse_cached)

        aux_mask_rel = None
        if emit_aux and alpha_full is not None:
            aux_m = np.zeros((cfg.target_height, bkt), dtype=np.uint8)
            aux_m[:, :valid_w][(nb_mask >= 35) | (dist_mask >= 35)] = 2
            aux_m[:, :valid_w][alpha_full >= 40] = 1
            aux_name = f"{rec_id}_auxmask.png"
            aux_p = out_p.parent / aux_name
            Image.fromarray(aux_m, mode="L").save(aux_p)
            rel_dir = Path(rel_p).parent.as_posix()
            aux_mask_rel = f"{rel_dir}/{aux_name}" if rel_dir and rel_dir != "." else aux_name
    rec = make_manifest_record(
        record_id=rec_id,
        original_text=orig_text,
        canonical_text=canon_text,
        image_rel=rel_p,
        image_sha256=sha,
        native_width=nat_w,
        native_height=nat_h,
        physical_width=bkt,
        physical_height=cfg.target_height,
        valid_width=valid_w,
        bucket=bkt,
        orientation_flag=ori_flag,
        split=str(spec.get("split", "train")),
        source=str(spec.get("source", "unified_renderer")),
        parent_id=spec.get("parent_id"),
        provider=str(spec.get("provider", "generic")),
        stream=str(spec.get("stream", "synth_positive")),
        kl_mask=bool(spec.get("kl_mask", False)),
        is_negative=False,
        negative_verified=False,
        negative_verification_source=None,
        render_seed=seed_val,
        font_name=font_name,
        recipe_version=cfg.recipe_version,
        width_adjustment=width_adj,
    )
    if not stressor_list and aux_mask_rel is not None:
        rec["aux_mask_rel"] = aux_mask_rel
    return rec


def render_specs(
    specs: list[dict[str, Any]],
    *,
    fonts_dir: Path,
    out_images_dir: Path,
    rel_prefix: str = "",
    vocab_chars: list[str] | None = None,
    config: RendererConfig | None = None,
    workers: int = 1,
    manifest_out_path: Path | None = None,
    audit_out_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically render positive + procedural-blank specs in serial or parallel and emit audit."""
    cfg = config or RendererConfig()
    out_images_dir = Path(out_images_dir)
    out_images_dir.mkdir(parents=True, exist_ok=True)

    font_paths = discover_fonts(Path(fonts_dir))
    if not font_paths and any(not bool(s.get("is_negative", False)) for s in specs):
        raise ValueError(f"No font files found in {fonts_dir}")

    if vocab_chars is None:
        chars_set: set[str] = set()
        for s in specs:
            if not bool(s.get("is_negative", False)):
                chars_set.update(str(s.get("original_text", s.get("text", ""))))
        vocab_chars = sorted(chars_set)

    font_cmaps = scan_font_cmaps(font_paths, vocab_chars)
    font_hashes = {fp: _file_sha256(Path(fp))[:12] for fp in font_paths}
    cfg_dict = asdict(cfg)

    if workers > 1 and len(specs) > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pool_worker,
            initargs=(font_paths, font_cmaps, font_hashes, str(out_images_dir), rel_prefix, cfg_dict),
        ) as ex:
            rendered = list(ex.map(_render_one_spec, specs, chunksize=max(1, min(64, len(specs) // workers))))
    else:
        _init_pool_worker(font_paths, font_cmaps, font_hashes, str(out_images_dir), rel_prefix, cfg_dict)
        rendered = [_render_one_spec(s) for s in specs]

    char_counts: Counter[str] = Counter()
    stream_counts: Counter[str] = Counter()
    ori_counts: Counter[str] = Counter()
    width_adjusted = 0
    neg_count = 0
    for r in rendered:
        stream_counts[str(r["stream"])] += 1
        ori_counts[str(r["orientation_flag"])] += 1
        if r["is_negative"]:
            neg_count += 1
        else:
            char_counts.update(r["canonical_text"])
        if isinstance(r.get("width_adjustment"), dict) and r["width_adjustment"].get("applied"):
            width_adjusted += 1

    manifest_sha = write_manifest_records(manifest_out_path, rendered) if manifest_out_path is not None else None
    audit = {
        "schema_version": SCHEMA_VERSION,
        "recipe_version": cfg.recipe_version,
        "config_hash": cfg.config_hash(),
        "total_rendered": len(rendered),
        "positive_count": len(rendered) - neg_count,
        "negative_count": neg_count,
        "negative_fraction": round(neg_count / max(1, len(rendered)), 6),
        "width_adjusted_count": width_adjusted,
        "stream_counts": dict(stream_counts),
        "orientation_counts": dict(ori_counts),
        "unique_chars_rendered": len(char_counts),
        "char_occurrence_counts": dict(sorted(char_counts.items())),
        "manifest_sha256": manifest_sha,
    }
    if audit_out_path is not None:
        audit_out_path = Path(audit_out_path)
        audit_out_path.parent.mkdir(parents=True, exist_ok=True)
        audit_out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rendered, audit
