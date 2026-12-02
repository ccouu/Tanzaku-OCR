"""Shared native-H64 mild photometric real-crop view augmentation (no height-letterboxing, no clipping).

Produces deterministic 1-clean + K-augmented H64 RGB views per source crop by applying mild
brightness/contrast/color/desaturation, <=3x3 Gaussian blur, and low sensor noise strictly
inside `0..valid_width`, then replicate right-padding to `bucket`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.recognition.manifest_schema import (
    SCHEMA_VERSION,
    SUPPORTED_BUCKETS,
    choose_bucket,
    make_manifest_record,
    write_manifest_records,
)


@dataclass(frozen=True)
class RealAugConfig:
    recipe_version: str = "real_photometric_h64_v1"
    target_height: int = 64
    buckets: tuple[int, ...] = SUPPORTED_BUCKETS
    brightness_range: tuple[float, float] = (0.86, 1.14)
    contrast_range: tuple[float, float] = (0.86, 1.16)
    color_range: tuple[float, float] = (0.75, 1.15)
    blur_prob: float = 0.30
    blur_radius_range: tuple[float, float] = (0.35, 0.85)  # strictly within 3x3 kernel
    noise_sigma_range: tuple[float, float] = (1.0, 5.5)
    base_seed: int = 20261122


def _derive_view_seed(record_id: str, view_idx: int, base_seed: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{record_id}:v{view_idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_mild_photometric_h64(
    valid_rgb: Image.Image,
    seed: int,
    cfg: RealAugConfig,
) -> Image.Image:
    """Apply mild photometric augmentation strictly on valid H64 content (no geometry/clipping)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    im = valid_rgb.convert("RGB")
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(*cfg.brightness_range))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(*cfg.contrast_range))
    im = ImageEnhance.Color(im).enhance(rng.uniform(*cfg.color_range))
    if rng.random() < cfg.blur_prob:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*cfg.blur_radius_range)))
    arr = np.asarray(im, dtype=np.float32)
    sigma = rng.uniform(*cfg.noise_sigma_range)
    arr = np.clip(arr + np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def pad_valid_h64_to_bucket(valid_rgb: Image.Image, bucket: int) -> Image.Image:
    """Replicate right-edge pad a (valid_w, 64) RGB strip to (bucket, 64)."""
    arr = np.asarray(valid_rgb.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    if h != 64:
        raise ValueError(f"Expected H=64 valid strip, got H={h}")
    if w > bucket:
        raise ValueError(f"valid_width={w} > bucket={bucket}")
    if w < bucket:
        arr = np.pad(arr, ((0, 0), (0, bucket - w), (0, 0)), mode="edge")
    return Image.fromarray(arr, mode="RGB")


_G_BASE_DIR: Path = Path(".")
_G_IMAGES_ROOT: Path = Path(".")
_G_OUT_DIR: Path = Path(".")
_G_REL_PREFIX: str = ""
_G_CFG: dict[str, Any] = {}


def _init_aug_worker(base_dir: str, images_root: str, out_dir: str, rel_prefix: str, cfg_dict: dict[str, Any]) -> None:
    global _G_BASE_DIR, _G_IMAGES_ROOT, _G_OUT_DIR, _G_REL_PREFIX, _G_CFG
    _G_BASE_DIR = Path(base_dir)
    _G_IMAGES_ROOT = Path(images_root)
    _G_OUT_DIR = Path(out_dir)
    _G_REL_PREFIX = rel_prefix
    _G_CFG = cfg_dict


def _materialize_one_view(task: tuple[dict[str, Any], int]) -> dict[str, Any]:
    rec, view_idx = task
    cfg = RealAugConfig(**_G_CFG)
    base_id = str(rec["record_id"])
    img_rel = str(rec["image_rel"])
    src_p = Path(img_rel) if Path(img_rel).is_absolute() else (_G_IMAGES_ROOT / img_rel)
    if not src_p.is_file():
        alt = _G_BASE_DIR / img_rel
        if alt.is_file():
            src_p = alt
    if not src_p.is_file():
        raise FileNotFoundError(f"Source real crop not found for {base_id}: {src_p}")

    valid_w = int(rec["valid_width"])
    bkt = int(rec.get("bucket") or choose_bucket(valid_w, cfg.buckets))

    if view_idx == 0:
        # Clean view: reuse source H64 bucketed image directly without redundant copy
        sha = rec.get("image_sha256") or _file_sha256(src_p)
        out_rec = dict(rec)
        out_rec["record_id"] = f"{base_id}__v00"
        out_rec["image_sha256"] = sha
        out_rec["physical_width"] = bkt
        out_rec["physical_height"] = 64
        out_rec["valid_width"] = valid_w
        out_rec["bucket"] = bkt
        out_rec["render_seed"] = 0
        out_rec["recipe_version"] = cfg.recipe_version
        return out_rec

    seed = _derive_view_seed(base_id, view_idx, cfg.base_seed)
    safe_h = hashlib.sha1(f"{base_id}:v{view_idx}".encode("utf-8")).hexdigest()[:14]
    fname = f"aug_{safe_h}_v{view_idx:02d}.png"
    out_p = _G_OUT_DIR / fname
    rel_p = f"{_G_REL_PREFIX}/{fname}".lstrip("/") if _G_REL_PREFIX else fname

    with Image.open(src_p) as im:
        im = im.convert("RGB")
        if im.height != 64:
            raise ValueError(f"Source real crop {src_p} must be H64, got {im.size}")
        valid_strip = im.crop((0, 0, valid_w, 64))

    aug_strip = apply_mild_photometric_h64(valid_strip, seed, cfg)
    aug_bkt = pad_valid_h64_to_bucket(aug_strip, bkt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.png")
    aug_bkt.save(tmp_p, format="PNG")
    sha = _file_sha256(tmp_p)
    tmp_p.replace(out_p)

    return make_manifest_record(
        record_id=f"{base_id}__v{view_idx:02d}",
        original_text=str(rec.get("original_text", "")),
        canonical_text=str(rec.get("canonical_text", "")),
        image_rel=rel_p,
        image_sha256=sha,
        native_width=rec.get("native_width", valid_w),
        native_height=rec.get("native_height", 64),
        physical_width=bkt,
        physical_height=64,
        valid_width=valid_w,
        bucket=bkt,
        orientation_flag=int(rec["orientation_flag"]),
        split=str(rec.get("split", "train")),
        source=str(rec.get("source", "real_view_augment")),
        parent_id=rec.get("parent_id"),
        provider=str(rec.get("provider", "generic")),
        stream=str(rec.get("stream", "real_train")),
        kl_mask=bool(rec.get("kl_mask", False)),
        is_negative=bool(rec.get("is_negative", False)),
        negative_verified=bool(rec.get("negative_verified", False)),
        negative_verification_source=rec.get("negative_verification_source"),
        render_seed=seed,
        font_name=None,
        recipe_version=cfg.recipe_version,
        width_adjustment={"applied": False},
    )


def materialize_real_views(
    records: list[dict[str, Any]],
    *,
    base_dir: Path,
    images_root: Path,
    out_images_dir: Path,
    rel_prefix: str,
    views_per_record: int = 3,
    target_total_count: int | None = None,
    config: RealAugConfig | None = None,
    workers: int = 1,
    manifest_out_path: Path | None = None,
    audit_out_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Materialize 1 clean (`v00`) + `(views_per_record - 1)` mild photometric views per source record."""
    if views_per_record < 1:
        raise ValueError(f"views_per_record must be >= 1, got {views_per_record}")
    cfg = config or RealAugConfig()
    out_images_dir = Path(out_images_dir)
    out_images_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[dict[str, Any], int]] = []
    if target_total_count is not None:
        # Balanced round-robin expansion with unique view indices (e.g. 36 real negs -> 3,000 varied views)
        n = len(records)
        if n == 0 and target_total_count > 0:
            raise ValueError("Cannot materialize views from empty records")
        for i in range(target_total_count):
            tasks.append((records[i % n], i // n))
    else:
        for r in records:
            for v in range(views_per_record):
                tasks.append((r, v))

    cfg_dict = asdict(cfg)
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_aug_worker,
            initargs=(str(base_dir), str(images_root), str(out_images_dir), rel_prefix, cfg_dict),
        ) as ex:
            out_records = list(ex.map(_materialize_one_view, tasks, chunksize=max(1, min(128, len(tasks) // workers))))
    else:
        _init_aug_worker(str(base_dir), str(images_root), str(out_images_dir), rel_prefix, cfg_dict)
        out_records = [_materialize_one_view(t) for t in tasks]

    manifest_sha = write_manifest_records(manifest_out_path, out_records) if manifest_out_path is not None else None
    audit = {
        "schema_version": SCHEMA_VERSION,
        "recipe_version": cfg.recipe_version,
        "source_unique_records": len(records),
        "views_per_record": views_per_record if target_total_count is None else None,
        "target_total_count": target_total_count,
        "total_materialized": len(out_records),
        "clean_views": sum(1 for _, v in tasks if v == 0),
        "augmented_views": sum(1 for _, v in tasks if v > 0),
        "manifest_sha256": manifest_sha,
    }
    if audit_out_path is not None:
        audit_out_path = Path(audit_out_path)
        audit_out_path.parent.mkdir(parents=True, exist_ok=True)
        audit_out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_records, audit
