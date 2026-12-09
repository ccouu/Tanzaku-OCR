"""PP-OCRv6_small_det (`ppocrv6_small_poly960_v1`) magazine crop & shared VLM canvas builder.

Runs in isolated `.venv-ppocrv6` using shared `PaddleOCRDetAdapter`, `validate_polygon`,
`measure_polygon_curvature`, `rectify_curved_line_strip`, and `src.data.crop_canvas.pack_canvases`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from src.data.crop_canvas import pack_canvases
from src.detection.seg_polygons import measure_polygon_curvature, rectify_curved_line_strip, validate_polygon
from src.detection.seg_teacher import PaddleOCRDetAdapter


DEFAULT_PAGES_MANIFEST = ROOT / "data/processed/recognition/magazine_ppv6_20261124/magazine_pages_manifest.jsonl"
DEFAULT_OUT_ROOT = ROOT / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


def _touches_image_border(
    pts: np.ndarray,
    w_img: int,
    h_img: int,
    *,
    min_margin_px: float = 3.0,
    margin_frac: float = 0.003,
) -> bool:
    """Return True if raw polygon touches within max(min_margin_px, margin_frac * axis) of any image edge."""
    mx = max(float(min_margin_px), float(w_img) * float(margin_frac))
    my = max(float(min_margin_px), float(h_img) * float(margin_frac))
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    return (x0 <= mx) or (x1 >= float(w_img) - mx) or (y0 <= my) or (y1 >= float(h_img) - my)


def _is_ultra_thin_long_strip(
    short_side: float,
    long_side: float,
    *,
    max_short_px: float = 24.0,
    min_aspect_ls: float = 9.5,
) -> bool:
    """Return True for tiny, ultra-long strips (short_side < 24px AND long/short > 9.5) that pack too many tiny chars."""
    return (float(short_side) < float(max_short_px)) and ((float(long_side) / max(1.0, float(short_side))) > float(min_aspect_ls))


def _is_blurry_or_low_contrast(
    disp_im: Image.Image,
    *,
    min_gray_std: float = 10.0,
    min_lap_var: float = 12.0,
) -> bool:
    """Conservative deterministic gate rejecting flat/smudged crops before VLM labeling."""
    gray = np.asarray(disp_im.convert("L"), dtype=np.float32)
    if gray.size < 16:
        return True
    if float(gray.std()) < float(min_gray_std):
        return True
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var()) < float(min_lap_var)


def _orientation_by_fit_rect(pts: np.ndarray) -> tuple[int, str, float]:
    """Oriented bounding box (minAreaRect) aspect ratio orientation rule:
    OBB ratio (w/h) >= 1.3 -> horizontal (0); < 0.85 -> vertical (1); ambiguous near-square -> upright (0).
    Uses the OBB edge closer to the x-axis as width and its perpendicular edge as height so tilted
    vertical strips (e.g. 25-35 deg handheld photos) are not inflated by an axis-aligned bbox.
    """
    pts_f = np.asarray(pts, dtype=np.float32)
    if pts_f.ndim == 2 and pts_f.shape[0] >= 3:
        rect = cv2.minAreaRect(pts_f)
        box = cv2.boxPoints(rect)
        e1 = box[1] - box[0]
        e2 = box[2] - box[1]
        len1 = float(np.linalg.norm(e1))
        len2 = float(np.linalg.norm(e2))
        if len1 > 1e-3 and len2 > 1e-3:
            # Perpendicular edges: the edge with larger |dx|/len lies within 45 deg of horizontal.
            if abs(float(e1[0])) / len1 >= abs(float(e2[0])) / len2:
                bw, bh = max(1.0, len1), max(1.0, len2)
            else:
                bw, bh = max(1.0, len2), max(1.0, len1)
        else:
            x0, y0 = float(pts_f[:, 0].min()), float(pts_f[:, 1].min())
            x1, y1 = float(pts_f[:, 0].max()), float(pts_f[:, 1].max())
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    else:
        x0, y0 = float(pts_f[:, 0].min()), float(pts_f[:, 1].min())
        x1, y1 = float(pts_f[:, 0].max()), float(pts_f[:, 1].max())
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    ratio = bw / bh
    if ratio >= 1.3:
        return 0, "fit_rect_horizontal", round(ratio, 3)
    if ratio < 0.85:
        return 1, "fit_rect_vertical", round(ratio, 3)
    return 0, "ambiguous_near_square_upright_default", round(ratio, 3)


def _extract_upright_display_crop(
    rgb_np: np.ndarray, pts: np.ndarray, pad_frac: float = 0.10, *, include_source_grid: bool = False,
) -> tuple[Image.Image, np.ndarray | None]:
    """Extract upright native-resolution RGB display crop from ~12MP source without rotating vertical text sideways."""
    h_img, w_img = rgb_np.shape[:2]
    rect = cv2.minAreaRect(pts.astype(np.float32))
    (cx, cy), (rw, rh), angle = rect
    pad = max(3.0, min(rw, rh) * pad_frac)
    box = cv2.boxPoints(((cx, cy), (rw + 2.0 * pad, rh + 2.0 * pad), angle)).astype(np.float32)
    box[:, 0] = np.clip(box[:, 0], 0.0, float(w_img - 1))
    box[:, 1] = np.clip(box[:, 1], 0.0, float(h_img - 1))
    s = box.sum(axis=1)
    d = np.diff(box, axis=1).reshape(-1)
    tl, br = box[np.argmin(s)], box[np.argmax(s)]
    tr, bl = box[np.argmin(d)], box[np.argmax(d)]
    w_est = max(8, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    h_est = max(8, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    dst = np.array([[0, 0], [w_est - 1, 0], [w_est - 1, h_est - 1], [0, h_est - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    warped = cv2.warpPerspective(rgb_np, M, (w_est, h_est), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    grid = None
    if include_source_grid:
        from src.detection.neighbor_mask import perspective_source_grid
        grid = perspective_source_grid(M, (w_est, h_est), (w_est, h_est))
    return Image.fromarray(warped), grid


def build_ppv6_magazine_crops_and_canvases(
    *,
    pages_manifest: Path = DEFAULT_PAGES_MANIFEST,
    out_root: Path = DEFAULT_OUT_ROOT,
    device: str = "gpu:0",
    min_score: float = 0.80,
    min_short_px: int = 16,
    items_per_canvas: int = 25,
    only_replacements: bool = False,
    crop_id_tag: str = "ppv6",
    inspection_mode: bool = False,
    inspection_dbnet_cache: Path | None = None,
    inspection_settings: tuple[float, float] | None = None,
    pipeline_crop_parity: bool = False,
) -> dict[str, Any]:
    out_root = Path(out_root).resolve()
    disp_dir = out_root / "crops_display"
    ctc_dir = out_root / "crops_ctc"
    disp_dir.mkdir(parents=True, exist_ok=True)
    ctc_dir.mkdir(parents=True, exist_ok=True)

    pages = [json.loads(l) for l in pages_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if only_replacements:
        pages = [r for r in pages if r.get("is_replacement")]
    if inspection_dbnet_cache is not None and (not inspection_mode or len(pages) != 1):
        raise ValueError("DBNet previews require a single page in inspection mode.")
    if inspection_settings is not None and inspection_dbnet_cache is None:
        raise ValueError("DBNet settings require a saved inspection probability map.")
    compare_neighbors = inspection_dbnet_cache is not None

    # Selected profile: ppocrv6_small_poly960_v1 + anisotropic cross-axis multiline splitting
    adapter = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        box_type="poly",
        device=device,
        anisotropic_multiline_split=True,
    )
    if inspection_settings is None:
        adapter._ensure_loaded()
        runtime_cfg = adapter.inspect_runtime_config()

    crops: list[dict[str, Any]] = []
    skipped_low_score = 0
    skipped_invalid_or_tiny = 0
    skipped_ultra_thin_long = 0
    skipped_border_touch = 0
    skipped_blur_or_low_contrast = 0
    skipped_dup = 0
    anisotropic_splits_total = 0
    raw_det_total = 0
    lats_ms: list[float] = []

    for p_idx, rec in enumerate(pages):
        pid = rec["page_id"]
        img_abs = ROOT / rec["upright_png_rel"]
        t0 = time.perf_counter()
        if inspection_settings is None:
            pred = adapter.predict_page(str(img_abs))
            if inspection_dbnet_cache is not None:
                from src.detection.dbnet_inspection import save_dbnet_snapshot
                save_dbnet_snapshot(inspection_dbnet_cache, adapter, runtime_cfg, rec["upright_sha256"])
        else:
            from src.detection.dbnet_inspection import replay_dbnet_snapshot
            pred, runtime_cfg = replay_dbnet_snapshot(
                inspection_dbnet_cache, adapter, rec["upright_sha256"], *inspection_settings,
            )
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        anisotropic_splits_total += int(pred.get("anisotropic_splits", 0))

        with Image.open(img_abs) as im_pil:
            rgb_pil = im_pil.convert("RGB")
            rgb_np = np.asarray(rgb_pil)
        h_img, w_img = rgb_np.shape[:2]

        # Sort detections by score descending for deterministic dedup
        pairs = sorted(zip(pred["raw_polygons"], pred["raw_scores"]), key=lambda x: x[1], reverse=True)
        neighbor_polygons = []
        if compare_neighbors or pipeline_crop_parity:
            for raw_polygon, _ in pairs:
                valid, points, _ = validate_polygon(raw_polygon, w_img, h_img, min_area_px=64.0)
                if valid and points is not None:
                    neighbor_polygons.append((raw_polygon, points))
        raw_det_total += len(pairs)
        kept_bboxes: list[tuple[float, float, float, float]] = []
        line_idx = 0

        for poly_raw, sc in pairs:
            inspection_flags = []
            if float(sc) < min_score and not inspection_mode:
                skipped_low_score += 1
                continue
            if float(sc) < min_score:
                inspection_flags.append("low_score")
            ok, pts, _ = validate_polygon(poly_raw, w_img, h_img, min_area_px=64.0)
            if not ok or pts is None:
                skipped_invalid_or_tiny += 1
                continue
            rect = cv2.minAreaRect(pts.astype(np.float32))
            short_side = min(rect[1])
            long_side = max(rect[1])
            if short_side < min_short_px or long_side < 20.0:
                if not inspection_mode or short_side < 4.0 or long_side < 6.0:
                    skipped_invalid_or_tiny += 1
                    continue
                inspection_flags.append("tiny")
            if _is_ultra_thin_long_strip(short_side, long_side, max_short_px=24.0, min_aspect_ls=9.5):
                if not inspection_mode:
                    skipped_ultra_thin_long += 1
                    continue
                inspection_flags.append("ultra_thin_long")
            if _touches_image_border(pts, w_img, h_img, min_margin_px=3.0, margin_frac=0.003):
                if not inspection_mode:
                    skipped_border_touch += 1
                    continue
                inspection_flags.append("border_touch")
            bb = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
            if any(_bbox_iou(bb, kb) >= 0.75 for kb in kept_bboxes):
                skipped_dup += 1
                continue
            kept_bboxes.append(bb)

            ori_flag, ori_reason, aspect_wh = _orientation_by_fit_rect(pts)
            curv = measure_polygon_curvature(pts, orientation_flag=ori_flag)
            crop_id = f"{pid}__{crop_id_tag}_{line_idx:03d}"
            line_idx += 1

            # Upright native display crop + H64 CTC strip
            comparison = {}
            if pipeline_crop_parity:
                from src.data.overlap_mask import warp_pipeline_crop_pair

                neighbors = [polygon for raw, polygon in neighbor_polygons if raw is not poly_raw]
                disp_im, disp_masked, disp_info = warp_pipeline_crop_pair(
                    rgb_pil, pts, neighbors, ori_flag,
                    margin=1.06, target_height=None, rotate_vertical=False,
                )
                if _is_blurry_or_low_contrast(disp_im):
                    if not inspection_mode:
                        skipped_blur_or_low_contrast += 1
                        continue
                    inspection_flags.append("blur_or_low_contrast")
                disp_path = disp_dir / f"{crop_id}.png"
                disp_im.save(disp_path, format="PNG", compress_level=3)
                if disp_info.get("was_masked"):
                    variant = disp_path.with_name(f"{disp_path.stem}_neighbor.png")
                    disp_masked.save(variant, format="PNG", compress_level=3)
                    disp_info["asset"] = variant.relative_to(out_root).as_posix()
                comparison["display"] = disp_info

                ctc_im, ctc_masked, ctc_info = warp_pipeline_crop_pair(
                    rgb_pil, pts, neighbors, ori_flag,
                    margin=1.06, target_height=64, rotate_vertical=True,
                )
                ctc_path = ctc_dir / f"{crop_id}.png"
                ctc_im.save(ctc_path, format="PNG", compress_level=3)
                if ctc_info.get("was_masked"):
                    variant = ctc_path.with_name(f"{ctc_path.stem}_neighbor.png")
                    ctc_masked.save(variant, format="PNG", compress_level=3)
                    ctc_info["asset"] = variant.relative_to(out_root).as_posix()
                comparison["ctc"] = ctc_info
                rectify_method = "pipeline_obb106_perspective"
            else:
                if curv["is_truly_curved"] and ori_flag == 0:
                    display = rectify_curved_line_strip(
                        rgb_pil, pts, orientation_flag=0, target_h=max(64, int(round(short_side))),
                        include_source_grid=compare_neighbors,
                    )
                    disp_im, display_grid = display["strip"], display.get("source_grid")
                else:
                    disp_im, display_grid = _extract_upright_display_crop(
                        rgb_np, pts, include_source_grid=compare_neighbors,
                    )
                if _is_blurry_or_low_contrast(disp_im):
                    if not inspection_mode:
                        skipped_blur_or_low_contrast += 1
                        continue
                    inspection_flags.append("blur_or_low_contrast")
                disp_path = disp_dir / f"{crop_id}.png"
                disp_im.save(disp_path, format="PNG", compress_level=3)

                # Native H=64 recognition strip (vertical gets exactly ONE 90° CCW rotation!)
                ctc_res = rectify_curved_line_strip(
                    rgb_pil,
                    pts,
                    orientation_flag=ori_flag,
                    target_h=64,
                    force_obb=not bool(curv["is_truly_curved"]),
                    include_source_grid=compare_neighbors,
                )
                ctc_im = ctc_res["strip"]
                ctc_path = ctc_dir / f"{crop_id}.png"
                ctc_im.save(ctc_path, format="PNG", compress_level=3)
                rectify_method = ctc_res["method"]

                if compare_neighbors:
                    from src.detection.neighbor_mask import mask_neighbors
                    neighbors = [polygon for raw, polygon in neighbor_polygons if raw is not poly_raw]
                    for kind, image, grid, original in (
                        ("display", disp_im, display_grid, disp_path),
                        ("ctc", ctc_im, ctc_res["source_grid"], ctc_path),
                    ):
                        preview, info = mask_neighbors(image, grid, pts, neighbors, (w_img, h_img))
                        if info["masked_pixels"]:
                            variant = original.with_name(f"{original.stem}_neighbor.png")
                            preview.save(variant, format="PNG", compress_level=3)
                            info["asset"] = variant.relative_to(out_root).as_posix()
                        comparison[kind] = info

            crops.append(
                {
                    "crop_id": crop_id,
                    "source_menu": pid,
                    "source_page_id": pid,
                    "source_image": rec["upright_png_rel"],
                    "source_sha256": rec["upright_sha256"],
                    "original_sha256": rec["original_sha256"],
                    "split": rec["split"],
                    "group_id": rec["group_id"],
                    "domain_type": rec["domain_type"],
                    "detector_profile": "ppocrv6_small_poly960_v1",
                    "confidence": round(float(sc), 4),
                    "inspection_only": bool(inspection_mode),
                    "inspection_flags": inspection_flags,
                    "is_vertical": bool(ori_flag == 1),
                    "orientation_flag": int(ori_flag),
                    "orientation_reason": ori_reason,
                    "aspect_wh": aspect_wh,
                    "is_truly_curved": bool(curv["is_truly_curved"]),
                    "curvature_ratio": float(curv["curvature_ratio"]),
                    "rectify_method": rectify_method,
                    "raw_polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                    "display_crop": str(disp_path.relative_to(out_root).as_posix()),
                    "display_wh": [disp_im.width, disp_im.height],
                    "display_sha256": _sha256_file(disp_path),
                    "ctc_crop": str(ctc_path.relative_to(out_root).as_posix()),
                    "ctc_wh": [ctc_im.width, ctc_im.height],
                    "ctc_sha256": _sha256_file(ctc_path),
                    "needs_long_window_split": bool(ctc_im.width > 512),
                    "detector_class": "dish_vertical" if ori_flag == 1 else "dish_horizontal",
                    "obb_polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                    "provider": "ppocrv6_small_poly960_v1",
                    **({"neighbor_mask": comparison} if (compare_neighbors or pipeline_crop_parity) else {}),
                }
            )
        print(f"[ppv6_mag] {p_idx + 1}/{len(pages)} {pid} ({rec['split']}): kept={line_idx} lines", flush=True)

    # Save raw crop manifest
    crops_jsonl = out_root / "crops_manifest.jsonl"
    with crops_jsonl.open("w", encoding="utf-8") as f:
        for c in crops:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Pack upright canvases using shared `src.data.crop_canvas.pack_canvases`!
    canvas_manifest = pack_canvases(
        crops,
        out_root,
        items_per_canvas=items_per_canvas,
        separate_vertical=True,
        include_hints=False,
    )

    split_crop_counts = {"train": 0, "val": 0, "test": 0}
    hv_counts = {"horizontal": 0, "vertical": 0}
    long_count = 0
    curved_count = 0
    for c in crops:
        split_crop_counts[c["split"]] += 1
        hv_counts["vertical" if c["is_vertical"] else "horizontal"] += 1
        if c["needs_long_window_split"]:
            long_count += 1
        if c["is_truly_curved"]:
            curved_count += 1

    audit = {
        "detector_profile": "ppocrv6_small_poly960_v1",
        "runtime_config": runtime_cfg,
        **({"replayed_dbnet_map": inspection_settings is not None} if inspection_dbnet_cache else {}),
        "pages_processed": len(pages),
        "mean_det_latency_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
        "raw_detections_total": raw_det_total,
        "kept_crops_total": len(crops),
        "inspection_mode": bool(inspection_mode),
        "inspection_flagged_count": sum(bool(c.get("inspection_flags")) for c in crops),
        "inspection_tiny_count": sum("tiny" in c.get("inspection_flags", []) for c in crops),
        "inspection_long_thin_count": sum("ultra_thin_long" in c.get("inspection_flags", []) for c in crops),
        "inspection_low_score_count": sum("low_score" in c.get("inspection_flags", []) for c in crops),
        "skipped_low_score": skipped_low_score,
        "skipped_invalid_or_tiny": skipped_invalid_or_tiny,
        "skipped_ultra_thin_long": skipped_ultra_thin_long,
        "skipped_border_touch": skipped_border_touch,
        "skipped_blur_or_low_contrast": skipped_blur_or_low_contrast,
        "skipped_dup": skipped_dup,
        "anisotropic_splits_total": anisotropic_splits_total,
        "split_crop_counts": split_crop_counts,
        "hv_counts": hv_counts,
        "long_gt512_count": long_count,
        "truly_curved_count": curved_count,
        "canvases_packed": len(canvas_manifest.get("canvases", [])),
        "crops_manifest_jsonl": str(crops_jsonl.relative_to(ROOT).as_posix()),
    }
    (out_root / "ppv6_crop_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run PP-OCRv6_small_det poly960 on magazine pages and pack VLM canvases")
    p.add_argument("--pages-manifest", type=Path, default=DEFAULT_PAGES_MANIFEST)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--device", default="gpu:0")
    p.add_argument("--min-score", type=float, default=0.50)
    p.add_argument("--min-short-px", type=int, default=16)
    p.add_argument("--only-replacements", action="store_true")
    p.add_argument("--crop-id-tag", default="ppv6")
    p.add_argument("--inspection-mode", action="store_true",
                   help="Keep long/thin and low-score proposals as flagged inspection-only crops; not a training policy")
    p.add_argument("--inspection-dbnet-cache", type=Path)
    p.add_argument("--inspection-settings", nargs=2, type=float, metavar=("PIXEL_THRESHOLD", "BOX_EXPANSION"))
    p.add_argument("--pipeline-crop-parity", action="store_true",
                   help="Use production iOS 1.06x OBB perspective warp + neighbor_contour & ~self_contour head/tail fill")
    args = p.parse_args()
    res = build_ppv6_magazine_crops_and_canvases(
        pages_manifest=args.pages_manifest,
        out_root=args.out_root,
        device=args.device,
        min_score=args.min_score,
        min_short_px=args.min_short_px,
        only_replacements=args.only_replacements,
        crop_id_tag=args.crop_id_tag,
        inspection_mode=args.inspection_mode,
        inspection_dbnet_cache=args.inspection_dbnet_cache,
        inspection_settings=tuple(args.inspection_settings) if args.inspection_settings is not None else None,
        pipeline_crop_parity=args.pipeline_crop_parity,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "runtime_config"}, indent=2, ensure_ascii=False))
