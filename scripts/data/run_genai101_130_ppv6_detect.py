"""Run official PP-OCRv6_small_det (`ppocrv6_small_poly960_v1`) on all 30 original GenAI 101-130 menu photos.

Runs in isolated `.venv-ppocrv6` reusing shared `PaddleOCRDetAdapter`, `validate_polygon`,
`measure_polygon_curvature`, `rectify_curved_line_strip`, and `_orientation_by_fit_rect`.
Raw RGB only (no CLAHE); never uses GT orientation or GT text.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from src.data.ppocrv6_magazine_crops import (
    _bbox_iou,
    _extract_upright_display_crop,
    _orientation_by_fit_rect,
)
from src.detection.seg_mask_postproc import measure_polygon_curvature
from src.detection.seg_polygons import rectify_curved_line_strip, validate_polygon
from src.detection.seg_teacher import PaddleOCRDetAdapter

RAW_DIR = ROOT / "data/raw/gemini_banana_mobile_menus_50"
OUT_DIR = ROOT / "outputs/recognition/evaluation/genai101_130_ppv6_fullpage_20261125/ppv6_crops"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    disp_dir = OUT_DIR / "crops_display"
    ctc_dir = OUT_DIR / "crops_ctc"
    disp_dir.mkdir(parents=True, exist_ok=True)
    ctc_dir.mkdir(parents=True, exist_ok=True)

    adapter = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        box_type="poly",
        device="gpu:0",
    )
    adapter._ensure_loaded()
    runtime_cfg = adapter.inspect_runtime_config()

    pages_meta: list[dict[str, Any]] = []
    crops: list[dict[str, Any]] = []
    lats_ms: list[float] = []

    for mid in range(101, 131):
        fname = f"menu-{mid:03d}.jpg"
        img_abs = RAW_DIR / fname
        assert img_abs.is_file(), f"Missing original GenAI photo: {img_abs}"
        src_sha = _sha256_file(img_abs)

        t0 = time.perf_counter()
        pred = adapter.predict_page(str(img_abs))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        lats_ms.append(lat_ms)

        with Image.open(img_abs) as im_pil:
            rgb_pil = im_pil.convert("RGB")
            rgb_np = np.asarray(rgb_pil)
        h_img, w_img = rgb_np.shape[:2]

        pairs = sorted(zip(pred["raw_polygons"], pred["raw_scores"]), key=lambda x: x[1], reverse=True)
        kept_bboxes: list[tuple[float, float, float, float]] = []
        line_idx = 0
        for poly_raw, sc in pairs:
            if float(sc) < 0.45:
                continue
            ok, pts, _ = validate_polygon(poly_raw, w_img, h_img, min_area_px=48.0)
            if not ok or pts is None:
                continue
            rect = cv2.minAreaRect(pts.astype(np.float32))
            short_side, long_side = min(rect[1]), max(rect[1])
            if short_side < 10.0 or long_side < 14.0:
                continue
            bb = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
            if any(_bbox_iou(bb, kb) >= 0.75 for kb in kept_bboxes):
                continue
            kept_bboxes.append(bb)

            ori_flag, ori_reason, aspect_wh = _orientation_by_fit_rect(pts)
            curv = measure_polygon_curvature(pts, orientation_flag=ori_flag)
            crop_id = f"menu-{mid:03d}__ppv6_{line_idx:03d}"
            line_idx += 1

            if curv["is_truly_curved"] and ori_flag == 0:
                disp_im = rectify_curved_line_strip(rgb_pil, pts, orientation_flag=0, target_h=max(64, int(round(short_side))))["strip"]
            else:
                disp_im = _extract_upright_display_crop(rgb_np, pts, ori_flag, pad_frac=0.10)
            disp_path = disp_dir / f"{crop_id}.png"
            disp_im.save(disp_path, format="PNG", compress_level=3)

            ctc_res = rectify_curved_line_strip(rgb_pil, pts, orientation_flag=ori_flag, target_h=64)
            ctc_im = ctc_res["strip"]
            ctc_path = ctc_dir / f"{crop_id}.png"
            ctc_im.save(ctc_path, format="PNG", compress_level=3)

            crops.append({
                "crop_id": crop_id,
                "menu_id": mid,
                "source_image": fname,
                "source_sha256": src_sha,
                "confidence": round(float(sc), 4),
                "orientation_flag": int(ori_flag),
                "orientation_reason": ori_reason,
                "aspect_wh": aspect_wh,
                "is_truly_curved": bool(curv["is_truly_curved"]),
                "curvature_ratio": float(curv["curvature_ratio"]),
                "rectify_method": ctc_res["method"],
                "raw_polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                "display_crop": f"crops_display/{disp_path.name}",
                "ctc_crop": f"crops_ctc/{ctc_path.name}",
                "ctc_wh": [ctc_im.width, ctc_im.height],
            })

        pages_meta.append({
            "menu_id": mid,
            "source_image": fname,
            "source_rel": str(img_abs.relative_to(ROOT).as_posix()),
            "source_sha256": src_sha,
            "wh": [w_img, h_img],
            "raw_det_count": len(pairs),
            "kept_crop_count": line_idx,
            "det_latency_ms": round(lat_ms, 2),
        })
        print(f"[genai_ppv6] menu-{mid:03d}: raw={len(pairs)} kept={line_idx} ({lat_ms:.1f}ms)", flush=True)

    (OUT_DIR / "crops_manifest.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in crops) + "\n", encoding="utf-8"
    )
    audit = {
        "detector_profile": "ppocrv6_small_poly960_v1",
        "runtime_config": runtime_cfg,
        "pages_processed": len(pages_meta),
        "kept_crops_total": len(crops),
        "mean_det_latency_ms": round(float(np.mean(lats_ms)), 2),
        "pages": pages_meta,
    }
    (OUT_DIR / "ppv6_detect_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[genai_ppv6] DONE:", len(crops), "crops across 30 pages.", flush=True)


if __name__ == "__main__":
    main()
