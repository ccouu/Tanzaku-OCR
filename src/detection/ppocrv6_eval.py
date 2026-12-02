"""Official PP-OCRv6_small_det inference & runtime audit runner for locked val/test pages.

Runs inside the isolated `.venv-ppocrv6` environment using the shared generic
`PaddleOCRDetAdapter` from `src/detection/seg_teacher.py`.
Records exact resolved runtime config, resize/normalization policy, weight SHA-256 hashes,
official default arm (`box_type` untouched), separately labelled `poly` arm, and matched-1024 arm.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import paddle

from src.detection.seg_mask_postproc import measure_polygon_curvature
from src.detection.seg_teacher import PaddleOCRDetAdapter, classify_line_orientation


DEFAULT_INVENTORY_JSONL = ROOT / "data/processed/detection/stage2_seg_l1_v01/pages_inventory.jsonl"
DEFAULT_OUT_DIR = ROOT / "outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review"


def _round_poly(pts: Any, ndigits: int = 1) -> list[list[float]]:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return [[round(float(x), ndigits), round(float(y), ndigits)] for x, y in arr]


def inspect_only(device: str = "cpu") -> dict[str, Any]:
    ad = PaddleOCRDetAdapter(model_name="PP-OCRv6_small_det", use_official_defaults=True, device=device)
    ad._ensure_loaded()
    cfg = ad.inspect_runtime_config()
    cfg["paddle_version"] = paddle.__version__
    cfg["cuda_compiled"] = bool(paddle.device.is_compiled_with_cuda())
    cfg["license"] = "Apache-2.0 (official PaddlePaddle/PP-OCRv6_small_det)"
    return cfg


def run_ppocrv6_arms(
    *,
    inventory_jsonl: Path = DEFAULT_INVENTORY_JSONL,
    out_dir: Path = DEFAULT_OUT_DIR,
    device: str = "gpu:0",
) -> dict[str, Any]:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = [
        json.loads(l)
        for l in inventory_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    eval_pages = [p for p in pages if p["split"] in ("val", "test")]

    # Arm 1: Official released defaults untouched
    ad_default = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        box_type=None,
        device=device,
    )
    ad_default._ensure_loaded()
    default_cfg = ad_default.inspect_runtime_config()
    default_cfg["paddle_version"] = paddle.__version__
    default_cfg["cuda_compiled"] = bool(paddle.device.is_compiled_with_cuda())
    default_cfg["license"] = "Apache-2.0 (official PaddlePaddle/PP-OCRv6_small_det)"

    # Arm 2: Official released defaults + separately labelled `poly` extraction for curved comparison
    ad_poly = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        box_type="poly",
        device=device,
    )
    ad_poly._ensure_loaded()
    poly_cfg = ad_poly.inspect_runtime_config()

    # Arm 3: Official thresholds + matched max-side=1024 + `poly` extraction
    ad_1024 = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        use_official_defaults=True,
        limit_side_len=1024,
        limit_type="max",
        box_type="poly",
        device=device,
    )
    ad_1024._ensure_loaded()
    m1024_cfg = ad_1024.inspect_runtime_config()

    arms = [
        ("ppv6_official_default", ad_default, default_cfg),
        ("ppv6_official_poly", ad_poly, poly_cfg),
        ("ppv6_matched1024_poly", ad_1024, m1024_cfg),
    ]

    arm_stats: dict[str, dict[str, Any]] = {}
    per_page_results: dict[str, dict[str, Any]] = {
        p["page_id"]: {"page_id": p["page_id"], "split": p["split"], "provider": p["provider"], "arms": {}}
        for p in eval_pages
    }

    for arm_name, adapter, cfg in arms:
        print(f"[ppocrv6_eval] Running {arm_name} ({cfg['api_mode']}, device={device}) on {len(eval_pages)} pages...", flush=True)
        lats_ms: list[float] = []
        total_polys = 0
        gt4_polys = 0
        truly_curved = 0
        for idx, rec in enumerate(eval_pages):
            pid = rec["page_id"]
            img_abs = ROOT / rec["normalized_rel_path"]
            t0 = time.perf_counter()
            pred = adapter.predict_page(str(img_abs))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lats_ms.append(dt_ms)

            lines_out: list[dict[str, Any]] = []
            for poly, sc in zip(pred["raw_polygons"], pred["raw_scores"]):
                arr = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                cls_id, _ = classify_line_orientation(arr, v5_obb_hints=None)
                curv = measure_polygon_curvature(arr, orientation_flag=cls_id)
                total_polys += 1
                if len(arr) > 4:
                    gt4_polys += 1
                if curv["is_truly_curved"]:
                    truly_curved += 1
                lines_out.append(
                    {
                        "points": _round_poly(arr),
                        "class_id": int(cls_id),
                        "conf": round(float(sc), 4),
                        "vertex_count": int(len(arr)),
                        "is_truly_curved": bool(curv["is_truly_curved"]),
                        "curvature_ratio": float(curv["curvature_ratio"]),
                    }
                )
            per_page_results[pid]["arms"][arm_name] = {
                "latency_ms": round(dt_ms, 2),
                "lines": lines_out,
            }
            if (idx + 1) % 60 == 0 or (idx + 1) == len(eval_pages):
                print(f"[ppocrv6_eval] {arm_name}: {idx + 1}/{len(eval_pages)} (mean={np.mean(lats_ms):.1f}ms)", flush=True)

        arm_stats[arm_name] = {
            "api_mode": cfg["api_mode"],
            "box_type": cfg.get("post_op", {}).get("box_type"),
            "limit_side_len": cfg.get("predictor_limit_side_len"),
            "limit_type": cfg.get("predictor_limit_type"),
            "pages": len(eval_pages),
            "total_lines": total_polys,
            "mean_lines_per_page": round(total_polys / max(1, len(eval_pages)), 2),
            "multipoint_gt4_count": gt4_polys,
            "multipoint_gt4_rate": round(gt4_polys / max(1, total_polys), 4),
            "truly_curved_count": truly_curved,
            "truly_curved_rate": round(truly_curved / max(1, total_polys), 4),
            "mean_latency_ms": round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0,
            "p95_latency_ms": round(float(np.percentile(lats_ms, 95)), 2) if lats_ms else 0.0,
        }

    preds_path = out_dir / "ppocrv6_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for rec in eval_pages:
            f.write(json.dumps(per_page_results[rec["page_id"]], ensure_ascii=False) + "\n")

    audit = {
        "model_name": "PP-OCRv6_small_det",
        "license": "Apache-2.0",
        "device": device,
        "runtime_configs": {
            "ppv6_official_default": default_cfg,
            "ppv6_official_poly": poly_cfg,
            "ppv6_matched1024_poly": m1024_cfg,
        },
        "arm_summaries": arm_stats,
        "predictions_jsonl": str(preds_path.relative_to(ROOT).as_posix()),
    }
    (out_dir / "ppocrv6_runtime_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def main() -> int:
    p = argparse.ArgumentParser(description="Run official PP-OCRv6_small_det evaluation on locked val/test pages")
    p.add_argument("--inspect-only", action="store_true", help="Only download/inspect official runtime config & weight hashes")
    p.add_argument("--device", default="gpu:0", help="Paddle device (gpu:0 or cpu)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    if args.inspect_only:
        print(json.dumps(inspect_only(device=args.device), indent=2, ensure_ascii=False))
        return 0
    res = run_ppocrv6_arms(out_dir=args.out_dir, device=args.device)
    print(json.dumps(res["arm_summaries"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
