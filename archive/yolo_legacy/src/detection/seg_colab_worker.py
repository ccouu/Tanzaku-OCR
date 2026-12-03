"""Remote Colab A100 worker for Stage 2 curved-text YOLO11n-seg (`stage2_seg_l1_v01`).

Invoked by the shared `src.recognition.colab_runner --config` controller.
Uses two strictly isolated Python 3.12 virtualenvs on Colab to prevent CUDA/NCCL
shared-library collisions between PyTorch (`stage2_seg_venv_yolo`) and PaddlePaddle
(`stage2_seg_venv_paddle`).
Top-level imports stay stdlib-only so isolated `--help` bundle preflight passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _get_uv_and_py312() -> tuple[str, str]:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv_bin = shutil.which("uv") or "uv"
    py312 = "/usr/bin/python3.12" if Path("/usr/bin/python3.12").exists() else sys.executable
    return uv_bin, py312


def _ensure_yolo_venv(venv_dir: Path, root: Path) -> Path:
    """Isolated PyTorch CUDA + Ultralytics venv (ZERO PaddlePaddle -> zero NCCL conflict)."""
    py_bin = venv_dir / "bin" / "python"
    marker = venv_dir / ".yolo_venv_ok"
    if py_bin.is_file() and marker.is_file():
        return py_bin
    uv_bin, py312 = _get_uv_and_py312()
    if not py_bin.is_file():
        print(f"[seg_worker] Creating isolated YOLO venv at {venv_dir}", flush=True)
        subprocess.run([uv_bin, "venv", "--python", py312, str(venv_dir)], check=True)

    print("[seg_worker] Installing PyTorch CUDA + Ultralytics + OpenCV + Shapely...", flush=True)
    subprocess.run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(py_bin),
            "torch",
            "torchvision",
            "ultralytics>=8.3.0",
            "opencv-python-headless",
            "pillow",
            "numpy<2.3",
            "scipy",
            "shapely",
        ],
        check=True,
    )
    # Immediate CUDA + Ultralytics sanity check
    subprocess.run(
        [
            str(py_bin),
            "-c",
            "import torch, ultralytics, cv2; assert torch.cuda.is_available(), 'CUDA unavailable in yolo venv'; "
            "print('YOLO_VENV_OK', torch.__version__, torch.cuda.get_device_name(0))",
        ],
        check=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    freeze = subprocess.run([uv_bin, "pip", "freeze", "--python", str(py_bin)], check=True, capture_output=True, text=True)
    (root / "toolchain_lock_yolo.txt").write_text(freeze.stdout, encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")
    return py_bin


def _ensure_paddle_venv(venv_dir: Path, root: Path) -> Path:
    """Isolated PaddlePaddle + PaddleOCR v3 venv (ZERO PyTorch -> zero NCCL conflict)."""
    py_bin = venv_dir / "bin" / "python"
    marker = venv_dir / ".paddle_venv_ok"
    if py_bin.is_file() and marker.is_file():
        return py_bin
    uv_bin, py312 = _get_uv_and_py312()
    if not py_bin.is_file():
        print(f"[seg_worker] Creating isolated Paddle venv at {venv_dir}", flush=True)
        subprocess.run([uv_bin, "venv", "--python", py312, str(venv_dir)], check=True)

    print("[seg_worker] Installing PaddlePaddle + PaddleOCR v3...", flush=True)
    paddle_installed = False
    for idx_url in (
        "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
        "https://www.paddlepaddle.org.cn/packages/stable/cu123/",
        "https://www.paddlepaddle.org.cn/packages/stable/cu118/",
    ):
        cp = subprocess.run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(py_bin),
                "--index-strategy",
                "unsafe-best-match",
                "--extra-index-url",
                idx_url,
                "paddlepaddle-gpu",
                "paddleocr>=3.0.0",
                "opencv-python-headless",
                "pillow",
                "numpy<2.3",
            ],
            check=False,
        )
        if cp.returncode == 0:
            paddle_installed = True
            print(f"[seg_worker] Installed paddlepaddle-gpu from {idx_url}", flush=True)
            break
    if not paddle_installed:
        print("[seg_worker] Falling back to CPU paddlepaddle + paddleocr>=3.0.0", flush=True)
        subprocess.run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(py_bin),
                "paddlepaddle",
                "paddleocr>=3.0.0",
                "opencv-python-headless",
                "pillow",
                "numpy<2.3",
            ],
            check=True,
        )
    subprocess.run(
        [
            str(py_bin),
            "-c",
            "import paddle; from paddleocr import TextDetection; "
            "print('PADDLE_VENV_OK', paddle.__version__, 'gpu=', paddle.device.is_compiled_with_cuda())",
        ],
        check=True,
        env={**os.environ, "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"},
    )
    freeze = subprocess.run([uv_bin, "pip", "freeze", "--python", str(py_bin)], check=True, capture_output=True, text=True)
    (root / "toolchain_lock_paddle.txt").write_text(freeze.stdout, encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")
    return py_bin


def _resolve_img(root: Path, rec: dict[str, Any]) -> Path:
    pid = rec["page_id"]
    for ext in (".jpg", ".png", ".jpeg", ".webp"):
        p = root / "images" / f"{pid}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing staged image for page_id={pid} under {root / 'images'}")


def _run_phase_v5_obb(args: argparse.Namespace) -> int:
    os.environ["MPLBACKEND"] = "Agg"
    import cv2
    import numpy as np
    from ultralytics import YOLO

    root = Path(args.work_root).resolve()
    pages = [json.loads(ln) for ln in (root / "payload/pages_inventory.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v5_model = YOLO(str(root / "payload/source_ckpt.pt"))
    print(f"[seg_worker:v5-obb] Running frozen V5 OBB cross-check on {len(pages)} pages...", flush=True)
    v5_by_page: dict[str, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(pages):
        img_bgr = cv2.imread(str(_resolve_img(root, rec)))
        if img_bgr is None:
            raise RuntimeError(f"Failed to decode image for {rec['page_id']}")
        res = v5_model.predict(source=img_bgr, imgsz=1024, conf=0.25, iou=0.45, verbose=False)
        out: list[dict[str, Any]] = []
        if res and getattr(res[0], "obb", None) is not None and res[0].obb is not None and len(res[0].obb) > 0:
            r = res[0]
            for poly, cls_id, cf in zip(
                r.obb.xyxyxyxy.cpu().numpy(),
                r.obb.cls.cpu().numpy().astype(int),
                r.obb.conf.cpu().numpy().astype(float),
            ):
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                lbl = "dish_vertical" if int(cls_id) == 1 else "dish_horizontal"
                out.append({"points": pts.tolist(), "label": lbl, "cls": int(cls_id), "confidence": float(cf)})
        v5_by_page[rec["page_id"]] = out
        if (idx + 1) % 200 == 0 or (idx + 1) == len(pages):
            print(f"[seg_worker:v5-obb] Progress: {idx + 1}/{len(pages)}", flush=True)
    _atomic_write_json(root / "v5_obb_detections.json", v5_by_page)
    return 0


def _run_phase_teacher(args: argparse.Namespace) -> int:
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    import numpy as np
    import paddle

    from src.detection.seg_teacher import PPOCRv5PolygonTeacher, audit_page_annotation_coverage

    root = Path(args.work_root).resolve()
    pages = [json.loads(ln) for ln in (root / "payload/pages_inventory.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v5_by_page: dict[str, list[dict[str, Any]]] = json.loads((root / "v5_obb_detections.json").read_text(encoding="utf-8"))
    device = "gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu"

    cal_dir = root / "teacher_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    train_pages = [r for r in pages if r["split"] == "train"]
    cal_subset: list[dict[str, Any]] = []
    for prov in ("gemini_banana", "retty", "tabelog"):
        cal_subset.extend([r for r in train_pages if r["provider"] == prov][:20])
    print(f"[seg_worker:teacher] Phase A: Calibrating PP-OCRv5_server_det ({device}) on {len(cal_subset)} TRAIN pages", flush=True)

    sweep_grid = [(0.45, 1.3), (0.60, 1.3), (0.45, 1.5), (0.60, 1.1)]
    sweep_results: list[dict[str, Any]] = []
    best_cfg = (0.45, 1.3)
    best_score = -1e9

    for box_thresh, unclip_ratio in sweep_grid:
        teacher = PPOCRv5PolygonTeacher(
            model_name="PP-OCRv5_server_det",
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
            limit_side_len=1536,
            device=device,
        )
        cov_ratios: list[float] = []
        poly_counts: list[int] = []
        multi_pt_polys = 0
        total_polys = 0
        for rec in cal_subset:
            pred = teacher.predict_page(str(_resolve_img(root, rec)))
            t_polys = [np.asarray(p, dtype=np.float64) for p in pred["raw_polygons"]]
            audit = audit_page_annotation_coverage(t_polys, v5_by_page[rec["page_id"]], min_obb_recall=0.60)
            cov_ratios.append(float(audit["v5_obb_recall"] if audit["v5_obb_recall"] is not None else 1.0))
            poly_counts.append(len(t_polys))
            for tp in t_polys:
                total_polys += 1
                if len(tp) > 4:
                    multi_pt_polys += 1
        mean_cov = float(np.mean(cov_ratios)) if cov_ratios else 0.0
        mean_cnt = float(np.mean(poly_counts)) if poly_counts else 0.0
        multi_frac = float(multi_pt_polys / max(1, total_polys))
        score = mean_cov - 0.03 * abs(unclip_ratio - 1.3) + 0.02 * multi_frac
        entry = {
            "box_thresh": box_thresh,
            "unclip_ratio": unclip_ratio,
            "mean_v5_coverage_recall": round(mean_cov, 4),
            "mean_polygons_per_page": round(mean_cnt, 2),
            "total_polygons": total_polys,
            "multi_point_gt4_count": multi_pt_polys,
            "multi_point_gt4_fraction": round(multi_frac, 4),
            "selection_score": round(score, 4),
        }
        sweep_results.append(entry)
        print(f"[seg_worker:teacher] Calibration {entry}", flush=True)
        if score > best_score:
            best_score = score
            best_cfg = (box_thresh, unclip_ratio)

    cal_summary = {
        "teacher_model": "PP-OCRv5_server_det",
        "device": device,
        "calibration_pages": len(cal_subset),
        "selected_box_thresh": best_cfg[0],
        "selected_unclip_ratio": best_cfg[1],
        "sweep_results": sweep_results,
    }
    _atomic_write_json(cal_dir / "calibration_summary.json", cal_summary)

    print(f"[seg_worker:teacher] Phase B: Extracting raw polygons for {len(pages)} pages (box_thresh={best_cfg[0]}, unclip={best_cfg[1]})", flush=True)
    teacher = PPOCRv5PolygonTeacher(
        model_name="PP-OCRv5_server_det",
        box_thresh=best_cfg[0],
        unclip_ratio=best_cfg[1],
        limit_side_len=1536,
        device=device,
    )
    ann_dir = root / "teacher_annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    raw_out = ann_dir / "raw_teacher_polygons.jsonl"
    with raw_out.open("w", encoding="utf-8") as f:
        for idx, rec in enumerate(pages):
            pred = teacher.predict_page(str(_resolve_img(root, rec)))
            f.write(
                json.dumps(
                    {
                        "page_id": rec["page_id"],
                        "raw_polygons": pred["raw_polygons"],
                        "raw_scores": pred["raw_scores"],
                        "api_mode": pred["api_mode"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (idx + 1) % 150 == 0 or (idx + 1) == len(pages):
                print(f"[seg_worker:teacher] Extraction progress: {idx + 1}/{len(pages)}", flush=True)
    return 0


def _draw_overlay(img_bgr: Any, raw_polys: list[Any], smooth_polys: list[Any], out_path: Path) -> None:
    import cv2
    import numpy as np

    vis = img_bgr.copy()
    for p in raw_polys:
        arr = np.asarray(p, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [arr], isClosed=True, color=(0, 200, 255), thickness=2)
    for p in smooth_polys:
        arr = np.asarray(p, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [arr], isClosed=True, color=(50, 230, 80), thickness=2)
    h, w = vis.shape[:2]
    scale = min(1.0, 1200.0 / float(max(h, w, 1)))
    if scale < 1.0:
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def _run_phase_train(args: argparse.Namespace) -> int:
    os.environ["MPLBACKEND"] = "Agg"
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from ultralytics import YOLO

    from archive.yolo_legacy.src.detection.seg_dataset import export_yolo_seg_dataset
    from src.detection.seg_polygons import smooth_line_polygon
    from src.detection.seg_teacher import (
        apply_coherent_curved_warp,
        audit_page_annotation_coverage,
        classify_line_orientation,
    )

    root = Path(args.work_root).resolve()
    job_id = str(args.job_id)
    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pages = [json.loads(ln) for ln in (root / "payload/pages_inventory.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v5_by_page: dict[str, list[dict[str, Any]]] = json.loads((root / "v5_obb_detections.json").read_text(encoding="utf-8"))
    raw_by_page: dict[str, dict[str, Any]] = {}
    for ln in (root / "teacher_annotations/raw_teacher_polygons.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            raw_by_page[r["page_id"]] = r

    cal_dir = root / "teacher_calibration"
    ann_dir = root / "teacher_annotations"
    warped_dir = root / "warped_train_images"
    warped_dir.mkdir(parents=True, exist_ok=True)

    annotated_records: list[dict[str, Any]] = []
    yolo_export_records: list[dict[str, Any]] = []
    coverage_stats = {
        "total_pages": len(pages),
        "included_pages": 0,
        "excluded_partial_coverage": 0,
        "excluded_empty_unverified": 0,
        "by_split_included": {"train": 0, "val": 0, "test": 0},
        "by_split_excluded": {"train": 0, "val": 0, "test": 0},
        "total_lines_included": 0,
        "total_lines_reverted_smoothing": 0,
        "total_lines_gt4_points": 0,
        "warped_train_pages_added": 0,
    }
    rng = np.random.default_rng(seed)
    overlay_saved = 0

    print("[seg_worker:train] Smoothing polygons, auditing full-page coverage, and applying train-only curved warps...", flush=True)
    for idx, rec in enumerate(pages):
        pid = rec["page_id"]
        split = rec["split"]
        img_path = _resolve_img(root, rec)
        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]

        pred = raw_by_page.get(pid, {"raw_polygons": [], "raw_scores": []})
        raw_polys = [np.asarray(p, dtype=np.float64) for p in pred["raw_polygons"]]
        raw_scores = [float(s) for s in pred["raw_scores"]]
        v5_dets = v5_by_page[pid]

        cov_audit = audit_page_annotation_coverage(raw_polys, v5_dets, min_obb_recall=0.60)
        smoothed_entries: list[dict[str, Any]] = []
        for i, rp in enumerate(raw_polys):
            neighbors = [raw_polys[j] for j in range(len(raw_polys)) if j != i]
            sm = smooth_line_polygon(rp, w, h, neighbor_polys=neighbors)
            if not sm.get("valid", False):
                continue
            fit_arr = np.asarray(sm["fitted_polygon"], dtype=np.float64)
            cls_id, orient_src = classify_line_orientation(fit_arr, v5_obb_hints=v5_dets)
            if sm["reverted"]:
                coverage_stats["total_lines_reverted_smoothing"] += 1
            if len(fit_arr) > 4:
                coverage_stats["total_lines_gt4_points"] += 1
            smoothed_entries.append(
                {
                    "class_id": int(cls_id),
                    "orientation_source": orient_src,
                    "raw_polygon": sm["raw_polygon"],
                    "fitted_polygon": sm["fitted_polygon"],
                    "reverted": bool(sm["reverted"]),
                    "review_required": bool(sm.get("review_required", False)),
                    "revert_reason": sm.get("revert_reason"),
                    "max_displacement_px": float(sm.get("max_displacement_px", 0.0)),
                    "score": raw_scores[i] if i < len(raw_scores) else 1.0,
                }
            )

        include_for_train = cov_audit["coverage_status"] == "pass" and len(smoothed_entries) > 0
        if include_for_train:
            coverage_stats["included_pages"] += 1
            coverage_stats["by_split_included"][split] = coverage_stats["by_split_included"].get(split, 0) + 1
            coverage_stats["total_lines_included"] += len(smoothed_entries)
        else:
            coverage_stats["by_split_excluded"][split] = coverage_stats["by_split_excluded"].get(split, 0) + 1
            if cov_audit["coverage_status"] == "exclude_empty_unverified":
                coverage_stats["excluded_empty_unverified"] += 1
            else:
                coverage_stats["excluded_partial_coverage"] += 1

        if split == "train" and overlay_saved < 12 and (idx % 17 == 0):
            _draw_overlay(
                img_bgr,
                raw_polys,
                [np.asarray(e["fitted_polygon"], dtype=np.float32) for e in smoothed_entries],
                cal_dir / f"overlay_{pid}.jpg",
            )
            overlay_saved += 1

        annotated_records.append(
            {
                "page_id": pid,
                "provider": rec["provider"],
                "collection": rec["collection"],
                "split": split,
                "width": w,
                "height": h,
                "coverage_audit": cov_audit,
                "included_for_training": include_for_train,
                "lines": smoothed_entries,
            }
        )

        if include_for_train and split in ("train", "val"):
            yolo_export_records.append(
                {
                    "export_stem": pid,
                    "split": split,
                    "image_abs_path": str(img_path),
                    "width": w,
                    "height": h,
                    "instances": [{"class_id": e["class_id"], "fitted_polygon": e["fitted_polygon"]} for e in smoothed_entries],
                }
            )
            if split == "train" and coverage_stats["warped_train_pages_added"] < 180 and rng.random() < 0.28:
                rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                w_pil, w_insts = apply_coherent_curved_warp(
                    rgb_pil,
                    [{"class_id": e["class_id"], "fitted_polygon": e["fitted_polygon"]} for e in smoothed_entries],
                    strength=float(rng.uniform(0.035, 0.065)),
                    seed=int(seed + idx * 31),
                )
                if w_insts:
                    wpid = f"{pid}__cwrap"
                    w_path = warped_dir / f"{wpid}.jpg"
                    w_pil.save(w_path, format="JPEG", quality=95)
                    yolo_export_records.append(
                        {
                            "export_stem": wpid,
                            "split": "train",
                            "image_abs_path": str(w_path),
                            "width": int(w_pil.width),
                            "height": int(w_pil.height),
                            "instances": w_insts,
                        }
                    )
                    coverage_stats["warped_train_pages_added"] += 1

    with (ann_dir / "pages_annotated.jsonl").open("w", encoding="utf-8") as f:
        for r in annotated_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _atomic_write_json(ann_dir / "coverage_audit.json", coverage_stats)

    ds_root = root / "yolo_seg_dataset"
    ds_audit = export_yolo_seg_dataset(yolo_export_records, out_dir=ds_root, root=root)
    print(f"[seg_worker:train] Exported YOLO-seg dataset: {ds_audit['page_counts']}", flush=True)

    # Phase C: YOLO11n-seg Training on Colab A100
    ckpt_dir = root / "checkpoints" / args.ckpt_subdir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checksums_path = ckpt_dir / "checksums.json"
    audit_path = ckpt_dir / "train_audit.json"
    checksums: dict[str, str] = json.loads(checksums_path.read_text(encoding="utf-8")) if checksums_path.is_file() else {}

    train_start = time.time()
    max_train_s = float(args.max_train_seconds)
    step1_logged = {"done": False}
    train_state = {
        "job_id": job_id,
        "status": "running",
        "epochs_target": int(args.epochs),
        "epochs_completed": 0,
        "max_train_seconds": max_train_s,
        "elapsed_train_seconds": 0.0,
        "best_fitness": None,
        "epoch_history": [],
    }
    _atomic_write_json(audit_path, train_state)

    model = YOLO(args.pretrained_weights)

    def _on_train_batch_end(trainer: Any) -> None:
        if not step1_logged["done"]:
            step1_logged["done"] = True
            print(f'STEP1_LIVE {{"step": 1, "epoch": {int(trainer.epoch) + 1}, "job_id": "{job_id}"}}', flush=True)

    def _on_fit_epoch_end(trainer: Any) -> None:
        ep = int(trainer.epoch) + 1
        elapsed = time.time() - train_start
        weights_dir = Path(trainer.save_dir) / "weights"

        src_ep = weights_dir / f"epoch{ep - 1}.pt"
        src_last = weights_dir / "last.pt"
        src_best = weights_dir / "best.pt"
        chosen_ep = src_ep if src_ep.is_file() else src_last
        if chosen_ep.is_file():
            dst_ep = ckpt_dir / f"epoch_{ep:03d}.pt"
            _atomic_copy(chosen_ep, dst_ep)
            checksums[dst_ep.name] = _sha256_file(dst_ep)
        if src_last.is_file():
            dst_last = ckpt_dir / "last.pt"
            _atomic_copy(src_last, dst_last)
        if src_best.is_file():
            dst_best = ckpt_dir / "best.pt"
            _atomic_copy(src_best, dst_best)
        _atomic_write_json(checksums_path, checksums)

        metrics = {k: float(v) for k, v in (getattr(trainer, "metrics", None) or {}).items() if isinstance(v, (int, float))}
        train_state["epochs_completed"] = ep
        train_state["elapsed_train_seconds"] = round(elapsed, 2)
        if getattr(trainer, "best_fitness", None) is not None:
            train_state["best_fitness"] = float(trainer.best_fitness)
        train_state["epoch_history"].append({"epoch": ep, "elapsed_s": round(elapsed, 2), "metrics": metrics})

        if elapsed >= max_train_s and ep < int(args.epochs):
            train_state["status"] = "incomplete_time_cap"
            trainer.stop = True
            print(f"[seg_worker:train] Wall-time cap ({max_train_s:.0f}s) reached at epoch {ep}/{args.epochs}; stopping cleanly.", flush=True)
        _atomic_write_json(audit_path, train_state)
        print(f"[seg_worker:train] Epoch {ep}/{args.epochs} saved & hashed (elapsed={elapsed:.1f}s)", flush=True)

    model.add_callback("on_train_batch_end", _on_train_batch_end)
    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    print(
        f"[seg_worker:train] Starting YOLO11n-seg training (epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, mask_ratio={args.mask_ratio}, max_s={max_train_s:.0f})",
        flush=True,
    )
    train_kwargs = dict(
        data=str(ds_root / "dataset.yaml"),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        seed=seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=1e-3,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mask_ratio=int(args.mask_ratio),
        overlap_mask=False,
        save=True,
        save_period=1,
        workers=int(args.workers),
        project=str(root / "runs"),
        name="stage2_seg_l1_v01",
        exist_ok=True,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=True,
    )
    try:
        model.train(**train_kwargs)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(f"[seg_worker:train] CUDA OOM at batch={train_kwargs['batch']}, mask_ratio={train_kwargs['mask_ratio']}; retrying with batch=4, mask_ratio=4", flush=True)
            torch.cuda.empty_cache()
            train_kwargs["batch"] = min(4, int(train_kwargs["batch"]))
            train_kwargs["mask_ratio"] = max(4, int(train_kwargs["mask_ratio"]))
            model.train(**train_kwargs)
        else:
            raise

    if train_state["status"] == "running":
        train_state["status"] = "completed" if train_state["epochs_completed"] >= int(args.epochs) else "incomplete_early_stop"
    train_state["elapsed_train_seconds"] = round(time.time() - train_start, 2)
    _atomic_write_json(audit_path, train_state)

    artifact_candidates = [
        ckpt_dir / "best.pt",
        ckpt_dir / "last.pt",
        cal_dir / "calibration_summary.json",
        ann_dir / "pages_annotated.jsonl",
        ann_dir / "coverage_audit.json",
        ds_root / "dataset_audit.json",
        ds_root / "dataset.yaml",
        root / "toolchain_lock_yolo.txt",
        root / "toolchain_lock_paddle.txt",
        root / "runs" / "stage2_seg_l1_v01" / "results.csv",
        root / "runs" / "stage2_seg_l1_v01" / "args.yaml",
    ]
    for ov in sorted(cal_dir.glob("overlay_*.jpg")):
        artifact_candidates.append(ov)

    inventory: dict[str, str] = {}
    for p in artifact_candidates:
        if p.is_file():
            inventory[p.relative_to(root).as_posix()] = _sha256_file(p)
    _atomic_write_json(root / "artifact_inventory.json", inventory)

    done_payload = {
        "job_id": job_id,
        "lineage": "stage2_seg_l1_v01",
        "status": train_state["status"],
        "epochs_completed": train_state["epochs_completed"],
        "epochs_target": int(args.epochs),
        "elapsed_train_seconds": train_state["elapsed_train_seconds"],
        "artifact_manifest": "artifact_inventory.json",
    }
    _atomic_write_json(root / "DONE.json", done_payload)
    print(f"[seg_worker:train] DONE: {json.dumps(done_payload)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 curved-text YOLO11n-seg Colab A100 worker")
    p.add_argument("--job-id", required=True, help="Colab runner job identifier")
    p.add_argument("--work-root", default=".", help="Remote job root directory (default: cwd)")
    p.add_argument("--ckpt-subdir", default="seg_l1_v01", help="Checkpoint subdirectory under checkpoints/")
    p.add_argument("--pretrained-weights", default="yolo11n-seg.pt", help="Official pretrained YOLO-seg weights")
    p.add_argument("--epochs", type=int, default=100, help="Target training epochs")
    p.add_argument("--imgsz", type=int, default=1024, help="Training image size")
    p.add_argument("--batch", type=int, default=8, help="Batch size (auto-reduces on OOM)")
    p.add_argument("--mask-ratio", type=int, default=2, help="Training mask downsample ratio (2=512x512 on imgsz=1024)")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    p.add_argument("--seed", type=int, default=20261123, help="Deterministic seed")
    p.add_argument("--max-train-seconds", type=float, default=10800.0, help="Strict training wall cap in seconds (3h)")
    p.add_argument("--phase", choices=("all", "v5-obb", "teacher", "train"), default="all")
    return p


def _sub_cmd(py_bin: Path, phase: str, args: argparse.Namespace, root: Path) -> list[str]:
    return [
        str(py_bin),
        "-u",
        "-m",
        "archive.yolo_legacy.src.detection.seg_colab_worker",
        "--phase",
        phase,
        "--job-id",
        args.job_id,
        "--work-root",
        str(root),
        "--ckpt-subdir",
        args.ckpt_subdir,
        "--pretrained-weights",
        args.pretrained_weights,
        "--epochs",
        str(args.epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--mask-ratio",
        str(args.mask_ratio),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
        "--max-train-seconds",
        str(args.max_train_seconds),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.work_root).resolve()

    if args.phase == "v5-obb":
        return _run_phase_v5_obb(args)
    if args.phase == "teacher":
        return _run_phase_teacher(args)
    if args.phase == "train":
        return _run_phase_train(args)

    # Parent orchestrator: isolate PyTorch+Ultralytics and PaddlePaddle+PaddleOCR into separate venvs
    yolo_py = _ensure_yolo_venv(Path("/content/stage2_seg_venv_yolo"), root)
    paddle_py = _ensure_paddle_venv(Path("/content/stage2_seg_venv_paddle"), root)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    env["MPLBACKEND"] = "Agg"
    env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Reuse exact Phase A+B teacher annotations from an earlier run on the same warm runtime if inventory SHA matches
    inv_sha = _sha256_file(root / "payload/pages_inventory.jsonl")
    reuse_found = False
    for prev_run in sorted(Path("/content").glob("stage2_seg_l1_v01_*_run"), reverse=True):
        if prev_run.resolve() == root:
            continue
        prev_inv = prev_run / "payload/pages_inventory.jsonl"
        prev_v5 = prev_run / "v5_obb_detections.json"
        prev_raw = prev_run / "teacher_annotations/raw_teacher_polygons.jsonl"
        prev_cal = prev_run / "teacher_calibration/calibration_summary.json"
        if prev_inv.is_file() and prev_v5.is_file() and prev_raw.is_file() and prev_cal.is_file():
            if _sha256_file(prev_inv) == inv_sha:
                print(f"[seg_worker] Reusing SHA-verified Phase A+B outputs from {prev_run.name}", flush=True)
                _atomic_copy(prev_v5, root / "v5_obb_detections.json")
                _atomic_copy(prev_raw, root / "teacher_annotations/raw_teacher_polygons.jsonl")
                _atomic_copy(prev_cal, root / "teacher_calibration/calibration_summary.json")
                reuse_found = True
                break

    phases = [(yolo_py, "train")] if reuse_found else [(yolo_py, "v5-obb"), (paddle_py, "teacher"), (yolo_py, "train")]
    for py_bin, phase in phases:
        print(f"[seg_worker] Launching isolated phase={phase} using {py_bin}", flush=True)
        cp = subprocess.run(_sub_cmd(py_bin, phase, args, root), cwd=str(root), env=env)
        if cp.returncode != 0:
            return int(cp.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
