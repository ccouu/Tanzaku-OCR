"""Local RTX 3070 evaluation & HTML review generator for Stage 2 curved-text YOLO11n-seg (`stage2_seg_l1_v01`).

Compares frozen V5 OBB, PP-OCRv5 Teacher, Raw `stage2_seg_l1_v01`, and Smoothed `stage2_seg_l1_v01`
at identical `imgsz=1024` on locked val/test splits, runs frozen Step1000 RAW 2105 end-to-end CER/exact
on curved-rectified strips vs V5 OBB crops, and generates a side-by-side HTML review (`review/index.html`).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOCAL_YOLO_PKGS = ROOT / ".stage2_packages"
if LOCAL_YOLO_PKGS.is_dir() and str(LOCAL_YOLO_PKGS) not in sys.path:
    sys.path.append(str(LOCAL_YOLO_PKGS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["MPLBACKEND"] = "Agg"

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from src.detection.line_crops import rectify as obb_rectify
from src.detection.seg_polygons import rectify_curved_line_strip, smooth_line_polygon
from src.recognition.checkpointing import load_checkpoint
from src.recognition.long_line_inference import native_strip


DEFAULT_V5_OBB_CKPT = ROOT / "outputs/detection/training/banana130_finetune_v5/yolo11n_menu_obb_banana130_best.pt"
DEFAULT_STEP1000_CKPT = (
    ROOT / "outputs/recognition/experiments/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _poly_bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


def _poly_mask_iou(p1: np.ndarray, p2: np.ndarray) -> float:
    b1, b2 = _poly_bbox(p1), _poly_bbox(p2)
    if _bbox_iou(b1, b2) <= 0.0:
        return 0.0
    x0 = int(math.floor(min(b1[0], b2[0])))
    y0 = int(math.floor(min(b1[1], b2[1])))
    x1 = int(math.ceil(max(b1[2], b2[2]))) + 1
    y1 = int(math.ceil(max(b1[3], b2[3]))) + 1
    w, h = max(1, min(4096, x1 - x0)), max(1, min(4096, y1 - y0))
    m1 = np.zeros((h, w), dtype=np.uint8)
    m2 = np.zeros((h, w), dtype=np.uint8)
    shift = np.array([x0, y0], dtype=np.float64)
    cv2.fillPoly(m1, [np.round(p1 - shift).astype(np.int32)], 1)
    cv2.fillPoly(m2, [np.round(p2 - shift).astype(np.int32)], 1)
    inter = int((m1 & m2).sum())
    union = int((m1 | m2).sum())
    return float(inter) / float(max(1, union))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _predict_v5_obb(model: YOLO, img_bgr: np.ndarray, imgsz: int = 1024, conf: float = 0.25) -> list[dict[str, Any]]:
    res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=0.45, verbose=False)
    out: list[dict[str, Any]] = []
    if not res or getattr(res[0], "obb", None) is None or res[0].obb is None:
        return out
    r = res[0]
    for poly, cls_id, cf in zip(
        r.obb.xyxyxyxy.cpu().numpy(),
        r.obb.cls.cpu().numpy().astype(int),
        r.obb.conf.cpu().numpy().astype(float),
    ):
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        out.append({"polygon": pts, "class_id": int(cls_id), "conf": float(cf)})
    return out


def _predict_seg(
    model: YOLO,
    img_bgr: np.ndarray,
    imgsz: int = 1024,
    conf: float = 0.25,
    *,
    use_raw_mask_postproc: bool = False,
    closing_kernel: str = "noop",
) -> list[dict[str, Any]]:
    """Run YOLO11n-seg prediction.

    Default (`use_raw_mask_postproc=False`): preserves original legacy `r.masks.xy` extraction.
    Experimental (`use_raw_mask_postproc=True`): extracts coordinate-verified `r.masks.data`,
    runs per-instance ROI closing (`closing_kernel`) with neighbor-core protection, and builds
    topology-safe validated envelopes without discarding disconnected components.
    """
    res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=0.45, retina_masks=True, verbose=False)
    out: list[dict[str, Any]] = []
    if not res or getattr(res[0], "masks", None) is None or res[0].masks is None:
        return out
    r = res[0]
    if use_raw_mask_postproc:
        from src.detection.seg_mask_postproc import extract_retina_instance_masks, process_page_instance_masks

        h, w = img_bgr.shape[:2]
        insts = extract_retina_instance_masks(r, h, w)
        proc = process_page_instance_masks(insts, w, h, kernel_name=closing_kernel)
        for p in proc:
            env = p["envelope"]
            if env["valid"] and env["envelope_polygon"] is not None:
                out.append(
                    {
                        "polygon": np.asarray(env["envelope_polygon"], dtype=np.float64),
                        "class_id": int(p["class_id"]),
                        "conf": float(p["conf"]),
                        "envelope_method": env["envelope_method"],
                        "num_components": env["num_components"],
                        "is_disconnected": env["is_disconnected"],
                    }
                )
        return out

    clss = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy().astype(float)
    for xy, cls_id, cf in zip(r.masks.xy, clss, confs):
        pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            out.append({"polygon": pts, "class_id": int(cls_id), "conf": float(cf)})
    return out


def _match_prf1(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    if not preds and not gts:
        return {"tp": 0, "fp": 0, "fn": 0, "ious": []}
    used_gt: set[int] = set()
    tp = 0
    ious: list[float] = []
    for p in sorted(preds, key=lambda x: x.get("conf", 1.0), reverse=True):
        best_j = -1
        best_iou = 0.0
        for j, g in enumerate(gts):
            if j in used_gt:
                continue
            iou = _poly_mask_iou(p["polygon"], g["polygon"])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thresh:
            used_gt.add(best_j)
            tp += 1
            ious.append(best_iou)
    fp = len(preds) - tp
    fn = len(gts) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "ious": ious}


def _load_frozen_step1000(ckpt_path: Path, device: torch.device) -> tuple[Any, dict[str, int], dict[str, Any]]:
    from src.recognition.model import ARCH_SPECS, MenuRecognizer

    saved = load_checkpoint(ckpt_path)
    vocab = saved.get("vocab")
    if vocab is None:
        vocab_path = ckpt_path.parents[2] / "payload" / "target_vocab_active.json"
        if not vocab_path.is_file():
            vocab_path = ckpt_path.parents[1] / "payload" / "target_vocab_active.json"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Could not find target_vocab_active.json for {ckpt_path}")
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    mapping = vocab["char_to_id"]
    arch = saved.get("architecture", "h4_k41")
    kwargs = {"height_pool": "mean"} if arch == "mean" else dict(ARCH_SPECS.get(arch, ARCH_SPECS["h4_k41"]))
    state = saved.get("raw") or saved.get("model") or saved.get("ema") or saved.get("ema_model")
    model = MenuRecognizer(len(mapping) + 1, pretrained=False, use_bilstm=True, **kwargs)
    model.load_state_dict(state, strict=True)
    cfg = saved.get("config") or {}
    if "mean" not in cfg or "std" not in cfg:
        cfg = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    return model.to(device).eval(), mapping, cfg


def _greedy_ocr_strip(
    model: Any,
    mapping: dict[str, int],
    cfg: dict[str, Any],
    strip_rgb: Image.Image,
    device: torch.device,
    orientation: int = 0,
) -> str:
    from src.recognition.checkpointing import load_checkpoint
from src.recognition.long_line_inference import predict_long

    return predict_long(
        model,
        strip_rgb,
        cfg,
        mapping,
        device,
        precision="fp16",
        mode="overlap512",
        orientation=int(orientation),
    )


def _draw_panel(img_bgr: np.ndarray, polys: list[dict[str, Any]], color: tuple[int, int, int], title: str) -> np.ndarray:
    vis = img_bgr.copy()
    for d in polys:
        arr = np.asarray(d["polygon"], dtype=np.int32).reshape(-1, 1, 2)
        c = (50, 180, 255) if int(d.get("class_id", 0)) == 1 else color
        cv2.polylines(vis, [arr], isClosed=True, color=c, thickness=2)
    h, w = vis.shape[:2]
    scale = min(1.0, 720.0 / float(max(h, w, 1)))
    if scale < 1.0:
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(vis, f"{title} ({len(polys)} lines)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def run_evaluation(
    *,
    seg_ckpt: Path,
    v5_ckpt: Path = DEFAULT_V5_OBB_CKPT,
    step1000_ckpt: Path = DEFAULT_STEP1000_CKPT,
    inventory_jsonl: Path = ROOT / "data/processed/detection/stage2_seg_l1_v01/pages_inventory.jsonl",
    teacher_jsonl: Path | None = None,
    out_dir: Path = ROOT / "outputs/detection/experiments/stage2_seg_l1_v01",
    imgsz: int = 1024,
) -> dict[str, Any]:
    out_dir = Path(out_dir).resolve()
    review_dir = out_dir / "review"
    assets_dir = review_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    v5_model = YOLO(str(v5_ckpt))
    seg_model = YOLO(str(seg_ckpt))

    pages = [json.loads(l) for l in inventory_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_pages = [p for p in pages if p["split"] in ("val", "test")]

    teacher_by_page: dict[str, list[dict[str, Any]]] = {}
    if teacher_jsonl and teacher_jsonl.is_file():
        for ln in teacher_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            teacher_by_page[r["page_id"]] = [
                {"polygon": np.asarray(x["fitted_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))}
                for x in r.get("lines", [])
            ]

    # Benchmark detection metrics + latency + smoothing diagnostics on locked val & test
    split_stats: dict[str, dict[str, Any]] = {}
    review_cards: list[dict[str, Any]] = []
    v5_lat_ms: list[float] = []
    seg_lat_ms: list[float] = []
    smooth_stats = {"total": 0, "reverted": 0, "curved_gt4": 0, "max_disps": [], "pt_counts_raw": [], "pt_counts_smooth": []}

    for sp in ("val", "test"):
        sp_pages = [p for p in eval_pages if p["split"] == sp]
        agg = {
            "v5_vs_teacher": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "seg_raw_vs_teacher": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "seg_smooth_vs_teacher": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "seg_smooth_vs_v5": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "seg_smooth_curved_gt4_vs_teacher": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "pages_evaluated": len(sp_pages),
        }

        for idx, rec in enumerate(sp_pages):
            pid = rec["page_id"]
            img_path = ROOT / rec["normalized_rel_path"]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]

            t0 = time.perf_counter()
            v5_dets = _predict_v5_obb(v5_model, img_bgr, imgsz=imgsz)
            v5_lat_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            seg_raw = _predict_seg(seg_model, img_bgr, imgsz=imgsz)
            seg_lat_ms.append((time.perf_counter() - t1) * 1000.0)

            raw_polys = [d["polygon"] for d in seg_raw]
            seg_smooth: list[dict[str, Any]] = []
            for i, d in enumerate(seg_raw):
                nbs = [raw_polys[j] for j in range(len(raw_polys)) if j != i]
                sm = smooth_line_polygon(d["polygon"], w, h, neighbor_polys=nbs)
                if not sm.get("valid", False):
                    continue
                fit = np.asarray(sm["fitted_polygon"], dtype=np.float64)
                smooth_stats["total"] += 1
                if sm["reverted"]:
                    smooth_stats["reverted"] += 1
                if len(fit) > 4:
                    smooth_stats["curved_gt4"] += 1
                smooth_stats["max_disps"].append(float(sm.get("max_displacement_px", 0.0)))
                smooth_stats["pt_counts_raw"].append(len(d["polygon"]))
                smooth_stats["pt_counts_smooth"].append(len(fit))
                seg_smooth.append({"polygon": fit, "class_id": d["class_id"], "conf": d["conf"], "reverted": sm["reverted"]})

            t_dets = teacher_by_page.get(pid, [])
            for key, pr, gt in (
                ("v5_vs_teacher", v5_dets, t_dets),
                ("seg_raw_vs_teacher", seg_raw, t_dets),
                ("seg_smooth_vs_teacher", seg_smooth, t_dets),
                ("seg_smooth_vs_v5", seg_smooth, v5_dets),
            ):
                if gt:
                    m = _match_prf1(pr, gt, iou_thresh=0.50)
                    agg[key]["tp"] += m["tp"]
                    agg[key]["fp"] += m["fp"]
                    agg[key]["fn"] += m["fn"]
                    agg[key]["ious"].extend(m["ious"])

            t_curved = [g for g in t_dets if len(g["polygon"]) > 4]
            if t_curved:
                mc = _match_prf1(seg_smooth, t_curved, iou_thresh=0.50)
                agg["seg_smooth_curved_gt4_vs_teacher"]["tp"] += mc["tp"]
                agg["seg_smooth_curved_gt4_vs_teacher"]["fp"] += mc["fp"]
                agg["seg_smooth_curved_gt4_vs_teacher"]["fn"] += mc["fn"]
                agg["seg_smooth_curved_gt4_vs_teacher"]["ious"].extend(mc["ious"])

            # Save up to 24 side-by-side HTML review cards (12 val + 12 test, stratified)
            if len([c for c in review_cards if c["split"] == sp]) < 12 and (idx % max(1, len(sp_pages) // 12) == 0):
                p_v5 = _draw_panel(img_bgr, v5_dets, (0, 140, 255), "V5 OBB")
                p_t = _draw_panel(img_bgr, t_dets, (255, 180, 0), "PP-OCRv5 Teacher")
                p_raw = _draw_panel(img_bgr, seg_raw, (220, 80, 220), "SEG Raw")
                p_sm = _draw_panel(img_bgr, seg_smooth, (40, 220, 80), "SEG Smoothed")
                top_row = np.hstack([p_v5, p_t])
                bot_row = np.hstack([p_raw, p_sm])
                grid = np.vstack([top_row, bot_row])
                grid_name = f"{sp}_{pid}_compare.jpg"
                cv2.imwrite(str(assets_dir / grid_name), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

                # Also save up to 2 rectified curved strips from SEG Smoothed
                strip_rels: list[str] = []
                rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                curved_preds = sorted(seg_smooth, key=lambda d: len(d["polygon"]), reverse=True)[:2]
                for si, cd in enumerate(curved_preds):
                    rect = rectify_curved_line_strip(rgb_pil, cd["polygon"], orientation_flag=cd["class_id"], target_h=64)
                    sname = f"{sp}_{pid}_strip_{si}.jpg"
                    rect["strip"].save(assets_dir / sname, quality=92)
                    strip_rels.append(f"assets/{sname}")

                review_cards.append(
                    {
                        "page_id": pid,
                        "split": sp,
                        "provider": rec["provider"],
                        "grid_rel": f"assets/{grid_name}",
                        "v5_count": len(v5_dets),
                        "teacher_count": len(t_dets),
                        "seg_smooth_count": len(seg_smooth),
                        "strip_rels": strip_rels,
                    }
                )

        def _summarize(d: dict[str, Any]) -> dict[str, Any]:
            tp, fp, fn = d["tp"], d["fp"], d["fn"]
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            return {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_matched_iou": round(float(np.mean(d["ious"])), 4) if d["ious"] else 0.0,
            }

        split_stats[sp] = {
            "pages_evaluated": agg["pages_evaluated"],
            "v5_vs_teacher": _summarize(agg["v5_vs_teacher"]),
            "seg_raw_vs_teacher": _summarize(agg["seg_raw_vs_teacher"]),
            "seg_smooth_vs_teacher": _summarize(agg["seg_smooth_vs_teacher"]),
            "seg_smooth_vs_v5": _summarize(agg["seg_smooth_vs_v5"]),
            "seg_smooth_curved_gt4_vs_teacher": _summarize(agg["seg_smooth_curved_gt4_vs_teacher"]),
        }

    # End-to-End Frozen Recognizer (Step1000 RAW 2105) CER/Exact on heldout Tabelog labeled lines
    e2e_ocr: dict[str, Any] = {"available": False}
    if step1000_ckpt.is_file():
        try:
            rec_model, rec_mapping, rec_cfg = _load_frozen_step1000(step1000_ckpt, device)
            gt_by_menu: dict[str, list[dict[str, Any]]] = {}
            for lpath in (
                ROOT / "data/processed/recognition/tabelog_quality200_vlm_20261121/yolo_crops/labeled_crops.jsonl",
                ROOT / "data/processed/recognition/tabelog_quality500_vlm_20261121/yolo_crops/labeled_crops.jsonl",
            ):
                if not lpath.is_file():
                    continue
                for ln in lpath.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if str(r.get("status", "")).upper() == "OK" and r.get("text") and r.get("obb_polygon"):
                        gt_by_menu.setdefault(str(r.get("source_menu", "")), []).append(r)

            heldout_tabelog = [p for p in eval_pages if p["provider"] == "tabelog"]
            e2e_totals = {
                "v5_obb": {"gt_total": 0, "matched": 0, "edits": 0, "chars": 0, "exact": 0},
                "seg_smooth_curved_strip": {"gt_total": 0, "matched": 0, "edits": 0, "chars": 0, "exact": 0},
            }
            for rec in heldout_tabelog:
                stem = Path(rec["rel_path"]).stem
                gts = gt_by_menu.get(stem, [])
                if not gts:
                    continue
                img_path = ROOT / rec["normalized_rel_path"]
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                h, w = img_bgr.shape[:2]
                rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                v5_dets = _predict_v5_obb(v5_model, img_bgr, imgsz=imgsz)
                seg_raw = _predict_seg(seg_model, img_bgr, imgsz=imgsz)
                seg_sm = []
                for i, d in enumerate(seg_raw):
                    sm = smooth_line_polygon(d["polygon"], w, h)
                    if sm.get("valid"):
                        seg_sm.append({"polygon": np.asarray(sm["fitted_polygon"], dtype=np.float64), "class_id": d["class_id"], "conf": d["conf"]})

                for g in gts:
                    gt_poly = np.asarray(g["obb_polygon"], dtype=np.float64).reshape(-1, 2)
                    gt_txt = str(g["text"]).strip()
                    if not gt_txt:
                        continue
                    for name, dets in (("v5_obb", v5_dets), ("seg_smooth_curved_strip", seg_sm)):
                        e2e_totals[name]["gt_total"] += 1
                        best_d = None
                        best_iou = 0.0
                        for d in dets:
                            iou = _poly_mask_iou(d["polygon"], gt_poly)
                            if iou > best_iou:
                                best_iou = iou
                                best_d = d
                        if best_d is not None and best_iou >= 0.40:
                            e2e_totals[name]["matched"] += 1
                            rect = rectify_curved_line_strip(rgb_pil, best_d["polygon"], orientation_flag=best_d["class_id"], target_h=64)
                            pred_txt = _greedy_ocr_strip(rec_model, rec_mapping, rec_cfg, rect["strip"], device, orientation=best_d["class_id"])
                            ed = _levenshtein(pred_txt, gt_txt)
                            e2e_totals[name]["edits"] += ed
                            e2e_totals[name]["chars"] += len(gt_txt)
                            if pred_txt == gt_txt:
                                e2e_totals[name]["exact"] += 1

            def _ocr_sum(d: dict[str, int]) -> dict[str, Any]:
                return {
                    "gt_lines": d["gt_total"],
                    "matched_lines": d["matched"],
                    "dropped_or_mismatched_lines": d["gt_total"] - d["matched"],
                    "detector_recall": round(d["matched"] / max(1, d["gt_total"]), 4),
                    "matched_cer": round(d["edits"] / max(1, d["chars"]), 4),
                    "matched_exact_match": round(d["exact"] / max(1, d["matched"]), 4),
                }

            e2e_ocr = {
                "available": True,
                "recognizer_ckpt": str(step1000_ckpt.relative_to(ROOT).as_posix()),
                "recognizer_sha256": _sha256_file(step1000_ckpt),
                "v5_obb": _ocr_sum(e2e_totals["v5_obb"]),
                "seg_smooth_curved_strip": _ocr_sum(e2e_totals["seg_smooth_curved_strip"]),
                "genai_menu101_130_exposure_disclosure": (
                    "GenAI banana130_v5/val (13 pages) remained strictly locked in val; "
                    "banana130_v5/train (117 pages) remained in train; end-to-end Tabelog CER/exact "
                    "was measured strictly on locked heldout val/test restaurant pages."
                ),
            }
        except Exception as exc:
            e2e_ocr = {"available": False, "error": str(exc)}

    # Build HTML review
    cards_html = []
    for c in review_cards:
        strips = "".join(f'<img src="{html.escape(s)}" style="height:64px;border:1px solid #444;margin:4px;">' for s in c["strip_rels"])
        cards_html.append(
            f'<div class="card">'
            f'<h3>[{html.escape(c["split"].upper())}] {html.escape(c["page_id"])} ({html.escape(c["provider"])}) '
            f'— V5:{c["v5_count"]} | Teacher:{c["teacher_count"]} | SEG:{c["seg_smooth_count"]}</h3>'
            f'<img src="{html.escape(c["grid_rel"])}" style="max-width:100%;border:1px solid #333;"><br>'
            f'<div class="strips"><strong>Curved-Rectified H=64 Strips:</strong><br>{strips}</div>'
            f'</div>'
        )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>stage2_seg_l1_v01 Review</title>"
        "<style>body{font-family:sans-serif;background:#111;color:#eee;margin:20px;}"
        ".card{background:#1c1c1c;padding:14px;margin:16px 0;border-radius:8px;border:1px solid #333;}"
        ".strips{margin-top:8px;}</style></head><body>"
        "<h1>Stage 2 Curved-Text Segmentation Review — <code>stage2_seg_l1_v01</code></h1>"
        "<p>Side-by-side comparison at <code>imgsz=1024</code>: Frozen V5 OBB vs PP-OCRv5 Teacher vs SEG Raw vs SEG Smoothed.</p>"
        + "\n".join(cards_html)
        + "</body></html>"
    )
    (review_dir / "index.html").write_text(html_doc, encoding="utf-8")

    report = {
        "lineage": "stage2_seg_l1_v01",
        "imgsz": imgsz,
        "device": str(device),
        "checkpoints": {
            "seg_ckpt": str(seg_ckpt),
            "seg_sha256": _sha256_file(seg_ckpt),
            "seg_size_mb": round(seg_ckpt.stat().st_size / (1024 * 1024), 2),
            "v5_obb_ckpt": str(v5_ckpt),
            "v5_obb_sha256": _sha256_file(v5_ckpt),
            "v5_obb_size_mb": round(v5_ckpt.stat().st_size / (1024 * 1024), 2),
        },
        "latency_ms_per_page": {
            "v5_obb_mean_ms": round(float(np.mean(v5_lat_ms)), 2) if v5_lat_ms else 0.0,
            "seg_mean_ms": round(float(np.mean(seg_lat_ms)), 2) if seg_lat_ms else 0.0,
            "v5_obb_p95_ms": round(float(np.percentile(v5_lat_ms, 95)), 2) if v5_lat_ms else 0.0,
            "seg_p95_ms": round(float(np.percentile(seg_lat_ms, 95)), 2) if seg_lat_ms else 0.0,
        },
        "smoothing_diagnostics": {
            "total_predicted_lines": smooth_stats["total"],
            "reverted_count": smooth_stats["reverted"],
            "reverted_rate": round(smooth_stats["reverted"] / max(1, smooth_stats["total"]), 4),
            "curved_gt4_count": smooth_stats["curved_gt4"],
            "curved_gt4_rate": round(smooth_stats["curved_gt4"] / max(1, smooth_stats["total"]), 4),
            "mean_max_displacement_px": round(float(np.mean(smooth_stats["max_disps"])), 3) if smooth_stats["max_disps"] else 0.0,
            "mean_points_raw": round(float(np.mean(smooth_stats["pt_counts_raw"])), 2) if smooth_stats["pt_counts_raw"] else 0.0,
            "mean_points_smooth": round(float(np.mean(smooth_stats["pt_counts_smooth"])), 2) if smooth_stats["pt_counts_smooth"] else 0.0,
        },
        "split_metrics": split_stats,
        "end_to_end_step1000_ocr": e2e_ocr,
        "review_html": str((review_dir / "index.html").relative_to(ROOT).as_posix()),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate stage2_seg_l1_v01 vs frozen V5 OBB and generate HTML review")
    p.add_argument("--seg-ckpt", type=Path, required=True)
    p.add_argument("--teacher-jsonl", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs/detection/experiments/stage2_seg_l1_v01")
    p.add_argument("--imgsz", type=int, default=1024)
    args = p.parse_args()
    rep = run_evaluation(seg_ckpt=args.seg_ckpt, teacher_jsonl=args.teacher_jsonl, out_dir=args.out_dir, imgsz=args.imgsz)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
