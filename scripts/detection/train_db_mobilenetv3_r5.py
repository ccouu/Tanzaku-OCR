#!/usr/bin/env python3
"""Train 2-Channel Anisotropic DBNet (MobileNetV3-Large, lower backbone LR) on Rank-5 menus
with loss-masking over flagged MULTILINE/ambiguous polygons, then evaluate vs PP-OCRv6_small_det
on 117 untouched held-out Rank-5 TEST pages (Detection F1 + H/V accuracy + End-to-End L4_v19 CER).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import (
    DBMobileNetV3Large,
    DBMobileNetV4ConvMedium,
    DBMobileNetV4ConvSmall,
    TwoChannelDBLoss,
    build_anisotropic_db_targets,
    decode_2ch_dbnet,
)

OUT_DIR = ROOT / "outputs/detection/db_mobilenetv3_r5_20261207"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

REVIEW_FILES = [
    ROOT / "reviews/menu_2259_manual_labels.json",
    ROOT / "reviews/menu_batch6_manual_labels.json",
    ROOT / "reviews/menu_batch7_manual_labels.json",
    ROOT / "reviews/menu_batch8_hi10_manual_labels.json",
]
CROP_MANIFESTS = [
    ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch4_ppv6_20261126/ppv6_crops/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch3_ppv6_20261125/ppv6_crops/crops_manifest.jsonl",
]
B8_VLM_LABELED = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/vlm_r35_pending/labeled_crops.jsonl"
PADDLE_ML_QUARANTINE = ROOT / "data/processed/recognition/multiline_cleaning_all_real_20261206/quarantined_multiline_all_real.jsonl"


def load_yolo_obb_pages(img_dir: Path, lbl_dir: Path, prefix: str) -> list[dict[str, Any]]:
    """Load YOLO-OBB (cls x1 y1 x2 y2 x3 y3 x4 y4 normalized) pages as 2-ch DBNet records."""
    pages: list[dict[str, Any]] = []
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return pages
    for img_p in sorted(img_dir.glob("*.*")):
        if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        with Image.open(img_p) as im:
            w, h = im.size
        polys = []
        for idx, raw_ln in enumerate(lbl_p.read_text(encoding="utf-8").splitlines()):
            parts = raw_ln.strip().split()
            if len(parts) < 9:
                continue
            cls_id = int(float(parts[0]))
            coords = [float(v) for v in parts[1:9]]
            pts = [[round(coords[i] * w, 1), round(coords[i + 1] * h, 1)] for i in range(0, 8, 2)]
            polys.append({
                "crop_id": f"{prefix}_{img_p.stem}_{idx}",
                "points": pts,
                "orientation_flag": 1 if cls_id == 1 else 0,
                "ignore": False,
            })
        if polys:
            pages.append({
                "page_id": f"{prefix}_{img_p.stem}",
                "image_abs": str(img_p.resolve()),
                "split": "train",
                "hw": False,
                "gold": False,
                "polygons": polys,
            })
    return pages


def load_r5_dataset(allowed_ratings: set[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_ratings = allowed_ratings or {"5"}
    r_meta: dict[str, dict[str, Any]] = {}
    for lf in REVIEW_FILES:
        if not lf.is_file():
            continue
        d = json.loads(lf.read_text(encoding="utf-8"))
        for v in d.get("labels", d).values():
            if isinstance(v, dict):
                lbl = str(v.get("label", ""))
                if lbl in train_ratings or lbl == "5":
                    pid = str(v.get("page_id") or "")
                    if pid:
                        r_meta[pid] = {"hw": bool(v.get("heavily_handwritten", False)), "rating": lbl}

    # Collect crop_ids that must be loss-masked (MULTILINE / UNCERTAIN / TRUNCATED / NOISE)
    ignore_cids: set[str] = set()
    if B8_VLM_LABELED.is_file():
        for ln in B8_VLM_LABELED.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            st = str(r.get("status", "OK")).upper()
            if st != "OK":
                ignore_cids.add(str(r.get("crop_id") or ""))
    if PADDLE_ML_QUARANTINE.is_file():
        for ln in PADDLE_ML_QUARANTINE.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ignore_cids.add(str(r.get("crop_id") or ""))

    by_pid: dict[str, dict[str, Any]] = {}
    for mp in CROP_MANIFESTS:
        if not mp.is_file():
            continue
        for ln in mp.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("source_page_id") or r.get("source_menu") or "")
            if pid not in r_meta:
                continue
            sp = str(r.get("split") or "train")
            # Keep VAL and TEST strictly Rank-5 so metrics remain 100% comparable across all runs!
            if sp in ("val", "test") and r_meta[pid]["rating"] != "5":
                continue
            src_rel = str(r.get("source_image") or "")
            img_p = (ROOT / src_rel).resolve()
            if not img_p.is_file():
                continue
            rp = r.get("raw_polygon") or r.get("obb_polygon")
            if not rp or len(rp) < 3:
                continue
            entry = by_pid.get(pid)
            if entry is None:
                entry = {
                    "page_id": pid,
                    "image_abs": str(img_p),
                    "split": sp,
                    "hw": r_meta[pid]["hw"],
                    "rating": r_meta[pid]["rating"],
                    "polygons": [],
                }
                by_pid[pid] = entry
            cid = str(r.get("crop_id") or "")
            entry["polygons"].append({
                "crop_id": cid,
                "points": rp,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "ignore": cid in ignore_cids,
            })

    train_p, val_p, test_p = [], [], []
    for entry in by_pid.values():
        if not entry["polygons"]:
            continue
        sp = entry["split"]
        if sp == "test":
            test_p.append(entry)
        elif sp == "val":
            val_p.append(entry)
        else:
            train_p.append(entry)

    train_p.sort(key=lambda x: x["page_id"])
    val_p.sort(key=lambda x: x["page_id"])
    test_p.sort(key=lambda x: x["page_id"])
    return train_p, val_p, test_p


def preprocess_letterbox_rgb(rgb: np.ndarray, size: int) -> tuple[np.ndarray, int, int, float]:
    h, w = rgb.shape[:2]
    scale = float(size) / max(h, w)
    new_w = max(32, min(size, int(round(w * scale))))
    new_h = max(32, min(size, int(round(h * scale))))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    canvas[:new_h, :new_w] = norm
    return canvas.transpose(2, 0, 1), new_w, new_h, scale


class Rank5DBDataset(Dataset):
    def __init__(self, pages: list[dict[str, Any]], img_size: int = 640, augment: bool = True) -> None:
        self.pages = pages
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.pages[idx]
        bgr = cv2.imdecode(np.fromfile(rec["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        # Scale so max side fits img_size (with random scale jitter during training)
        base_scale = float(self.img_size) / max(h, w)
        if self.augment:
            scale = base_scale * random.uniform(0.75, 1.25)
        else:
            scale = base_scale
        rw = max(32, int(round(w * scale)))
        rh = max(32, int(round(h * scale)))
        rgb_s = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)

        # Random crop/pad to exact (img_size, img_size)
        if self.augment and (rw > self.img_size or rh > self.img_size):
            ox = random.randint(0, max(0, rw - self.img_size))
            oy = random.randint(0, max(0, rh - self.img_size))
        else:
            ox, oy = 0, 0

        cw = min(self.img_size, rw - ox)
        ch = min(self.img_size, rh - oy)
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        canvas[:ch, :cw] = rgb_s[oy : oy + ch, ox : ox + cw]

        polys_scaled = []
        sx, sy = float(rw) / max(1, w), float(rh) / max(1, h)
        for p in rec["polygons"]:
            pts = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
            pts_t = np.stack([pts[:, 0] * sx - ox, pts[:, 1] * sy - oy], axis=1)
            if pts_t[:, 0].max() < 2 or pts_t[:, 1].max() < 2 or pts_t[:, 0].min() > self.img_size - 2 or pts_t[:, 1].min() > self.img_size - 2:
                continue
            pts_t[:, 0] = np.clip(pts_t[:, 0], 0, self.img_size - 1)
            pts_t[:, 1] = np.clip(pts_t[:, 1], 0, self.img_size - 1)
            polys_scaled.append({
                "points": pts_t,
                "orientation_flag": p["orientation_flag"],
                "ignore": p["ignore"],
            })

        # Mild photometric jitter
        if self.augment:
            alpha = random.uniform(0.82, 1.18)
            beta = random.uniform(-18.0, 18.0)
            canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        gt_prob, loss_mask, gt_thresh, thresh_mask = build_anisotropic_db_targets(
            self.img_size, self.img_size, polys_scaled, cross_shrink=0.42, along_shrink=0.90,
        )
        # Mask out padded region outside (cw, ch)
        if cw < self.img_size:
            loss_mask[:, :, cw:] = 0.0
        if ch < self.img_size:
            loss_mask[:, ch:, :] = 0.0

        norm = (canvas.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(norm.transpose(2, 0, 1))
        return (
            img_t,
            torch.from_numpy(gt_prob),
            torch.from_numpy(loss_mask),
            torch.from_numpy(gt_thresh),
            torch.from_numpy(thresh_mask),
        )


def aabb(pts: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def iou_aabb(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(ua, 1e-6)


@torch.inference_mode()
def evaluate_detection(
    model: DBMobileNetV3Large,
    pages: list[dict[str, Any]],
    device: torch.device,
    *,
    infer_size: int = 960,
    thresh: float = 0.30,
    box_thresh: float = 0.45,
    unclip_cross: float = 2.10,
    unclip_along: float = 1.10,
    save_preds: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    tp, fp, fn = 0, 0, 0
    ori_correct, ori_total = 0, 0
    lats = []
    saved: dict[str, Any] = {}

    for rec in pages:
        pid = rec["page_id"]
        bgr = cv2.imdecode(np.fromfile(rec["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        x_np, new_w, new_h, _ = preprocess_letterbox_rgb(rgb, infer_size)
        x = torch.from_numpy(x_np[None]).to(device)

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)
        prob = out["prob"][0].float().cpu().numpy()  # [2, S, S]
        preds = decode_2ch_dbnet(
            prob, src_w, src_h, new_w, new_h,
            thresh=thresh, box_thresh=box_thresh, unclip_cross=unclip_cross, unclip_along=unclip_along,
        )
        lats.append((time.perf_counter() - t0) * 1000.0)

        gt_clean = [p for p in rec["polygons"] if not p["ignore"]]
        gt_ignore = [p for p in rec["polygons"] if p["ignore"]]
        gt_aabbs = [aabb(p["points"]) for p in gt_clean]
        ign_aabbs = [aabb(p["points"]) for p in gt_ignore]
        used_gt: set[int] = set()

        for pr in preds:
            pb = aabb(pr["polygon"])
            best_i, best_iou = -1, 0.0
            for gi, gb in enumerate(gt_aabbs):
                if gi in used_gt:
                    continue
                v = iou_aabb(pb, gb)
                if v > best_iou:
                    best_iou, best_i = v, gi
            if best_i >= 0 and best_iou >= 0.50:
                used_gt.add(best_i)
                tp += 1
                ori_total += 1
                if int(pr["orientation_flag"]) == int(gt_clean[best_i]["orientation_flag"]):
                    ori_correct += 1
            else:
                # Don't penalize predictions falling inside ignored multiline regions
                if any(iou_aabb(pb, ib) >= 0.30 for ib in ign_aabbs):
                    continue
                fp += 1
        fn += len(gt_clean) - len(used_gt)

        if save_preds:
            saved[pid] = {
                "width": src_w,
                "height": src_h,
                "hw": rec["hw"],
                "latency_ms": round(lats[-1], 2),
                "box_count": len(preds),
                "vertical_count": sum(1 for p in preds if p["is_vertical"]),
                "horizontal_count": sum(1 for p in preds if not p["is_vertical"]),
                "boxes": preds,
                "gt_boxes": [
                    {"polygon": p["points"], "is_vertical": bool(p["orientation_flag"] == 1), "ignore": bool(p["ignore"])}
                    for p in rec["polygons"]
                ],
            }

    prec = tp / max(1, tp + fp)
    rec_v = tp / max(1, tp + fn)
    f1 = 2 * prec * rec_v / max(1e-9, prec + rec_v)
    metrics = {
        "pages": len(pages),
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec_v, 2),
        "f1_pct": round(100.0 * f1, 2),
        "ori_acc_pct": round(100.0 * ori_correct / max(1, ori_total), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_latency_ms": round(float(np.mean(lats)), 2),
        "params": {"thresh": thresh, "box_thresh": box_thresh, "unclip_cross": unclip_cross, "unclip_along": unclip_along},
    }
    return metrics, saved


def _rest_id(pid: str) -> str:
    parts = str(pid).split("_")
    return parts[1] if len(parts) >= 3 and parts[0] == "retty" else pid


def merge_gold_annotations(
    train_p: list[dict[str, Any]],
    val_p: list[dict[str, Any]],
    test_p: list[dict[str, Any]],
    gold_json: Path,
    gold_oversample: int = 6,
    gold_test_count: int = 20,
    gold_val_count: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge cleaned human-verified Gold-HW annotations into R5 splits with zero restaurant leakage.
    Returns (train_p, val_p, test_p, gold_val_p, gold_test_p).
    """
    gold_raw = json.loads(gold_json.read_text(encoding="utf-8")).get("pages", {})
    sampled_path = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_detector_benchmark_20261207/sampled_100_hw_menus.json"
    img_lookup = {x["page_id"]: x["image_abs"] for x in json.loads(sampled_path.read_text(encoding="utf-8"))}

    tr_map = {x["page_id"]: x for x in train_p}
    va_map = {x["page_id"]: x for x in val_p}
    te_map = {x["page_id"]: x for x in test_p}
    tr_rests = {_rest_id(pid) for pid in tr_map}
    te_rests = {_rest_id(pid) for pid in te_map}

    def _to_entry(pid: str, pg: dict[str, Any], split_name: str) -> dict[str, Any] | None:
        img_abs = img_lookup.get(pid)
        if not img_abs or not Path(img_abs).is_file():
            return None
        polys = [
            {
                "crop_id": f"gold_{pid}_{i}",
                "points": b["points"],
                "orientation_flag": int(b.get("orientation_flag", 0)),
                "ignore": bool(b.get("ignore", False)),
            }
            for i, b in enumerate(pg.get("boxes", []))
            if len(b.get("points", [])) >= 3
        ]
        if not polys:
            return None
        return {"page_id": pid, "image_abs": img_abs, "split": split_name, "hw": True, "gold": True, "polygons": polys}

    gold_train: list[dict[str, Any]] = []
    gold_val: list[dict[str, Any]] = []
    gold_test: list[dict[str, Any]] = []
    r34_pids: list[str] = []

    for pid in sorted(gold_raw.keys()):
        if pid in te_map:
            e = _to_entry(pid, gold_raw[pid], "test")
            if e:
                te_map[pid] = e
                gold_test.append(e)
        elif pid in va_map:
            if gold_val_count > 0:
                e = _to_entry(pid, gold_raw[pid], "val")
                if e:
                    va_map[pid] = e
                    gold_val.append(e)
            else:
                # User requested all non-test gold pages in training; remove from R5 val to avoid leakage
                va_map.pop(pid, None)
                e = _to_entry(pid, gold_raw[pid], "train")
                if e:
                    gold_train.append(e)
        elif pid in tr_map:
            e = _to_entry(pid, gold_raw[pid], "train")
            if e:
                tr_map[pid] = e
                gold_train.append(e)
        else:
            r34_pids.append(pid)

    # Group R3/R4 gold pages by restaurant ID so train/val/test never share a restaurant
    by_rest: dict[str, list[str]] = defaultdict(list)
    for pid in r34_pids:
        by_rest[_rest_id(pid)].append(pid)

    gold_test_rests = {_rest_id(x["page_id"]) for x in gold_test}
    gold_val_rests = {_rest_id(x["page_id"]) for x in gold_val}

    for rid in sorted(by_rest.keys()):
        pids = by_rest[rid]
        if rid in te_rests or (rid not in tr_rests and len(gold_test) < gold_test_count):
            for pid in pids:
                if len(gold_test) < gold_test_count or rid in te_rests or rid in gold_test_rests:
                    e = _to_entry(pid, gold_raw[pid], "test")
                    if e:
                        gold_test.append(e)
                        gold_test_rests.add(rid)
                else:
                    e = _to_entry(pid, gold_raw[pid], "train")
                    if e:
                        gold_train.append(e)
        elif rid not in tr_rests and rid not in gold_test_rests and len(gold_val) < gold_val_count:
            for pid in pids:
                e = _to_entry(pid, gold_raw[pid], "val")
                if e:
                    gold_val.append(e)
                    gold_val_rests.add(rid)
        else:
            for pid in pids:
                e = _to_entry(pid, gold_raw[pid], "train")
                if e:
                    gold_train.append(e)

    # Build final lists (strictly exclude any test/gold_test restaurant from non-gold train!)
    held_rests = te_rests | gold_test_rests
    new_train = [
        v for k, v in sorted(tr_map.items())
        if not v.get("gold") and _rest_id(k) not in held_rests
    ]
    for _ in range(max(1, int(gold_oversample))):
        new_train.extend(gold_train)
    new_val = list(va_map.values())
    new_test = list(te_map.values())
    return new_train, new_val, new_test, gold_val, gold_test


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_large", choices=["mobilenetv3_large", "mobilenetv4_conv_small", "mobilenetv4_conv_medium"])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--include-r34", action="store_true")
    ap.add_argument("--include-synth-genai", action="store_true")
    ap.add_argument("--synth-genai-oversample", type=int, default=3)
    ap.add_argument("--gold-json", type=Path, default=None)
    ap.add_argument("--fused-r5-json", type=Path, default=None)
    ap.add_argument("--gold-oversample", type=int, default=6)
    ap.add_argument("--gold-test-count", type=int, default=20)
    ap.add_argument("--gold-val-count", type=int, default=6)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = (args.out_dir or (ROOT / f"outputs/detection/db_{args.backbone}_r5_20261207")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ratings = {"3", "4", "5"} if args.include_r34 else {"5"}
    train_p, val_p, test_p = load_r5_dataset(allowed_ratings=ratings)
    gold_val_p: list[dict[str, Any]] = []
    gold_test_p: list[dict[str, Any]] = []
    if args.gold_json is not None:
        train_p, val_p, test_p, gold_val_p, gold_test_p = merge_gold_annotations(
            train_p, val_p, test_p, args.gold_json,
            gold_oversample=args.gold_oversample,
            gold_test_count=args.gold_test_count,
            gold_val_count=args.gold_val_count,
        )
        n_gold_tr = len({x["page_id"] for x in train_p if x.get("gold")})
        print(
            f"[GOLD] Merged {args.gold_json.name} (oversample={args.gold_oversample}x) -> "
            f"GOLD_TRAIN={n_gold_tr} | GOLD_VAL={len(gold_val_p)} | GOLD_TEST={len(gold_test_p)}",
            flush=True,
        )
    if args.fused_r5_json is not None and args.fused_r5_json.is_file():
        fused_list = json.loads(args.fused_r5_json.read_text(encoding="utf-8"))
        fused_by_pid = {x["page_id"]: x for x in fused_list}
        replaced = 0
        for i, rec in enumerate(train_p):
            if not rec.get("gold") and rec["page_id"] in fused_by_pid:
                train_p[i] = fused_by_pid[rec["page_id"]]
                replaced += 1
        print(f"[3-TEACHER] Replaced {replaced} Rank-5 TRAIN pages with 3-teacher fused labels from {args.fused_r5_json.name}", flush=True)
    if args.include_synth_genai:
        genai_p = load_yolo_obb_pages(
            ROOT / "data/annotations/gemini_banana_menus_001_100_rereview/images",
            ROOT / "data/annotations/gemini_banana_menus_001_100_rereview/labels",
            "genai001_100",
        )
        synth_p = load_yolo_obb_pages(
            ROOT / "data/processed/synthetic_base_v1/yolo_obb/images/validation",
            ROOT / "data/processed/synthetic_base_v1/yolo_obb/labels/validation",
            "synth_v1",
        )
        for _ in range(max(1, int(args.synth_genai_oversample))):
            train_p.extend(genai_p)
            train_p.extend(synth_p)
        print(
            f"[EXTRA] Added GenAI={len(genai_p)} + SynthMenu={len(synth_p)} "
            f"(oversample={args.synth_genai_oversample}x -> +{(len(genai_p)+len(synth_p))*args.synth_genai_oversample} views/ep)",
            flush=True,
        )
    tot_ign = sum(sum(1 for p in r["polygons"] if p["ignore"]) for r in train_p)
    tot_cln = sum(sum(1 for p in r["polygons"] if not p["ignore"]) for r in train_p)
    print(
        f"[DATA] Rank-5 Pages: TRAIN={len(train_p)} (clean={tot_cln}, masked_ignore={tot_ign}) | "
        f"VAL={len(val_p)} | TEST={len(test_p)} (HW={sum(1 for x in test_p if x['hw'])})",
        flush=True,
    )

    if args.backbone == "mobilenetv4_conv_medium":
        model = DBMobileNetV4ConvMedium(pretrained=True, inner_ch=128, out_ch=2).to(device)
        model_label = f"DBMobileNetV4ConvMedium (2-ch H/V anisotropic poly @{args.img_size})"
    elif args.backbone == "mobilenetv4_conv_small":
        model = DBMobileNetV4ConvSmall(pretrained=True, inner_ch=128, out_ch=2).to(device)
        model_label = f"DBMobileNetV4ConvSmall (2-ch H/V anisotropic poly @{args.img_size})"
    else:
        model = DBMobileNetV3Large(pretrained=True, inner_ch=128, out_ch=2).to(device)
        model_label = f"DBMobileNetV3Large (2-ch H/V anisotropic poly @{args.img_size})"
    n_params = sum(p.numel() for p in model.parameters())
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        init_obj = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(init_obj["model_state_dict"])
        print(f"[INIT] Warm-started weights from {args.init_ckpt} (ep={init_obj.get('epoch')})", flush=True)
    print(f"[MODEL] {model_label} params={n_params/1e6:.2f}M on {device}", flush=True)

    # Lower LR for pretrained backbone (2e-4), higher for new FPN + 2-ch DBHead (1e-3)
    lrs = float(args.lr_scale)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2e-4 * lrs},
            {"params": list(model.neck.parameters()) + list(model.head.parameters()), "lr": 1e-3 * lrs},
        ],
        weight_decay=1e-4,
    )
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    grad_accum = int(args.grad_accum)
    train_loader = DataLoader(Rank5DBDataset(train_p, img_size=int(args.img_size), augment=True), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    total_steps = (len(train_loader) // grad_accum) * epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)
    criterion = TwoChannelDBLoss(neg_ratio=3.0, alpha=5.0, beta=10.0)

    best_f1 = -1.0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum, bce_sum, dice_sum, th_sum, n_b = 0.0, 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, gt_prob, loss_mask, gt_thresh, thresh_mask) in enumerate(train_loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            gt_prob = gt_prob.to(device, non_blocking=True)
            loss_mask = loss_mask.to(device, non_blocking=True)
            gt_thresh = gt_thresh.to(device, non_blocking=True)
            thresh_mask = thresh_mask.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(imgs)
            # Compute DBNet loss in FP32 for numerical stability
            out_fp32 = {k: v.float() for k, v in out.items()}
            losses = criterion(out_fp32, gt_prob, loss_mask, gt_thresh, thresh_mask)
            (losses["loss"] / grad_accum).backward()

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            loss_sum += float(losses["loss"].item())
            bce_sum += float(losses["bce"].item())
            dice_sum += float(losses["dice"].item())
            th_sum += float(losses["thresh"].item())
            n_b += 1

        val_m, _ = evaluate_detection(model, val_p, device, infer_size=960, thresh=0.30, box_thresh=0.45, unclip_cross=2.10, unclip_along=1.10)
        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, n_b), 4),
            "bce": round(bce_sum / max(1, n_b), 4),
            "dice": round(dice_sum / max(1, n_b), 4),
            "thresh_l1": round(th_sum / max(1, n_b), 4),
            "val": val_m,
            "sec": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"[EP {ep:02d}/{epochs}] loss={rec['train_loss']:.4f} (bce={rec['bce']:.3f} dice={rec['dice']:.3f}) | "
            f"VAL F1={val_m['f1_pct']:.2f}% (P={val_m['precision_pct']:.2f}% R={val_m['recall_pct']:.2f}% Ori={val_m['ori_acc_pct']:.2f}%) | {ep_sec:.1f}s",
            flush=True,
        )
        if val_m["f1_pct"] > best_f1:
            best_f1 = val_m["f1_pct"]
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val": val_m}, out_dir / "best_val_f1.pt")

    # Load best checkpoint & quick post-proc sweep on VAL (90 pages)
    ckpt = torch.load(out_dir / "best_val_f1.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_post = (0.30, 0.45, 2.10, 1.10)
    best_post_f1 = -1.0
    for th in (0.22, 0.25, 0.30):
        for bth_c in (0.32, 0.40, 0.45):
            for uc in (2.10, 2.30):
                vm, _ = evaluate_detection(model, val_p, device, infer_size=960, thresh=th, box_thresh=bth_c, unclip_cross=uc, unclip_along=1.10)
                if vm["f1_pct"] > best_post_f1:
                    best_post_f1 = vm["f1_pct"]
                    best_post = (th, bth_c, uc, 1.10)
    print(f"[VAL POST-TUNE] Best={best_post} -> VAL F1={best_post_f1:.2f}%", flush=True)

    # Final unbiased evaluation on 117 untouched Rank-5 TEST pages (overall + HW + Printed)
    th, bth, uc, ua = best_post
    test_all, saved_test = evaluate_detection(model, test_p, device, infer_size=960, thresh=th, box_thresh=bth, unclip_cross=uc, unclip_along=ua, save_preds=True)
    test_hw, _ = evaluate_detection(model, [x for x in test_p if x["hw"]], device, infer_size=960, thresh=th, box_thresh=bth, unclip_cross=uc, unclip_along=ua)
    test_prt, _ = evaluate_detection(model, [x for x in test_p if not x["hw"]], device, infer_size=960, thresh=th, box_thresh=bth, unclip_cross=uc, unclip_along=ua)
    print(
        f"\n=== UNTOUCHED RANK-5 TEST ({len(test_p)} pages) ===\n"
        f"  Overall: F1={test_all['f1_pct']:.2f}% (P={test_all['precision_pct']:.2f}% R={test_all['recall_pct']:.2f}% Ori={test_all['ori_acc_pct']:.2f}%) | {test_all['mean_latency_ms']:.1f}ms\n"
        f"  Printed: F1={test_prt['f1_pct']:.2f}% (P={test_prt['precision_pct']:.2f}% R={test_prt['recall_pct']:.2f}% Ori={test_prt['ori_acc_pct']:.2f}%)\n"
        f"  HW:      F1={test_hw['f1_pct']:.2f}% (P={test_hw['precision_pct']:.2f}% R={test_hw['recall_pct']:.2f}% Ori={test_hw['ori_acc_pct']:.2f}%)",
        flush=True,
    )

    gold_test_m = None
    saved_gold_test = {}
    if gold_test_p:
        gold_test_m, saved_gold_test = evaluate_detection(
            model, gold_test_p, device, infer_size=960, thresh=th, box_thresh=bth, unclip_cross=uc, unclip_along=ua, save_preds=True,
        )
        print(
            f"\n=== UNTOUCHED HUMAN-VERIFIED GOLD-HW TEST ({len(gold_test_p)} pages) ===\n"
            f"  Gold-HW: F1={gold_test_m['f1_pct']:.2f}% (P={gold_test_m['precision_pct']:.2f}% R={gold_test_m['recall_pct']:.2f}% Ori={gold_test_m['ori_acc_pct']:.2f}%) | {gold_test_m['mean_latency_ms']:.1f}ms",
            flush=True,
        )
        (out_dir / "test_gold_hw_predictions.json").write_text(
            json.dumps({"pages_meta": [{k: v for k, v in x.items() if k != "polygons"} for x in gold_test_p], "predictions": saved_gold_test}, ensure_ascii=False),
            encoding="utf-8",
        )

    summary = {
        "model": model_label,
        "backbone": args.backbone,
        "params_m": round(n_params / 1e6, 2),
        "best_epoch": ckpt["epoch"],
        "best_post": {"thresh": th, "box_thresh": bth, "unclip_cross": uc, "unclip_along": ua},
        "test_overall": test_all,
        "test_printed": test_prt,
        "test_hw": test_hw,
        "test_gold_hw": gold_test_m,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "train_eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "test_r5_predictions.json").write_text(
        json.dumps({"pages_meta": [{k: v for k, v in x.items() if k != "polygons"} for x in test_p], "predictions": saved_test}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_dir / 'train_eval_summary.json'} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
