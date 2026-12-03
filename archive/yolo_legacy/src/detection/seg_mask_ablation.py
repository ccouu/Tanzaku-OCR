"""Train-calibrated raw-mask + morphological closing ablation, 39-line OCR audit & 240-page HTML review builder.

Authorized inference/postprocessing follow-up for `stage2_seg_l1_v01`.
Preserves original reports, `review/index.html`, checkpoints, and running services untouched.
All new artifacts are written under `outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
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

from archive.yolo_legacy.src.detection.seg_eval import (
    DEFAULT_STEP1000_CKPT,
    DEFAULT_V5_OBB_CKPT,
    _levenshtein,
    _load_frozen_step1000,
    _match_prf1,
    _poly_mask_iou,
    _predict_v5_obb,
    _sha256_file,
)
from archive.yolo_legacy.src.detection.seg_mask_postproc import (
    SUPPORTED_KERNELS,
    extract_retina_instance_masks,
    measure_polygon_curvature,
    process_page_instance_masks,
)
from src.detection.seg_polygons import rectify_curved_line_strip, smooth_line_polygon
from src.recognition.long_line_inference import predict_long


EXP_DIR = ROOT / "outputs/detection/experiments/stage2_seg_l1_v01"
DEFAULT_SEG_CKPT = EXP_DIR / "colab_stage/downloads/seg_l1_v01/best.pt"
DEFAULT_TEACHER_JSONL = EXP_DIR / "colab_stage/downloads/teacher_annotations/pages_annotated.jsonl"
DEFAULT_INVENTORY_JSONL = ROOT / "data/processed/detection/stage2_seg_l1_v01/pages_inventory.jsonl"
DEFAULT_OUT_DIR = EXP_DIR / "mask_closing_review"


def _round_poly(pts: Any, ndigits: int = 1) -> list[list[float]]:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return [[round(float(x), ndigits), round(float(y), ndigits)] for x, y in arr]


def _predict_seg_raw_once(model: YOLO, img_bgr: np.ndarray, imgsz: int = 1024, conf: float = 0.25) -> tuple[list[dict[str, Any]], float]:
    h, w = img_bgr.shape[:2]
    t0 = time.perf_counter()
    res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=0.45, retina_masks=True, verbose=False)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    if not res:
        return [], lat_ms
    return extract_retina_instance_masks(res[0], h, w), lat_ms


def _summarize_prf1(agg: dict[str, Any]) -> dict[str, Any]:
    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(float(np.mean(agg["ious"])), 4) if agg["ious"] else 0.0,
    }


def _save_instance_diagnostic_pngs(
    img_bgr: np.ndarray,
    rgb_pil: Image.Image,
    raw_mask: np.ndarray,
    closed_mask: np.ndarray,
    raw_env: dict[str, Any],
    closed_env: dict[str, Any],
    class_id: int,
    out_dir: Path,
    prefix: str,
) -> dict[str, str]:
    """Save compact lossless PNG zoomed mask/component comparison + rectified H=64 strips before/after."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = img_bgr.shape[:2]
    union = (raw_mask > 0) | (closed_mask > 0)
    ys, xs = np.nonzero(union)
    if len(ys) == 0:
        return {}
    pad = 16
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    crop_src = img_bgr[y0:y1, x0:x1].copy()
    r_sub = raw_mask[y0:y1, x0:x1]
    c_sub = closed_mask[y0:y1, x0:x1]

    # Panel 1: Source crop with colored connected components of raw mask
    p_raw = crop_src.copy()
    num_l, labels = cv2.connectedComponents(r_sub.astype(np.uint8), connectivity=8)
    palette = [(0, 220, 255), (255, 80, 220), (80, 255, 120), (80, 160, 255), (255, 220, 40)]
    for k in range(1, num_l):
        col = palette[(k - 1) % len(palette)]
        p_raw[labels == k] = (0.55 * p_raw[labels == k] + 0.45 * np.array(col)).astype(np.uint8)

    # Panel 2: Closed mask (green = retained raw, red = newly closed gap pixels)
    p_cls = crop_src.copy()
    added = (c_sub > 0) & (r_sub == 0)
    p_cls[r_sub > 0] = (0.60 * p_cls[r_sub > 0] + 0.40 * np.array([50, 220, 80])).astype(np.uint8)
    p_cls[added] = (0.30 * p_cls[added] + 0.70 * np.array([40, 60, 255])).astype(np.uint8)
    if closed_env.get("valid") and closed_env.get("envelope_polygon") is not None:
        ep = np.asarray(closed_env["envelope_polygon"], dtype=np.float64) - np.array([x0, y0])
        cv2.polylines(p_cls, [np.round(ep).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1)

    # Stack panels with 4px separator, lossless PNG
    sep = np.full((p_raw.shape[0], 4, 3), 40, dtype=np.uint8)
    comp_vis = np.hstack([crop_src, sep, p_raw, sep, p_cls])
    comp_path = out_dir / f"{prefix}_mask.png"
    cv2.imwrite(str(comp_path), comp_vis)

    rels = {"mask_compare_png": f"assets/instances/{comp_path.name}"}
    if raw_env.get("valid") and raw_env.get("envelope_polygon") is not None:
        st_b = rectify_curved_line_strip(rgb_pil, raw_env["envelope_polygon"], orientation_flag=class_id, target_h=64)["strip"]
        p_b = out_dir / f"{prefix}_strip_before.png"
        st_b.save(p_b, format="PNG")
        rels["strip_before_png"] = f"assets/instances/{p_b.name}"
    if closed_env.get("valid") and closed_env.get("envelope_polygon") is not None:
        st_a = rectify_curved_line_strip(rgb_pil, closed_env["envelope_polygon"], orientation_flag=class_id, target_h=64)["strip"]
        p_a = out_dir / f"{prefix}_strip_after.png"
        st_a.save(p_a, format="PNG")
        rels["strip_after_png"] = f"assets/instances/{p_a.name}"
    return rels


def _evaluate_kernels_on_pages(
    pages: list[dict[str, Any]],
    seg_model: YOLO,
    teacher_by_page: dict[str, dict[str, Any]],
    imgsz: int = 1024,
) -> dict[str, Any]:
    """Run YOLO11n-seg ONCE per page and evaluate all 4 closing kernels reusing exact raw masks."""
    kernel_stats: dict[str, dict[str, Any]] = {}
    for k in SUPPORTED_KERNELS:
        kernel_stats[k] = {
            "instances": 0,
            "empty_masks": 0,
            "native_retina_matches": 0,
            "disconnected_before": 0,
            "disconnected_after": 0,
            "components_before": 0,
            "components_after": 0,
            "holes_before": 0,
            "holes_after": 0,
            "added_px_total": 0,
            "lost_px_total": 0,
            "neighbor_contact_instances": 0,
            "neighbor_blocked_px_total": 0,
            "reverted_closing": 0,
            "area_ratios": [],
            "legacy_xy_vs_raw_ious": [],
            "truly_curved_count": 0,
            "multipoint_gt4_count": 0,
            "postproc_ms_total": 0.0,
            "vs_raw_pp": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            "vs_fitted_pp": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
        }

    for rec in pages:
        pid = rec["page_id"]
        img_bgr = cv2.imread(str(ROOT / rec["normalized_rel_path"]))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        insts, _ = _predict_seg_raw_once(seg_model, img_bgr, imgsz=imgsz)
        t_rec = teacher_by_page.get(pid, {})
        raw_pp = [{"polygon": np.asarray(x["raw_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_rec.get("lines", []) if len(x.get("raw_polygon", [])) >= 3]
        fit_pp = [{"polygon": np.asarray(x["fitted_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_rec.get("lines", []) if len(x.get("fitted_polygon", [])) >= 3]

        for k in SUPPORTED_KERNELS:
            st = kernel_stats[k]
            t0 = time.perf_counter()
            proc = process_page_instance_masks(insts, w, h, kernel_name=k)
            st["postproc_ms_total"] += (time.perf_counter() - t0) * 1000.0
            preds: list[dict[str, Any]] = []
            for p, raw_inst in zip(proc, insts):
                st["instances"] += 1
                if p["is_empty_mask"]:
                    st["empty_masks"] += 1
                if raw_inst["mapping_meta"].get("native_retina_match"):
                    st["native_retina_matches"] += 1
                cl = p["closing"]
                st["components_before"] += cl["before"]["num_components"]
                st["components_after"] += cl["after"]["num_components"]
                if cl["before"]["num_components"] > 1:
                    st["disconnected_before"] += 1
                if cl["after"]["num_components"] > 1:
                    st["disconnected_after"] += 1
                st["holes_before"] += cl["before"]["num_holes"]
                st["holes_after"] += cl["after"]["num_holes"]
                st["added_px_total"] += cl["added_px"]
                st["lost_px_total"] += cl["lost_px"]
                if cl["neighbor_contact_px"] > 0:
                    st["neighbor_contact_instances"] += 1
                st["neighbor_blocked_px_total"] += cl["neighbor_blocked_px"]
                if cl["reverted"]:
                    st["reverted_closing"] += 1
                st["area_ratios"].append(float(cl["area_ratio"]))
                st["legacy_xy_vs_raw_ious"].append(float(p["legacy_xy_vs_raw_mask_iou"]))

                env = p["envelope"]
                if env["valid"] and env["envelope_polygon"] is not None:
                    if env["curvature"]["is_truly_curved"]:
                        st["truly_curved_count"] += 1
                    if env["curvature"]["vertex_count"] > 4:
                        st["multipoint_gt4_count"] += 1
                    preds.append({"polygon": np.asarray(env["envelope_polygon"], dtype=np.float64), "class_id": p["class_id"], "conf": p["conf"]})

            if raw_pp:
                m_r = _match_prf1(preds, raw_pp, iou_thresh=0.50)
                st["vs_raw_pp"]["tp"] += m_r["tp"]
                st["vs_raw_pp"]["fp"] += m_r["fp"]
                st["vs_raw_pp"]["fn"] += m_r["fn"]
                st["vs_raw_pp"]["ious"].extend(m_r["ious"])
            if fit_pp:
                m_f = _match_prf1(preds, fit_pp, iou_thresh=0.50)
                st["vs_fitted_pp"]["tp"] += m_f["tp"]
                st["vs_fitted_pp"]["fp"] += m_f["fp"]
                st["vs_fitted_pp"]["fn"] += m_f["fn"]
                st["vs_fitted_pp"]["ious"].extend(m_f["ious"])

    summary: dict[str, Any] = {}
    for k, st in kernel_stats.items():
        n_inst = max(1, st["instances"])
        summary[k] = {
            "instances": st["instances"],
            "empty_masks": st["empty_masks"],
            "native_retina_match_rate": round(st["native_retina_matches"] / n_inst, 4),
            "disconnected_before": st["disconnected_before"],
            "disconnected_after": st["disconnected_after"],
            "disconnected_repaired": st["disconnected_before"] - st["disconnected_after"],
            "components_before": st["components_before"],
            "components_after": st["components_after"],
            "holes_before": st["holes_before"],
            "holes_after": st["holes_after"],
            "added_px_total": st["added_px_total"],
            "lost_px_total": st["lost_px_total"],
            "mean_area_ratio": round(float(np.mean(st["area_ratios"])), 4) if st["area_ratios"] else 1.0,
            "neighbor_contact_instances": st["neighbor_contact_instances"],
            "neighbor_blocked_px_total": st["neighbor_blocked_px_total"],
            "reverted_closing": st["reverted_closing"],
            "mean_legacy_xy_vs_raw_mask_iou": round(float(np.mean(st["legacy_xy_vs_raw_ious"])), 4) if st["legacy_xy_vs_raw_ious"] else 0.0,
            "truly_curved_count": st["truly_curved_count"],
            "truly_curved_rate": round(st["truly_curved_count"] / n_inst, 4),
            "multipoint_gt4_count": st["multipoint_gt4_count"],
            "multipoint_gt4_rate": round(st["multipoint_gt4_count"] / n_inst, 4),
            "mean_postproc_ms_per_page": round(st["postproc_ms_total"] / max(1, len(pages)), 2),
            "teacher_agreement_vs_raw_pp": _summarize_prf1(st["vs_raw_pp"]),
            "teacher_agreement_vs_fitted_pp": _summarize_prf1(st["vs_fitted_pp"]),
        }
    return summary


def _build_html_app(out_dir: Path) -> Path:
    html_code = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>stage2_seg_l1_v01 — Same-Menu PP-OCR & Raw-Mask Closing Review (All 240 Val/Test Pages)</title>
<style>
  :root { --bg:#0f1115; --card:#171a21; --border:#2a2f3a; --text:#e8ecf2; --muted:#9aa4b2; --accent:#4ea1ff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 20px; border-bottom:1px solid var(--border); background:#13161c; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
  header h1 { margin:0; font-size:17px; }
  .pill { font-size:12px; padding:3px 8px; border-radius:999px; background:#232834; color:#cfe2ff; border:1px solid #354156; }
  .layout { display:grid; grid-template-columns:320px 1fr 340px; height:calc(100vh - 58px); }
  .sidebar { border-right:1px solid var(--border); overflow-y:auto; padding:12px; background:#14171e; }
  .inspector { border-left:1px solid var(--border); overflow-y:auto; padding:12px; background:#14171e; }
  .viewer { display:flex; flex-direction:column; overflow:hidden; background:#0b0d10; }
  .toolbar { padding:8px 12px; border-bottom:1px solid var(--border); background:#171a21; display:flex; flex-wrap:wrap; gap:8px; align-items:center; font-size:12px; }
  .layer-btn { display:inline-flex; align-items:center; gap:5px; padding:4px 8px; border-radius:6px; border:1px solid var(--border); background:#1e232d; color:var(--text); cursor:pointer; user-select:none; }
  .layer-btn input { margin:0; }
  .swatch { width:10px; height:10px; border-radius:2px; display:inline-block; }
  .stage-wrap { flex:1; position:relative; overflow:auto; display:flex; align-items:flex-start; justify-content:center; padding:12px; }
  .canvas-box { position:relative; transform-origin:top left; }
  .canvas-box img { display:block; user-select:none; pointer-events:none; }
  .canvas-box svg { position:absolute; top:0; left:0; width:100%; height:100%; }
  .page-item { padding:8px 10px; border:1px solid var(--border); border-radius:6px; margin-bottom:6px; cursor:pointer; background:#191d26; font-size:12px; }
  .page-item.active { border-color:var(--accent); background:#1d283a; }
  .page-item .meta { color:var(--muted); font-size:11px; margin-top:3px; display:flex; flex-wrap:wrap; gap:6px; }
  .badge { padding:1px 5px; border-radius:4px; font-size:10px; background:#272d3b; color:#d7e1ef; }
  .badge.warn { background:#4b2323; color:#ffb4b4; }
  .badge.ok { background:#1c3d2b; color:#9df2bc; }
  .badge.orig { background:#3b3117; color:#ffe08a; }
  .filters { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-bottom:10px; }
  select, input[type="text"], button { background:#1d222c; color:var(--text); border:1px solid var(--border); border-radius:5px; padding:5px 7px; font-size:12px; }
  button { cursor:pointer; }
  button:hover { border-color:var(--accent); }
  .pager { display:flex; align-items:center; justify-content:space-between; margin:8px 0; font-size:12px; }
  .card { background:#1a1e28; border:1px solid var(--border); border-radius:6px; padding:10px; margin-bottom:10px; font-size:12px; }
  .card h3 { margin:0 0 6px; font-size:13px; color:#cfe2ff; }
  .kv { display:grid; grid-template-columns:130px 1fr; gap:4px; font-size:11px; }
  .kv .k { color:var(--muted); }
  .diag-img { max-width:100%; border:1px solid var(--border); border-radius:4px; margin-top:6px; image-rendering:pixelated; }
  .strip-img { height:64px; max-width:100%; border:1px solid var(--border); border-radius:4px; margin-top:4px; background:#000; }
  .poly-hit { cursor:pointer; }
  .poly-hit:hover { stroke-width:3 !important; }
</style>
</head>
<body>
<header>
  <div>
    <h1>stage2_seg_l1_v01 — Same-Menu PP-OCR & Raw-Mask Closing Review</h1>
    <div style="font-size:11px;color:#9aa4b2;margin-top:2px;">All 240 locked val/test pages • Synchronized native-coordinate layers • Train-calibrated closing kernel: <strong id="hdr-kernel">...</strong></div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="pill" id="hdr-counts">Loading...</span>
    <button id="btn-zoom-out">-</button>
    <span id="zoom-lbl" style="font-size:12px;min-width:44px;text-align:center;">100%</span>
    <button id="btn-zoom-in">+</button>
    <button id="btn-zoom-fit">Fit</button>
    <button id="btn-zoom-100">1:1 Native</button>
  </div>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <select id="f-split"><option value="all">All Splits</option><option value="val">Val (121)</option><option value="test">Test (119)</option></select>
      <select id="f-prov"><option value="all">All Providers</option><option value="gemini_banana">GenAI Banana</option><option value="retty">Retty</option><option value="tabelog">Tabelog</option></select>
      <select id="f-flag">
        <option value="all">All Pages</option>
        <option value="orig24">Original 24 Review</option>
        <option value="disconnected">Has Disconnected Mask</option>
        <option value="curved">Has True Curve (dev/h>=0.18)</option>
        <option value="unmatched">Has Unmatched GT (39 Audit)</option>
        <option value="excluded">Coverage-Excluded Test Page</option>
      </select>
      <input id="f-search" type="text" placeholder="Search page_id...">
    </div>
    <div class="pager">
      <button id="pg-prev">&laquo; Prev</button>
      <span id="pg-info">Page 1/1</span>
      <button id="pg-next">Next &raquo;</button>
    </div>
    <div id="page-list"></div>
  </aside>

  <main class="viewer">
    <div class="toolbar" id="layer-bar">
      <label class="layer-btn"><input type="checkbox" data-layer="raw_pp"><span class="swatch" style="background:#ff9f1c"></span>Raw PP (<span id="cnt-raw_pp">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="fitted_pp"><span class="swatch" style="background:#ffbf69"></span>Fitted PP (<span id="cnt-fitted_pp">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="v5_obb"><span class="swatch" style="background:#3a86ff"></span>V5 OBB (<span id="cnt-v5_obb">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="legacy_masks_xy"><span class="swatch" style="background:#c77dff"></span>Legacy masks.xy (<span id="cnt-legacy_masks_xy">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="raw_mask_components"><span class="swatch" style="background:#00f5d4"></span>Raw Mask (<span id="cnt-raw_mask_components">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="closed_mask_components" checked><span class="swatch" style="background:#2ec4b6"></span>Closed Mask (<span id="cnt-closed_mask_components">0</span>)</label>
      <label class="layer-btn"><input type="checkbox" data-layer="bounded_envelope" checked><span class="swatch" style="background:#80ed99"></span>Bounded Envelope (<span id="cnt-bounded_envelope">0</span>)</label>
    </div>
    <div class="stage-wrap" id="stage-wrap">
      <div class="canvas-box" id="canvas-box">
        <img id="page-img" alt="menu page">
        <svg id="overlay-svg"></svg>
      </div>
    </div>
  </main>

  <aside class="inspector">
    <div class="card" id="page-meta-card">
      <h3>Page Metadata</h3>
      <div class="kv" id="page-meta-kv"></div>
    </div>
    <div class="card" id="inst-card">
      <h3>Selected SEG Instance</h3>
      <div style="color:#9aa4b2;font-size:11px;margin-bottom:6px;">Click any SEG envelope polygon on the image, or pick a saved diagnostic instance below.</div>
      <div id="inst-detail"></div>
    </div>
    <div class="card" id="diag-list-card">
      <h3>Saved Lossless PNG Diagnostics on This Page</h3>
      <div id="diag-list"></div>
    </div>
  </aside>
</div>

<script src="data/manifest.js"></script>
<script>
(() => {
  const M = window.MASK_REVIEW_MANIFEST;
  document.getElementById("hdr-kernel").textContent = M.frozen_kernel;
  document.getElementById("hdr-counts").textContent = `${M.total_pages} pages (val=${M.val_pages}, test=${M.test_pages}, excluded_cov=${M.coverage_excluded_pages})`;

  const COLORS = {
    raw_pp: "#ff9f1c",
    fitted_pp: "#ffbf69",
    v5_obb: "#3a86ff",
    legacy_masks_xy: "#c77dff",
    raw_mask_components: "#00f5d4",
    closed_mask_components: "#2ec4b6",
    bounded_envelope: "#80ed99",
  };
  let filtered = M.pages.slice();
  let curPageIdx = 0;
  const PER_PAGE = 20;
  let activePageData = null;
  let zoom = 1.0;

  function applyFilters() {
    const sp = document.getElementById("f-split").value;
    const pr = document.getElementById("f-prov").value;
    const fl = document.getElementById("f-flag").value;
    const q = document.getElementById("f-search").value.trim().toLowerCase();
    filtered = M.pages.filter(p => {
      if (sp !== "all" && p.split !== sp) return false;
      if (pr !== "all" && p.provider !== pr) return false;
      if (fl === "orig24" && !p.in_original_24) return false;
      if (fl === "disconnected" && !p.has_disconnected) return false;
      if (fl === "curved" && !p.has_true_curve) return false;
      if (fl === "unmatched" && !p.has_unmatched_gt) return false;
      if (fl === "excluded" && p.coverage_status === "pass") return false;
      if (q && !p.page_id.toLowerCase().includes(q)) return false;
      return true;
    });
    curPageIdx = 0;
    renderList();
    if (filtered.length > 0) loadPage(filtered[0].page_id);
  }

  function renderList() {
    const totalPages = Math.max(1, Math.ceil(filtered.length / PER_PAGE));
    curPageIdx = Math.min(curPageIdx, totalPages - 1);
    document.getElementById("pg-info").textContent = `Page ${curPageIdx + 1}/${totalPages} (${filtered.length})`;
    const list = document.getElementById("page-list");
    list.innerHTML = "";
    const slice = filtered.slice(curPageIdx * PER_PAGE, (curPageIdx + 1) * PER_PAGE);
    for (const p of slice) {
      const el = document.createElement("div");
      el.className = "page-item" + (activePageData && activePageData.page_id === p.page_id ? " active" : "");
      el.innerHTML = `<div><strong>${p.page_id}</strong></div>
        <div class="meta">
          <span class="badge">${p.split}</span>
          <span class="badge">${p.provider}</span>
          ${p.in_original_24 ? '<span class="badge orig">Orig-24</span>' : ''}
          ${p.has_disconnected ? '<span class="badge ok">Disc</span>' : ''}
          ${p.has_true_curve ? '<span class="badge ok">Curve</span>' : ''}
          ${p.has_unmatched_gt ? '<span class="badge warn">Unmatched-GT</span>' : ''}
          ${p.coverage_status !== 'pass' ? '<span class="badge warn">' + p.coverage_status + '</span>' : ''}
        </div>`;
      el.onclick = () => loadPage(p.page_id);
      list.appendChild(el);
    }
  }

  function setZoom(z) {
    zoom = Math.max(0.15, Math.min(4.0, z));
    document.getElementById("zoom-lbl").textContent = Math.round(zoom * 100) + "%";
    const box = document.getElementById("canvas-box");
    if (activePageData) {
      box.style.width = (activePageData.width * zoom) + "px";
      box.style.height = (activePageData.height * zoom) + "px";
      const img = document.getElementById("page-img");
      img.style.width = (activePageData.width * zoom) + "px";
      img.style.height = (activePageData.height * zoom) + "px";
    }
  }

  window.__loadPage = function(data) {
    activePageData = data;
    renderList();
    const img = document.getElementById("page-img");
    img.src = data.image_rel;
    const svg = document.getElementById("overlay-svg");
    svg.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);

    // Fit initially to viewport width
    const wrap = document.getElementById("stage-wrap");
    const fitScale = Math.min(1.0, (wrap.clientWidth - 36) / Math.max(1, data.width));
    setZoom(fitScale);

    // Populate metadata
    const kv = document.getElementById("page-meta-kv");
    kv.innerHTML = [
      ["page_id", data.page_id],
      ["split / provider", `${data.split} / ${data.provider}`],
      ["dimensions", `${data.width} × ${data.height}`],
      ["source_sha256", (data.original_sha256 || "").slice(0, 16) + "..."],
      ["coverage_status", data.coverage_status],
      ["original_24", data.in_original_24 ? "Yes" : "No"],
    ].map(([k, v]) => `<div class="k">${k}</div><div>${v}</div>`).join("");

    renderOverlays();
    renderDiagList();
    document.getElementById("inst-detail").innerHTML = `<div style="color:#9aa4b2;font-size:11px;">${data.layers.bounded_envelope.length} SEG instances on page. Click one to inspect.</div>`;
  };

  function loadPage(pid) {
    const old = document.getElementById("dyn-page-script");
    if (old) old.remove();
    const s = document.createElement("script");
    s.id = "dyn-page-script";
    s.src = `data/pages/${pid}.js`;
    document.body.appendChild(s);
  }

  function renderOverlays() {
    if (!activePageData) return;
    const svg = document.getElementById("overlay-svg");
    svg.innerHTML = "";
    const checks = document.querySelectorAll('#layer-bar input[type="checkbox"]');
    for (const cb of checks) {
      const layer = cb.dataset.layer;
      const items = activePageData.layers[layer] || [];
      document.getElementById("cnt-" + layer).textContent = items.length;
      if (!cb.checked) continue;
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      for (const item of items) {
        const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
        poly.setAttribute("points", item.points.map(pt => pt.join(",")).join(" "));
        const isVert = item.class_id === 1;
        poly.setAttribute("fill", "none");
        poly.setAttribute("stroke", isVert && layer === "bounded_envelope" ? "#ff595e" : COLORS[layer]);
        poly.setAttribute("stroke-width", layer === "bounded_envelope" ? "2" : "1.4");
        if (layer === "raw_pp" || layer === "legacy_masks_xy") poly.setAttribute("stroke-dasharray", "4,2");
        if (layer === "bounded_envelope") {
          poly.setAttribute("class", "poly-hit");
          poly.onclick = () => showInstance(item);
        }
        const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
        title.textContent = `${layer} | idx=${item.index ?? "-"} | cls=${isVert ? "V" : "H"} | conf=${item.conf ?? "-"}`;
        poly.appendChild(title);
        g.appendChild(poly);
      }
      svg.appendChild(g);
    }
  }

  function showInstance(item) {
    const el = document.getElementById("inst-detail");
    const diag = (activePageData.diagnostics || []).find(d => d.index === item.index);
    el.innerHTML = `<div class="kv">
      <div class="k">index</div><div>${item.index}</div>
      <div class="k">class / conf</div><div>${item.class_id === 1 ? "dish_vertical (1)" : "dish_horizontal (0)"} / ${item.conf}</div>
      <div class="k">method</div><div>${item.envelope_method}</div>
      <div class="k">components</div><div>${item.num_components} (${item.is_disconnected ? "disconnected" : "single"})</div>
      <div class="k">true_curve</div><div>${item.is_truly_curved ? "YES" : "no"} (dev/h=${item.curvature_ratio})</div>
      <div class="k">area_ratio</div><div>${item.area_ratio} (added=${item.added_px}px)</div>
    </div>` + (diag ? renderDiagBlock(diag) : "");
  }

  function renderDiagBlock(d) {
    return `<div style="margin-top:8px;border-top:1px solid #2a2f3a;padding-top:6px;">
      <div style="font-size:11px;color:#cfe2ff;"><strong>${d.reason_tag}</strong> (idx=${d.index})</div>
      ${d.gt_text ? `<div style="font-size:11px;color:#ffe08a;">GT: ${d.gt_text}</div>` : ""}
      ${d.mask_compare_png ? `<div style="font-size:10px;color:#9aa4b2;">Source | Raw Components | Closed (Red=Added)</div><img class="diag-img" src="${d.mask_compare_png}">` : ""}
      ${d.strip_before_png ? `<div style="font-size:10px;color:#9aa4b2;">Rectified Strip (Before Closing):</div><img class="strip-img" src="${d.strip_before_png}">` : ""}
      ${d.strip_after_png ? `<div style="font-size:10px;color:#9aa4b2;">Rectified Strip (After Closing):</div><img class="strip-img" src="${d.strip_after_png}">` : ""}
    </div>`;
  }

  function renderDiagList() {
    const el = document.getElementById("diag-list");
    const diags = activePageData.diagnostics || [];
    if (!diags.length) {
      el.innerHTML = `<div style="color:#9aa4b2;font-size:11px;">No special disconnected/curved/unmatched PNG diagnostics saved for this page; toggle vector layers above to inspect all native coordinates.</div>`;
      return;
    }
    el.innerHTML = diags.map(renderDiagBlock).join("");
  }

  document.getElementById("f-split").onchange = applyFilters;
  document.getElementById("f-prov").onchange = applyFilters;
  document.getElementById("f-flag").onchange = applyFilters;
  document.getElementById("f-search").oninput = applyFilters;
  document.getElementById("pg-prev").onclick = () => { if (curPageIdx > 0) { curPageIdx--; renderList(); } };
  document.getElementById("pg-next").onclick = () => { curPageIdx++; renderList(); };
  document.getElementById("btn-zoom-in").onclick = () => setZoom(zoom * 1.25);
  document.getElementById("btn-zoom-out").onclick = () => setZoom(zoom / 1.25);
  document.getElementById("btn-zoom-100").onclick = () => setZoom(1.0);
  document.getElementById("btn-zoom-fit").onclick = () => {
    if (!activePageData) return;
    const wrap = document.getElementById("stage-wrap");
    setZoom(Math.min(1.0, (wrap.clientWidth - 36) / Math.max(1, activePageData.width)));
  };
  document.querySelectorAll('#layer-bar input[type="checkbox"]').forEach(cb => { cb.onchange = renderOverlays; });

  applyFilters();
})();
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(html_code, encoding="utf-8")
    return index_path


def run_mask_closing_ablation(
    *,
    seg_ckpt: Path = DEFAULT_SEG_CKPT,
    v5_ckpt: Path = DEFAULT_V5_OBB_CKPT,
    step1000_ckpt: Path = DEFAULT_STEP1000_CKPT,
    teacher_jsonl: Path = DEFAULT_TEACHER_JSONL,
    inventory_jsonl: Path = DEFAULT_INVENTORY_JSONL,
    out_dir: Path = DEFAULT_OUT_DIR,
    imgsz: int = 1024,
) -> dict[str, Any]:
    out_dir = Path(out_dir).resolve()
    pages_data_dir = out_dir / "data" / "pages"
    inst_assets_dir = out_dir / "assets" / "instances"
    pages_data_dir.mkdir(parents=True, exist_ok=True)
    inst_assets_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seg_model = YOLO(str(seg_ckpt))
    v5_model = YOLO(str(v5_ckpt))

    all_pages = [json.loads(l) for l in inventory_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    teacher_by_page: dict[str, dict[str, Any]] = {}
    for ln in teacher_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            teacher_by_page[r["page_id"]] = r

    # Identify original 24 example pages from existing review/assets
    orig_24_pids: set[str] = set()
    orig_assets = EXP_DIR / "review" / "assets"
    if orig_assets.is_dir():
        for p in orig_assets.glob("*_compare.jpg"):
            stem = p.stem.replace("_compare", "")
            for prefix in ("val_", "test_"):
                if stem.startswith(prefix):
                    orig_24_pids.add(stem[len(prefix):])

    # Step 1: TRAIN-ONLY calibration on 60 stratified TRAIN pages (20 per provider)
    train_pages = [p for p in all_pages if p["split"] == "train"]
    cal_pages: list[dict[str, Any]] = []
    for prov in ("gemini_banana", "retty", "tabelog"):
        cal_pages.extend([p for p in train_pages if p["provider"] == prov][:20])
    print(f"[mask_ablation] Step 1: TRAIN-only calibration on {len(cal_pages)} pages...", flush=True)
    train_cal = _evaluate_kernels_on_pages(cal_pages, seg_model, teacher_by_page, imgsz=imgsz)

    # Select frozen closing kernel strictly from TRAIN calibration:
    # maximize repaired disconnected masks while keeping teacher F1 >= noop - 0.002 and mean_area_ratio <= 1.15
    noop_f1 = train_cal["noop"]["teacher_agreement_vs_raw_pp"]["f1"]
    frozen_kernel = "noop"
    best_train_score = -1e9
    for k in SUPPORTED_KERNELS:
        tk = train_cal[k]
        f1 = tk["teacher_agreement_vs_raw_pp"]["f1"]
        repaired = tk["disconnected_repaired"]
        area_pen = max(0.0, tk["mean_area_ratio"] - 1.08) * 2.0
        if f1 >= noop_f1 - 0.003 and tk["mean_area_ratio"] <= 1.15:
            score = (f1 - noop_f1) * 100.0 + repaired * 0.05 - area_pen
            if score > best_train_score:
                best_train_score = score
                frozen_kernel = k
    print(f"[mask_ablation] Frozen TRAIN-calibrated kernel = {frozen_kernel}", flush=True)

    # Step 2: Evaluate ALL 240 locked val+test pages (121 val + 119 test) reusing GPU masks once per page
    eval_pages = [p for p in all_pages if p["split"] in ("val", "test")]
    print(f"[mask_ablation] Step 2: Evaluating ALL {len(eval_pages)} locked val/test pages...", flush=True)

    # Load Tabelog VLM GT lines for OCR + 39-unmatched-line audit
    gt_by_menu: dict[str, list[dict[str, Any]]] = {}
    for lpath in (
        ROOT / "data/processed/recognition/tabelog_quality200_vlm_20261121/yolo_crops/labeled_crops.jsonl",
        ROOT / "data/processed/recognition/tabelog_quality500_vlm_20261121/yolo_crops/labeled_crops.jsonl",
    ):
        if lpath.is_file():
            for ln in lpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if str(r.get("status", "")).upper() == "OK" and r.get("text") and r.get("obb_polygon"):
                    gt_by_menu.setdefault(str(r.get("source_menu", "")), []).append(r)

    rec_model, rec_mapping, rec_cfg = _load_frozen_step1000(step1000_ckpt, device)

    # Accumulators across val/test
    split_ablation: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        for method in ("v5_obb", "legacy_masks_xy", *SUPPORTED_KERNELS):
            split_ablation[sp][method] = {
                "vs_raw_pp": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
                "vs_fitted_pp": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
                "instances": 0,
                "disconnected_after": 0,
                "disconnected_repaired": 0,
                "truly_curved": 0,
                "multipoint_gt4": 0,
                "neighbor_contact_instances": 0,
                "reverted_closing": 0,
                "added_px_total": 0,
                "postproc_ms": 0.0,
            }

    # OCR comparison across 6 methods (FP16 historical + FP32 audit on frozen kernel)
    ocr_methods = ("v5_obb", "pp_teacher_raw", "pp_teacher_fitted", "seg_legacy_masks_xy", "seg_raw_mask_noop", "seg_closed_frozen")
    ocr_per_gt: list[dict[str, Any]] = []
    unmatched_39_audit: list[dict[str, Any]] = []

    manifest_pages: list[dict[str, Any]] = []
    saved_diag_count = 0
    readable_count = 0
    missing_teacher_pages: list[str] = []
    coverage_excluded_pages: list[str] = []

    for idx, rec in enumerate(eval_pages):
        pid = rec["page_id"]
        sp = rec["split"]
        img_abs = ROOT / rec["normalized_rel_path"]
        img_bgr = cv2.imread(str(img_abs))
        if img_bgr is None:
            continue
        readable_count += 1
        h, w = img_bgr.shape[:2]
        rgb_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        t_rec = teacher_by_page.get(pid)
        if t_rec is None:
            missing_teacher_pages.append(pid)
            cov_status = "missing_teacher_record"
            t_lines = []
        else:
            cov_status = str(t_rec.get("coverage_audit", {}).get("coverage_status", "pass"))
            if cov_status != "pass":
                coverage_excluded_pages.append(pid)
            t_lines = t_rec.get("lines", [])

        raw_pp = [{"polygon": np.asarray(x["raw_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_lines if len(x.get("raw_polygon", [])) >= 3]
        fit_pp = [{"polygon": np.asarray(x["fitted_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_lines if len(x.get("fitted_polygon", [])) >= 3]

        v5_dets = _predict_v5_obb(v5_model, img_bgr, imgsz=imgsz)
        seg_insts, _ = _predict_seg_raw_once(seg_model, img_bgr, imgsz=imgsz)

        # Legacy masks.xy detections (matching original seg_eval default)
        legacy_dets: list[dict[str, Any]] = []
        for inst in seg_insts:
            if len(inst["legacy_xy"]) >= 3:
                sm = smooth_line_polygon(inst["legacy_xy"], w, h)
                if sm.get("valid"):
                    legacy_dets.append({"polygon": np.asarray(sm["fitted_polygon"], dtype=np.float64), "class_id": inst["class_id"], "conf": inst["conf"], "raw_xy": inst["legacy_xy"]})

        # Run all 4 kernels reusing the exact same `seg_insts`
        proc_by_k: dict[str, list[dict[str, Any]]] = {}
        dets_by_k: dict[str, list[dict[str, Any]]] = {}
        for k in SUPPORTED_KERNELS:
            t0 = time.perf_counter()
            proc = process_page_instance_masks(seg_insts, w, h, kernel_name=k)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            proc_by_k[k] = proc
            st = split_ablation[sp][k]
            st["postproc_ms"] += dt_ms
            k_dets: list[dict[str, Any]] = []
            for p in proc:
                st["instances"] += 1
                cl = p["closing"]
                if cl["after"]["num_components"] > 1:
                    st["disconnected_after"] += 1
                st["disconnected_repaired"] += max(0, cl["before"]["num_components"] - cl["after"]["num_components"])
                if cl["neighbor_contact_px"] > 0:
                    st["neighbor_contact_instances"] += 1
                if cl["reverted"]:
                    st["reverted_closing"] += 1
                st["added_px_total"] += cl["added_px"]
                env = p["envelope"]
                if env["valid"] and env["envelope_polygon"] is not None:
                    if env["curvature"]["is_truly_curved"]:
                        st["truly_curved"] += 1
                    if env["curvature"]["vertex_count"] > 4:
                        st["multipoint_gt4"] += 1
                    k_dets.append({"polygon": np.asarray(env["envelope_polygon"], dtype=np.float64), "class_id": p["class_id"], "conf": p["conf"]})
            dets_by_k[k] = k_dets

        # Score teacher agreement on all methods
        for mname, m_dets in (("v5_obb", v5_dets), ("legacy_masks_xy", legacy_dets), *[(k, dets_by_k[k]) for k in SUPPORTED_KERNELS]):
            if mname in ("v5_obb", "legacy_masks_xy"):
                split_ablation[sp][mname]["instances"] += len(m_dets)
            if raw_pp:
                mr = _match_prf1(m_dets, raw_pp, iou_thresh=0.50)
                for kk in ("tp", "fp", "fn"):
                    split_ablation[sp][mname]["vs_raw_pp"][kk] += mr[kk]
                split_ablation[sp][mname]["vs_raw_pp"]["ious"].extend(mr["ious"])
            if fit_pp:
                mf = _match_prf1(m_dets, fit_pp, iou_thresh=0.50)
                for kk in ("tp", "fp", "fn"):
                    split_ablation[sp][mname]["vs_fitted_pp"][kk] += mf[kk]
                split_ablation[sp][mname]["vs_fitted_pp"]["ious"].extend(mf["ious"])

        # OCR + 39-unmatched-line audit on heldout Tabelog GT pages
        page_diagnostics: list[dict[str, Any]] = []
        has_unmatched_gt = False
        stem = Path(rec["rel_path"]).stem
        gts = gt_by_menu.get(stem, []) if rec["provider"] == "tabelog" else []
        if gts:
            method_dets_map = {
                "v5_obb": v5_dets,
                "pp_teacher_raw": raw_pp,
                "pp_teacher_fitted": fit_pp,
                "seg_legacy_masks_xy": legacy_dets,
                "seg_raw_mask_noop": dets_by_k["noop"],
                "seg_closed_frozen": dets_by_k[frozen_kernel],
            }
            for g_idx, g in enumerate(gts):
                gt_poly = np.asarray(g["obb_polygon"], dtype=np.float64).reshape(-1, 2)
                gt_txt = str(g["text"]).strip()
                if not gt_txt:
                    continue
                gt_entry: dict[str, Any] = {"page_id": pid, "split": sp, "gt_index": g_idx, "gt_text": gt_txt, "methods": {}}
                for mname, mdets in method_dets_map.items():
                    best_d, best_iou = None, 0.0
                    overlaps_gt = []
                    for d in mdets:
                        iou = _poly_mask_iou(d["polygon"], gt_poly)
                        if iou > 0.05:
                            overlaps_gt.append((iou, d))
                        if iou > best_iou:
                            best_iou, best_d = iou, d
                    if best_d is not None and best_iou >= 0.40:
                        rect = rectify_curved_line_strip(rgb_pil, best_d["polygon"], orientation_flag=best_d["class_id"], target_h=64)
                        pred_fp16 = predict_long(rec_model, rect["strip"], rec_cfg, rec_mapping, device, precision="fp16", mode="overlap512", orientation=best_d["class_id"])
                        ed = _levenshtein(pred_fp16, gt_txt)
                        gt_entry["methods"][mname] = {"matched": True, "iou": round(best_iou, 4), "pred": pred_fp16, "edits": ed, "chars": len(gt_txt), "exact": pred_fp16 == gt_txt}
                    else:
                        gt_entry["methods"][mname] = {"matched": False, "best_iou": round(best_iou, 4), "num_overlapping": len(overlaps_gt)}

                ocr_per_gt.append(gt_entry)

                # Audit lines previously unmatched by `seg_legacy_masks_xy` (the 39-line cohort!)
                leg_m = gt_entry["methods"]["seg_legacy_masks_xy"]
                if not leg_m["matched"]:
                    has_unmatched_gt = True
                    biou = leg_m["best_iou"]
                    nov = leg_m["num_overlapping"]
                    if biou < 0.05:
                        cat = "detector_miss"
                    elif nov >= 2:
                        cat = "split_fragment_multi_pred"
                    elif 0.15 <= biou < 0.40:
                        cat = "iou_threshold_near_miss_or_merge"
                    else:
                        cat = "low_overlap_misalignment"
                    unmatched_39_audit.append(
                        {
                            "page_id": pid,
                            "split": sp,
                            "gt_index": g_idx,
                            "gt_text": gt_txt,
                            "legacy_best_iou": biou,
                            "legacy_overlapping_preds": nov,
                            "category": cat,
                            "matched_by_v5_obb": gt_entry["methods"]["v5_obb"]["matched"],
                            "matched_by_pp_raw": gt_entry["methods"]["pp_teacher_raw"]["matched"],
                            "matched_by_seg_noop": gt_entry["methods"]["seg_raw_mask_noop"]["matched"],
                            "matched_by_seg_closed": gt_entry["methods"]["seg_closed_frozen"]["matched"],
                        }
                    )

        # Save lossless PNG diagnostics for representative disconnected/curved instances (bounded to keep disk fast & compact)
        noop_proc = proc_by_k["noop"]
        froz_proc = proc_by_k[frozen_kernel]
        has_disconnected = any(p["closing"]["before"]["num_components"] > 1 for p in froz_proc)
        has_true_curve = any(p["envelope"]["curvature"]["is_truly_curved"] for p in froz_proc)

        for p_no, p_fr, raw_inst in zip(noop_proc, froz_proc, seg_insts):
            if saved_diag_count >= 120:
                break
            is_disc = p_fr["closing"]["before"]["num_components"] > 1
            is_crv = p_fr["envelope"]["curvature"]["is_truly_curved"]
            is_orig_sample = (pid in orig_24_pids) and len(page_diagnostics) < 1
            if is_disc or is_crv or is_orig_sample:
                tag = "disconnected_mask" if is_disc else ("true_curve" if is_crv else "orig24_sample")
                if len(page_diagnostics) < 2:
                    rels = _save_instance_diagnostic_pngs(
                        img_bgr,
                        rgb_pil,
                        raw_inst["raw_mask"],
                        p_fr["processed_mask"],
                        p_no["envelope"],
                        p_fr["envelope"],
                        raw_inst["class_id"],
                        inst_assets_dir,
                        f"{pid}_i{raw_inst['index']}",
                    )
                    if rels:
                        page_diagnostics.append({"index": raw_inst["index"], "reason_tag": tag, **rels})
                        saved_diag_count += 1

        # Build compact per-page native-coordinate vector JSON + JSONP `.js` for double-click `file://` compatibility!
        rel_img = os.path.relpath(img_abs, out_dir).replace("\\", "/")
        page_payload = {
            "page_id": pid,
            "split": sp,
            "provider": rec["provider"],
            "collection": rec["collection"],
            "original_sha256": rec["original_sha256"],
            "width": w,
            "height": h,
            "image_rel": rel_img,
            "in_original_24": pid in orig_24_pids,
            "coverage_status": cov_status,
            "layers": {
                "raw_pp": [{"points": _round_poly(d["polygon"]), "class_id": d["class_id"], "conf": round(d["conf"], 3)} for d in raw_pp],
                "fitted_pp": [{"points": _round_poly(d["polygon"]), "class_id": d["class_id"], "conf": round(d["conf"], 3)} for d in fit_pp],
                "v5_obb": [{"points": _round_poly(d["polygon"]), "class_id": d["class_id"], "conf": round(d["conf"], 3)} for d in v5_dets],
                "legacy_masks_xy": [{"points": _round_poly(d["raw_xy"]), "class_id": d["class_id"], "conf": round(d["conf"], 3)} for d in legacy_dets],
                "raw_mask_components": [
                    {"index": p["index"], "points": _round_poly(comp), "class_id": p["class_id"], "conf": round(p["conf"], 3)}
                    for p in noop_proc
                    for comp in p["envelope"]["components"]
                ],
                "closed_mask_components": [
                    {"index": p["index"], "points": _round_poly(comp), "class_id": p["class_id"], "conf": round(p["conf"], 3)}
                    for p in froz_proc
                    for comp in p["envelope"]["components"]
                ],
                "bounded_envelope": [
                    {
                        "index": p["index"],
                        "points": _round_poly(p["envelope"]["envelope_polygon"]),
                        "class_id": p["class_id"],
                        "conf": round(p["conf"], 3),
                        "envelope_method": p["envelope"]["envelope_method"],
                        "num_components": p["envelope"]["num_components"],
                        "is_disconnected": p["envelope"]["is_disconnected"],
                        "is_truly_curved": p["envelope"]["curvature"]["is_truly_curved"],
                        "curvature_ratio": p["envelope"]["curvature"]["curvature_ratio"],
                        "area_ratio": p["closing"]["area_ratio"],
                        "added_px": p["closing"]["added_px"],
                    }
                    for p in froz_proc
                    if p["envelope"]["valid"] and p["envelope"]["envelope_polygon"] is not None
                ],
            },
            "diagnostics": page_diagnostics,
        }
        p_json = json.dumps(page_payload, ensure_ascii=False, separators=(",", ":"))
        (pages_data_dir / f"{pid}.json").write_text(p_json, encoding="utf-8")
        (pages_data_dir / f"{pid}.js").write_text(f"window.__loadPage({p_json});\n", encoding="utf-8")

        manifest_pages.append(
            {
                "page_id": pid,
                "split": sp,
                "provider": rec["provider"],
                "in_original_24": pid in orig_24_pids,
                "coverage_status": cov_status,
                "has_disconnected": has_disconnected,
                "has_true_curve": has_true_curve,
                "has_unmatched_gt": has_unmatched_gt,
            }
        )

        if (idx + 1) % 40 == 0 or (idx + 1) == len(eval_pages):
            print(f"[mask_ablation] Processed {idx + 1}/{len(eval_pages)} locked val/test pages", flush=True)

    # Summarize OCR full matched-set & strict common-matched-set
    common_gts = [g for g in ocr_per_gt if all(g["methods"][m]["matched"] for m in ocr_methods)]
    ocr_summary: dict[str, Any] = {
        "recognizer_ckpt": str(step1000_ckpt.relative_to(ROOT).as_posix()),
        "recognizer_sha256": _sha256_file(step1000_ckpt),
        "precision_note": "Evaluated in FP16 via predict_long(mode='overlap512'), matching the historical stage2_seg_l1_v01 OCR baseline.",
        "total_gt_lines": len(ocr_per_gt),
        "common_matched_gt_lines": len(common_gts),
        "full_matched_set": {},
        "common_matched_set": {},
    }
    for m in ocr_methods:
        matched = [g["methods"][m] for g in ocr_per_gt if g["methods"][m]["matched"]]
        ocr_summary["full_matched_set"][m] = {
            "gt_lines": len(ocr_per_gt),
            "matched_lines": len(matched),
            "unmatched_lines": len(ocr_per_gt) - len(matched),
            "recall": round(len(matched) / max(1, len(ocr_per_gt)), 4),
            "cer": round(sum(x["edits"] for x in matched) / max(1, sum(x["chars"] for x in matched)), 4),
            "exact_match": round(sum(1 for x in matched if x["exact"]) / max(1, len(matched)), 4),
        }
        c_matched = [g["methods"][m] for g in common_gts]
        ocr_summary["common_matched_set"][m] = {
            "common_lines": len(c_matched),
            "cer": round(sum(x["edits"] for x in c_matched) / max(1, sum(x["chars"] for x in c_matched)), 4),
            "exact_match": round(sum(1 for x in c_matched if x["exact"]) / max(1, len(c_matched)), 4),
        }

    # Unmatched 39-line category summary
    cat_counts: dict[str, int] = {}
    for row in unmatched_39_audit:
        cat_counts[row["category"]] = cat_counts.get(row["category"], 0) + 1

    # Format final locked val/test ablation tables
    locked_summary: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        n_sp = sum(1 for p in eval_pages if p["split"] == sp)
        for mname, st in split_ablation[sp].items():
            n_i = max(1, st["instances"])
            locked_summary[sp][mname] = {
                "instances": st["instances"],
                "disconnected_after": st["disconnected_after"],
                "disconnected_repaired": st["disconnected_repaired"],
                "truly_curved_count": st["truly_curved"],
                "truly_curved_rate": round(st["truly_curved"] / n_i, 4),
                "multipoint_gt4_count": st["multipoint_gt4"],
                "multipoint_gt4_rate": round(st["multipoint_gt4"] / n_i, 4),
                "neighbor_contact_instances": st["neighbor_contact_instances"],
                "reverted_closing": st["reverted_closing"],
                "added_px_total": st["added_px_total"],
                "mean_postproc_ms_per_page": round(st["postproc_ms"] / max(1, n_sp), 2),
                "teacher_agreement_vs_raw_pp": _summarize_prf1(st["vs_raw_pp"]),
                "teacher_agreement_vs_fitted_pp": _summarize_prf1(st["vs_fitted_pp"]),
            }

    manifest_obj = {
        "lineage": "stage2_seg_l1_v01",
        "frozen_kernel": frozen_kernel,
        "total_pages": len(manifest_pages),
        "val_pages": sum(1 for p in manifest_pages if p["split"] == "val"),
        "test_pages": sum(1 for p in manifest_pages if p["split"] == "test"),
        "coverage_excluded_pages": len(coverage_excluded_pages),
        "pages": manifest_pages,
    }
    (out_dir / "data" / "manifest.json").write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")
    (out_dir / "data" / "manifest.js").write_text(f"window.MASK_REVIEW_MANIFEST = {json.dumps(manifest_obj, separators=(',', ':'))};\n", encoding="utf-8")
    (out_dir / "unmatched_39_audit.json").write_text(json.dumps({"count": len(unmatched_39_audit), "categories": cat_counts, "rows": unmatched_39_audit}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    index_html = _build_html_app(out_dir)

    report = {
        "lineage": "stage2_seg_l1_v01",
        "scope": "inference_and_postprocessing_ablation_only",
        "teacher_agreement_disclaimer": (
            "Metrics against cached PP-OCRv5 polygons measure teacher agreement, not independent human ground truth. "
            "Locked val/test results are reported as reused development evidence."
        ),
        "inventory_coverage": {
            "expected_locked_val_test": len(eval_pages),
            "readable_pages": readable_count,
            "missing_teacher_pages": missing_teacher_pages,
            "coverage_excluded_pages": coverage_excluded_pages,
            "original_24_included": sum(1 for p in manifest_pages if p["in_original_24"]),
            "saved_lossless_png_diagnostics": saved_diag_count,
        },
        "train_calibration": {
            "calibration_pages": len(cal_pages),
            "frozen_kernel": frozen_kernel,
            "kernels": train_cal,
        },
        "locked_val_test_ablation": locked_summary,
        "ocr_comparison_fp16": ocr_summary,
        "unmatched_39_summary": {"total": len(unmatched_39_audit), "categories": cat_counts},
        "review_html": str(index_html.relative_to(ROOT).as_posix()),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Run train-calibrated raw-mask closing ablation & 240-page review builder")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    rep = run_mask_closing_ablation(imgsz=args.imgsz, out_dir=args.out_dir)
    print(json.dumps({
        "frozen_kernel": rep["train_calibration"]["frozen_kernel"],
        "inventory_coverage": rep["inventory_coverage"],
        "unmatched_39_summary": rep["unmatched_39_summary"],
        "ocr_full": rep["ocr_comparison_fp16"]["full_matched_set"],
        "ocr_common": rep["ocr_comparison_fp16"]["common_matched_set"],
        "review_html": rep["review_html"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
