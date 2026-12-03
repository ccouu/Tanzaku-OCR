"""Merge official PP-OCRv6_small_det arms into mask_closing_review/ and build unified 3-column + optional V5 OBB viewer.

Evaluates PP-OCRv6_small_det as an independent comparator (NOT new GT) on the exact same
240 locked val/test pages and 65 heldout Tabelog OCR pages (410 OK GT lines, FP16 + FP32 parity audit).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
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

from archive.yolo_legacy.src.detection.seg_eval import (
    DEFAULT_STEP1000_CKPT,
    _levenshtein,
    _load_frozen_step1000,
    _match_prf1,
    _poly_mask_iou,
)
from src.detection.seg_polygons import rectify_curved_line_strip
from src.recognition.long_line_inference import predict_long


OUT_DIR = ROOT / "outputs/detection/experiments/stage2_seg_l1_v01/mask_closing_review"
INVENTORY_JSONL = ROOT / "data/processed/detection/stage2_seg_l1_v01/pages_inventory.jsonl"
TEACHER_JSONL = ROOT / "outputs/detection/experiments/stage2_seg_l1_v01/colab_stage/downloads/teacher_annotations/pages_annotated.jsonl"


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


def _write_unified_3col_html(out_dir: Path) -> Path:
    html_code = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>stage2_seg_l1_v01 — 3-Column Same-Menu Comparison (SEG_L1_V01 | PP-OCRv5 | PP-OCRv6 + Optional V5 OBB)</title>
<style>
  :root { --bg:#0e1015; --panel:#151821; --border:#2a3040; --text:#e9edf5; --muted:#9aa4b5; --accent:#4ea1ff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:10px 16px; border-bottom:1px solid var(--border); background:#12151d; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }
  header h1 { margin:0; font-size:15px; }
  .pill { font-size:11px; padding:3px 8px; border-radius:999px; background:#202634; color:#cfe2ff; border:1px solid #354156; }
  .layout { display:grid; grid-template-columns:280px 1fr 310px; height:calc(100vh - 54px); }
  .sidebar, .inspector { overflow-y:auto; padding:10px; background:#13161e; }
  .sidebar { border-right:1px solid var(--border); }
  .inspector { border-left:1px solid var(--border); }
  .main-area { display:flex; flex-direction:column; overflow:hidden; background:#0a0c10; }
  .topbar { padding:7px 10px; border-bottom:1px solid var(--border); background:var(--panel); display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:11px; }
  .cols-grid { flex:1; display:grid; gap:8px; padding:8px; overflow:hidden; }
  .cols-3 { grid-template-columns:repeat(3, minmax(0, 1fr)); }
  .cols-4 { grid-template-columns:repeat(4, minmax(0, 1fr)); }
  .col-pane { display:flex; flex-direction:column; border:1px solid var(--border); border-radius:6px; overflow:hidden; background:#10131a; min-width:0; }
  .col-hdr { padding:6px 8px; background:#191e2a; border-bottom:1px solid var(--border); font-size:11px; }
  .col-hdr .title { font-weight:700; color:#dce9ff; display:flex; justify-content:space-between; align-items:center; }
  .col-hdr .controls { display:flex; flex-wrap:wrap; gap:5px; margin-top:4px; }
  .chk { display:inline-flex; align-items:center; gap:3px; padding:2px 5px; border-radius:4px; background:#222836; border:1px solid #31394d; cursor:pointer; font-size:10px; }
  .sw { width:8px; height:8px; border-radius:2px; display:inline-block; }
  .pane-scroll { flex:1; overflow:auto; position:relative; background:#090b0f; padding:6px; }
  .canvas-box { position:relative; }
  .canvas-box img { display:block; user-select:none; pointer-events:none; }
  .canvas-box svg { position:absolute; top:0; left:0; width:100%; height:100%; }
  .page-item { padding:7px 8px; border:1px solid var(--border); border-radius:5px; margin-bottom:5px; cursor:pointer; background:#181c26; font-size:11px; }
  .page-item.active { border-color:var(--accent); background:#1d293d; }
  .meta { color:var(--muted); font-size:10px; margin-top:3px; display:flex; flex-wrap:wrap; gap:4px; }
  .badge { padding:1px 4px; border-radius:3px; font-size:9px; background:#262d3d; color:#d7e1ef; }
  .badge.warn { background:#4b2323; color:#ffb4b4; }
  .badge.ok { background:#1c3d2b; color:#9df2bc; }
  .badge.orig { background:#3b3117; color:#ffe08a; }
  .filters { display:grid; grid-template-columns:1fr 1fr; gap:5px; margin-bottom:8px; }
  select, input[type="text"], button { background:#1c212c; color:var(--text); border:1px solid var(--border); border-radius:4px; padding:4px 6px; font-size:11px; }
  button { cursor:pointer; }
  button:hover { border-color:var(--accent); }
  .pager { display:flex; align-items:center; justify-content:space-between; margin:6px 0; font-size:11px; }
  .card { background:#181c26; border:1px solid var(--border); border-radius:6px; padding:8px; margin-bottom:8px; font-size:11px; }
  .card h3 { margin:0 0 5px; font-size:12px; color:#cfe2ff; }
  .kv { display:grid; grid-template-columns:115px 1fr; gap:3px; font-size:10px; }
  .kv .k { color:var(--muted); }
  .diag-img { max-width:100%; border:1px solid var(--border); border-radius:3px; margin-top:4px; image-rendering:pixelated; }
  .strip-img { height:56px; max-width:100%; border:1px solid var(--border); border-radius:3px; margin-top:3px; background:#000; }
  .poly-hit { cursor:pointer; }
  .poly-hit:hover { stroke-width:3 !important; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Same-Menu Comparison: SEG_L1_V01 | PP-OCRv5_server_det | PP-OCRv6_small_det (+ Optional V5 OBB)</h1>
    <div style="font-size:11px;color:#9aa4b5;">All 240 locked val/test pages • Synchronized native-coordinate zoom &amp; scroll • Train-calibrated closing: <strong id="hdr-kernel">...</strong></div>
  </div>
  <div style="display:flex;gap:6px;align-items:center;">
    <span class="pill" id="hdr-counts">Loading...</span>
    <label class="chk"><input type="checkbox" id="toggle-v5-col"> Show 4th Col: V5 OBB</label>
    <button id="btn-z-out">-</button>
    <span id="zoom-lbl" style="font-size:11px;min-width:40px;text-align:center;">100%</span>
    <button id="btn-z-in">+</button>
    <button id="btn-z-fit">Fit Cols</button>
    <button id="btn-z-100">1:1 Native</button>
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

  <main class="main-area">
    <div class="cols-grid cols-3" id="cols-grid">
      <!-- Column 1: SEG_L1_V01 -->
      <section class="col-pane">
        <div class="col-hdr">
          <div class="title"><span>1. Our SEG_L1_V01 (imgsz=1024)</span><span id="cnt-col1">0</span></div>
          <div class="controls">
            <label class="chk"><input type="checkbox" class="c1-lyr" data-layer="legacy_masks_xy"><span class="sw" style="background:#c77dff"></span>legacy xy</label>
            <label class="chk"><input type="checkbox" class="c1-lyr" data-layer="raw_mask_components"><span class="sw" style="background:#00f5d4"></span>raw mask</label>
            <label class="chk"><input type="checkbox" class="c1-lyr" data-layer="closed_mask_components" checked><span class="sw" style="background:#2ec4b6"></span>closed (7x7)</label>
            <label class="chk"><input type="checkbox" class="c1-lyr" data-layer="bounded_envelope" checked><span class="sw" style="background:#80ed99"></span>envelope</label>
          </div>
        </div>
        <div class="pane-scroll" data-sync="1"><div class="canvas-box" id="box-1"><img id="img-1"><svg id="svg-1"></svg></div></div>
      </section>

      <!-- Column 2: PP-OCRv5_server_det -->
      <section class="col-pane">
        <div class="col-hdr">
          <div class="title"><span>2. PP-OCRv5_server_det (cached 1536, poly)</span><span id="cnt-col2">0</span></div>
          <div class="controls">
            <label class="chk"><input type="checkbox" class="c2-lyr" data-layer="raw_pp" checked><span class="sw" style="background:#ff9f1c"></span>Raw PPv5 (untouched)</label>
            <label class="chk"><input type="checkbox" class="c2-lyr" data-layer="fitted_pp"><span class="sw" style="background:#ffbf69"></span>Fitted PPv5 (smoothed)</label>
          </div>
        </div>
        <div class="pane-scroll" data-sync="2"><div class="canvas-box" id="box-2"><img id="img-2"><svg id="svg-2"></svg></div></div>
      </section>

      <!-- Column 3: PP-OCRv6_small_det -->
      <section class="col-pane">
        <div class="col-hdr">
          <div class="title"><span>3. PP-OCRv6_small_det (official)</span><span id="cnt-col3">0</span></div>
          <div class="controls">
            <label class="chk"><input type="checkbox" class="c3-lyr" data-layer="ppv6_official_default"><span class="sw" style="background:#f72585"></span>Default (960, quad)</label>
            <label class="chk"><input type="checkbox" class="c3-lyr" data-layer="ppv6_official_poly" checked><span class="sw" style="background:#4cc9f0"></span>Official Poly (960)</label>
            <label class="chk"><input type="checkbox" class="c3-lyr" data-layer="ppv6_matched1024_poly"><span class="sw" style="background:#fee440"></span>Matched-1024 Poly</label>
          </div>
        </div>
        <div class="pane-scroll" data-sync="3"><div class="canvas-box" id="box-3"><img id="img-3"><svg id="svg-3"></svg></div></div>
      </section>

      <!-- Optional Column 4: V5 OBB -->
      <section class="col-pane" id="col4-pane" style="display:none;">
        <div class="col-hdr">
          <div class="title"><span>4. Frozen V5 OBB (1024 ref)</span><span id="cnt-col4">0</span></div>
          <div class="controls">
            <label class="chk"><input type="checkbox" class="c4-lyr" data-layer="v5_obb" checked><span class="sw" style="background:#3a86ff"></span>V5 OBB</label>
          </div>
        </div>
        <div class="pane-scroll" data-sync="4"><div class="canvas-box" id="box-4"><img id="img-4"><svg id="svg-4"></svg></div></div>
      </section>
    </div>
  </main>

  <aside class="inspector">
    <div class="card">
      <h3>Page Metadata &amp; Model Counts</h3>
      <div class="kv" id="page-meta-kv"></div>
    </div>
    <div class="card">
      <h3>Selected SEG_L1_V01 Instance</h3>
      <div id="inst-detail" style="color:#9aa4b5;font-size:10px;">Click any SEG envelope in Column 1 to inspect mask/closing stats.</div>
    </div>
    <div class="card">
      <h3>Saved Lossless PNG Diagnostics &amp; Strips</h3>
      <div id="diag-list"></div>
    </div>
  </aside>
</div>

<script src="data/manifest.js"></script>
<script>
(() => {
  const M = window.MASK_REVIEW_MANIFEST;
  document.getElementById("hdr-kernel").textContent = M.frozen_kernel;
  document.getElementById("hdr-counts").textContent = `${M.total_pages} pages (val=${M.val_pages}, test=${M.test_pages}, cov_excl=${M.coverage_excluded_pages})`;

  const COLORS = {
    legacy_masks_xy: "#c77dff",
    raw_mask_components: "#00f5d4",
    closed_mask_components: "#2ec4b6",
    bounded_envelope: "#80ed99",
    raw_pp: "#ff9f1c",
    fitted_pp: "#ffbf69",
    ppv6_official_default: "#f72585",
    ppv6_official_poly: "#4cc9f0",
    ppv6_matched1024_poly: "#fee440",
    v5_obb: "#3a86ff",
  };

  let filtered = M.pages.slice();
  let curPageIdx = 0;
  const PER_PAGE = 20;
  let activePage = null;
  let zoom = 0.5;
  let syncingScroll = false;

  // Synchronized scrolling across all visible columns
  const scrollers = Array.from(document.querySelectorAll(".pane-scroll"));
  for (const sc of scrollers) {
    sc.addEventListener("scroll", () => {
      if (syncingScroll) return;
      syncingScroll = true;
      for (const other of scrollers) {
        if (other !== sc) {
          other.scrollLeft = sc.scrollLeft;
          other.scrollTop = sc.scrollTop;
        }
      }
      syncingScroll = false;
    });
  }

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
    const total = Math.max(1, Math.ceil(filtered.length / PER_PAGE));
    curPageIdx = Math.min(curPageIdx, total - 1);
    document.getElementById("pg-info").textContent = `Page ${curPageIdx + 1}/${total} (${filtered.length})`;
    const list = document.getElementById("page-list");
    list.innerHTML = "";
    for (const p of filtered.slice(curPageIdx * PER_PAGE, (curPageIdx + 1) * PER_PAGE)) {
      const el = document.createElement("div");
      el.className = "page-item" + (activePage && activePage.page_id === p.page_id ? " active" : "");
      el.innerHTML = `<div><strong>${p.page_id}</strong></div>
        <div class="meta">
          <span class="badge">${p.split}</span><span class="badge">${p.provider}</span>
          ${p.in_original_24 ? '<span class="badge orig">Orig-24</span>' : ''}
          ${p.has_disconnected ? '<span class="badge ok">Disc</span>' : ''}
          ${p.has_true_curve ? '<span class="badge ok">Curve</span>' : ''}
          ${p.has_unmatched_gt ? '<span class="badge warn">Unmatched</span>' : ''}
          ${p.coverage_status !== 'pass' ? '<span class="badge warn">' + p.coverage_status + '</span>' : ''}
        </div>`;
      el.onclick = () => loadPage(p.page_id);
      list.appendChild(el);
    }
  }

  function setZoom(z) {
    zoom = Math.max(0.15, Math.min(3.5, z));
    document.getElementById("zoom-lbl").textContent = Math.round(zoom * 100) + "%";
    if (!activePage) return;
    const wpx = (activePage.width * zoom) + "px";
    const hpx = (activePage.height * zoom) + "px";
    for (let k = 1; k <= 4; k++) {
      const box = document.getElementById("box-" + k);
      const img = document.getElementById("img-" + k);
      box.style.width = wpx; box.style.height = hpx;
      img.style.width = wpx; img.style.height = hpx;
    }
  }

  function fitZoom() {
    if (!activePage) return;
    const sc = scrollers[0];
    setZoom(Math.min(1.0, (sc.clientWidth - 18) / Math.max(1, activePage.width)));
  }

  window.__loadPage = function(data) {
    activePage = data;
    renderList();
    for (let k = 1; k <= 4; k++) {
      document.getElementById("img-" + k).src = data.image_rel;
      document.getElementById("svg-" + k).setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);
    }
    fitZoom();
    renderAllCols();
    const L = data.layers;
    document.getElementById("page-meta-kv").innerHTML = [
      ["page_id", data.page_id],
      ["split / provider", `${data.split} / ${data.provider}`],
      ["dimensions", `${data.width} × ${data.height}`],
      ["source_sha256", (data.original_sha256 || "").slice(0, 16) + "..."],
      ["coverage_status", data.coverage_status],
      ["SEG_L1_V01", `${(L.bounded_envelope||[]).length} lines`],
      ["PP-OCRv5 raw/fit", `${(L.raw_pp||[]).length} / ${(L.fitted_pp||[]).length}`],
      ["PP-OCRv6 def/poly/1024", `${(L.ppv6_official_default||[]).length} / ${(L.ppv6_official_poly||[]).length} / ${(L.ppv6_matched1024_poly||[]).length}`],
      ["Frozen V5 OBB", `${(L.v5_obb||[]).length} lines`],
    ].map(([k, v]) => `<div class="k">${k}</div><div>${v}</div>`).join("");
    renderDiagList();
    document.getElementById("inst-detail").innerHTML = `<div style="color:#9aa4b5;font-size:10px;">Click any SEG_L1_V01 envelope in Column 1 to inspect details.</div>`;
  };

  function loadPage(pid) {
    const old = document.getElementById("dyn-page-script");
    if (old) old.remove();
    const s = document.createElement("script");
    s.id = "dyn-page-script";
    s.src = `data/pages/${pid}.js`;
    document.body.appendChild(s);
  }

  function renderCol(svgId, chkClass, cntId, clickable) {
    const svg = document.getElementById(svgId);
    svg.innerHTML = "";
    if (!activePage) return;
    let totalShown = 0;
    for (const cb of document.querySelectorAll("." + chkClass)) {
      if (!cb.checked) continue;
      const layer = cb.dataset.layer;
      const items = activePage.layers[layer] || [];
      totalShown = items.length;
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      for (const item of items) {
        const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
        poly.setAttribute("points", item.points.map(pt => pt.join(",")).join(" "));
        const isV = item.class_id === 1;
        poly.setAttribute("fill", "none");
        poly.setAttribute("stroke", isV && layer === "bounded_envelope" ? "#ff595e" : COLORS[layer]);
        poly.setAttribute("stroke-width", layer === "bounded_envelope" ? "2" : "1.5");
        if (layer === "legacy_masks_xy" || layer === "ppv6_official_default") poly.setAttribute("stroke-dasharray", "4,2");
        if (clickable && layer === "bounded_envelope") {
          poly.setAttribute("class", "poly-hit");
          poly.onclick = () => showInstance(item);
        }
        const t = document.createElementNS("http://www.w3.org/2000/svg", "title");
        t.textContent = `${layer} | cls=${isV ? "V" : "H"} | conf=${item.conf ?? "-"} | pts=${item.points.length}`;
        poly.appendChild(t);
        g.appendChild(poly);
      }
      svg.appendChild(g);
    }
    document.getElementById(cntId).textContent = totalShown + " lines";
  }

  function renderAllCols() {
    renderCol("svg-1", "c1-lyr", "cnt-col1", true);
    renderCol("svg-2", "c2-lyr", "cnt-col2", false);
    renderCol("svg-3", "c3-lyr", "cnt-col3", false);
    renderCol("svg-4", "c4-lyr", "cnt-col4", false);
  }

  function showInstance(item) {
    const diag = (activePage.diagnostics || []).find(d => d.index === item.index);
    document.getElementById("inst-detail").innerHTML = `<div class="kv">
      <div class="k">index</div><div>${item.index}</div>
      <div class="k">class / conf</div><div>${item.class_id === 1 ? "V (1)" : "H (0)"} / ${item.conf}</div>
      <div class="k">method</div><div>${item.envelope_method}</div>
      <div class="k">components</div><div>${item.num_components} (${item.is_disconnected ? "disconnected" : "single"})</div>
      <div class="k">true_curve</div><div>${item.is_truly_curved ? "YES" : "no"} (dev/h=${item.curvature_ratio})</div>
      <div class="k">area_ratio</div><div>${item.area_ratio} (+${item.added_px}px)</div>
    </div>` + (diag ? renderDiagBlock(diag) : "");
  }

  function renderDiagBlock(d) {
    return `<div style="margin-top:6px;border-top:1px solid #2a3040;padding-top:5px;">
      <div style="font-size:10px;color:#cfe2ff;"><strong>${d.reason_tag}</strong> (idx=${d.index})</div>
      ${d.mask_compare_png ? `<div style="font-size:9px;color:#9aa4b5;">Source | Raw Components | Closed (Red=Added)</div><img class="diag-img" src="${d.mask_compare_png}">` : ""}
      ${d.strip_before_png ? `<div style="font-size:9px;color:#9aa4b5;">Strip Before:</div><img class="strip-img" src="${d.strip_before_png}">` : ""}
      ${d.strip_after_png ? `<div style="font-size:9px;color:#9aa4b5;">Strip After:</div><img class="strip-img" src="${d.strip_after_png}">` : ""}
    </div>`;
  }

  function renderDiagList() {
    const diags = (activePage && activePage.diagnostics) || [];
    document.getElementById("diag-list").innerHTML = diags.length
      ? diags.map(renderDiagBlock).join("")
      : `<div style="color:#9aa4b5;font-size:10px;">No saved PNG diagnostics for this page; inspect all native layers across Columns 1-3 above.</div>`;
  }

  document.getElementById("toggle-v5-col").onchange = (e) => {
    const show = e.target.checked;
    document.getElementById("col4-pane").style.display = show ? "flex" : "none";
    document.getElementById("cols-grid").className = "cols-grid " + (show ? "cols-4" : "cols-3");
    fitZoom();
  };
  document.getElementById("f-split").onchange = applyFilters;
  document.getElementById("f-prov").onchange = applyFilters;
  document.getElementById("f-flag").onchange = applyFilters;
  document.getElementById("f-search").oninput = applyFilters;
  document.getElementById("pg-prev").onclick = () => { if (curPageIdx > 0) { curPageIdx--; renderList(); } };
  document.getElementById("pg-next").onclick = () => { curPageIdx++; renderList(); };
  document.getElementById("btn-z-in").onclick = () => setZoom(zoom * 1.25);
  document.getElementById("btn-z-out").onclick = () => setZoom(zoom / 1.25);
  document.getElementById("btn-z-100").onclick = () => setZoom(1.0);
  document.getElementById("btn-z-fit").onclick = fitZoom;
  document.querySelectorAll(".c1-lyr,.c2-lyr,.c3-lyr,.c4-lyr").forEach(cb => { cb.onchange = renderAllCols; });

  applyFilters();
})();
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(html_code, encoding="utf-8")
    return index_path


def run_merge() -> dict[str, Any]:
    ppv6_audit = json.loads((OUT_DIR / "ppocrv6_runtime_audit.json").read_text(encoding="utf-8"))
    ppv6_by_page: dict[str, dict[str, Any]] = {}
    for ln in (OUT_DIR / "ppocrv6_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            ppv6_by_page[r["page_id"]] = r

    teacher_by_page: dict[str, dict[str, Any]] = {}
    for ln in TEACHER_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            teacher_by_page[r["page_id"]] = r

    pages = [json.loads(l) for l in INVENTORY_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_pages = [p for p in pages if p["split"] in ("val", "test")]
    arms = ("ppv6_official_default", "ppv6_official_poly", "ppv6_matched1024_poly")

    # 1. Cross-model agreement vs cached PP-OCRv5 raw & fitted polygons (NOT new GT!)
    agreement: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        for arm in arms:
            agreement[sp][arm] = {
                "vs_raw_ppv5": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
                "vs_fitted_ppv5": {"tp": 0, "fp": 0, "fn": 0, "ious": []},
            }

    pages_dir = OUT_DIR / "data" / "pages"
    for rec in eval_pages:
        pid = rec["page_id"]
        sp = rec["split"]
        v6_rec = ppv6_by_page.get(pid, {}).get("arms", {})
        t_lines = teacher_by_page.get(pid, {}).get("lines", [])
        raw_pp = [{"polygon": np.asarray(x["raw_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_lines if len(x.get("raw_polygon", [])) >= 3]
        fit_pp = [{"polygon": np.asarray(x["fitted_polygon"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x.get("score", 1.0))} for x in t_lines if len(x.get("fitted_polygon", [])) >= 3]

        # Inject PP-OCRv6 layers into per-page JSON + `.js`
        pjson_path = pages_dir / f"{pid}.json"
        if pjson_path.is_file():
            pobj = json.loads(pjson_path.read_text(encoding="utf-8"))
            for arm in arms:
                lines = v6_rec.get(arm, {}).get("lines", [])
                pobj["layers"][arm] = lines
                arm_dets = [{"polygon": np.asarray(x["points"], dtype=np.float64), "class_id": int(x["class_id"]), "conf": float(x["conf"])} for x in lines if len(x.get("points", [])) >= 3]
                if raw_pp:
                    mr = _match_prf1(arm_dets, raw_pp, iou_thresh=0.50)
                    for kk in ("tp", "fp", "fn"):
                        agreement[sp][arm]["vs_raw_ppv5"][kk] += mr[kk]
                    agreement[sp][arm]["vs_raw_ppv5"]["ious"].extend(mr["ious"])
                if fit_pp:
                    mf = _match_prf1(arm_dets, fit_pp, iou_thresh=0.50)
                    for kk in ("tp", "fp", "fn"):
                        agreement[sp][arm]["vs_fitted_ppv5"][kk] += mf[kk]
                    agreement[sp][arm]["vs_fitted_ppv5"]["ious"].extend(mf["ious"])
            compact = json.dumps(pobj, ensure_ascii=False, separators=(",", ":"))
            pjson_path.write_text(compact, encoding="utf-8")
            (pages_dir / f"{pid}.js").write_text(f"window.__loadPage({compact});\n", encoding="utf-8")

    agreement_summary = {
        sp: {
            arm: {
                "cross_model_agreement_vs_raw_ppv5": _summarize_prf1(agreement[sp][arm]["vs_raw_ppv5"]),
                "cross_model_agreement_vs_fitted_ppv5": _summarize_prf1(agreement[sp][arm]["vs_fitted_ppv5"]),
            }
            for arm in arms
        }
        for sp in ("val", "test")
    }

    # 2. Frozen Step1000 RAW 2105 OCR on the exact same 65 heldout Tabelog pages (410 OK GT lines, FP16)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rec_model, rec_mapping, rec_cfg = _load_frozen_step1000(DEFAULT_STEP1000_CKPT, device)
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

    ocr_v6: dict[str, dict[str, Any]] = {
        arm: {"gt_lines": 0, "matched_lines": 0, "edits": 0, "chars": 0, "exact": 0}
        for arm in arms
    }
    for rec in eval_pages:
        if rec["provider"] != "tabelog":
            continue
        stem = Path(rec["rel_path"]).stem
        gts = gt_by_menu.get(stem, [])
        if not gts:
            continue
        rgb_pil = Image.open(ROOT / rec["normalized_rel_path"]).convert("RGB")
        v6_arms = ppv6_by_page.get(rec["page_id"], {}).get("arms", {})
        for g in gts:
            gt_poly = np.asarray(g["obb_polygon"], dtype=np.float64).reshape(-1, 2)
            gt_txt = str(g["text"]).strip()
            if not gt_txt:
                continue
            for arm in arms:
                ocr_v6[arm]["gt_lines"] += 1
                arm_dets = [
                    {"polygon": np.asarray(x["points"], dtype=np.float64), "class_id": int(x["class_id"])}
                    for x in v6_arms.get(arm, {}).get("lines", [])
                    if len(x.get("points", [])) >= 3
                ]
                best_d, best_iou = None, 0.0
                for d in arm_dets:
                    iou = _poly_mask_iou(d["polygon"], gt_poly)
                    if iou > best_iou:
                        best_iou, best_d = iou, d
                if best_d is not None and best_iou >= 0.40:
                    ocr_v6[arm]["matched_lines"] += 1
                    rect = rectify_curved_line_strip(rgb_pil, best_d["polygon"], orientation_flag=best_d["class_id"], target_h=64)
                    pred_txt = predict_long(rec_model, rect["strip"], rec_cfg, rec_mapping, device, precision="fp16", mode="overlap512", orientation=best_d["class_id"])
                    ocr_v6[arm]["edits"] += _levenshtein(pred_txt, gt_txt)
                    ocr_v6[arm]["chars"] += len(gt_txt)
                    if pred_txt == gt_txt:
                        ocr_v6[arm]["exact"] += 1

    ocr_v6_summary = {
        arm: {
            "gt_lines": d["gt_lines"],
            "matched_lines": d["matched_lines"],
            "unmatched_lines": d["gt_lines"] - d["matched_lines"],
            "recall": round(d["matched_lines"] / max(1, d["gt_lines"]), 4),
            "cer": round(d["edits"] / max(1, d["chars"]), 4),
            "exact_match": round(d["exact"] / max(1, d["matched_lines"]), 4),
        }
        for arm, d in ocr_v6.items()
    }

    # 3. Rebuild unified 3-column (+ optional 4th V5 OBB) HTML viewer & update report.json
    index_html = _write_unified_3col_html(OUT_DIR)
    rep_path = OUT_DIR / "report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["ppocrv6_comparator"] = {
        "disclaimer": "PP-OCRv6_small_det is an independent comparator, NOT new ground truth.",
        "license": ppv6_audit["license"],
        "runtime_configs": ppv6_audit["runtime_configs"],
        "arm_summaries": ppv6_audit["arm_summaries"],
        "cross_model_agreement_vs_ppv5": agreement_summary,
        "ocr_full_matched_fp16": ocr_v6_summary,
    }
    rep["review_html"] = str(index_html.relative_to(ROOT).as_posix())
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep["ppocrv6_comparator"]


if __name__ == "__main__":
    res = run_merge()
    print(json.dumps({
        "arm_summaries": res["arm_summaries"],
        "cross_model_agreement_vs_ppv5": res["cross_model_agreement_vs_ppv5"],
        "ocr_full_matched_fp16": res["ocr_full_matched_fp16"],
    }, indent=2, ensure_ascii=False))
