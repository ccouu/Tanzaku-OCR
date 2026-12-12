#!/usr/bin/env python3
"""Interactive 3-Teacher DBNet Polygon Annotation Tool (port 8773).

Workflow:
  - Pre-populates each page with 3/3 + 2/3 Consensus Positive boxes.
  - Lists every conflict & 1/3 box with 1-click teacher candidates (PPv6 / PPv5 / YomiToku),
    plus [Mask (loss_mask=0)] and [All Wrong -> Background].
  - Full vertex editing: drag vertices, drag midpoint '+' handles to curve rectangles into
    multi-point polygons, right-click vertex to delete, draw new rect/polygon, flip H/V, undo.
  - Persists annotations to reviews/det_gold_hw100_annotations.json in training-ready format.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import time
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet

BENCH_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_detector_benchmark_20261207"
FUSION_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/hw100_3teacher_fusion_20261207"
SAVE_PATH = ROOT / "reviews/det_gold_hw100_annotations.json"
DEFAULT_MNV4_CKPT = ROOT / "checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt"
SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


def _bbox(pts: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou_or_cover(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return max(inter / (aa + ab - inter), inter / min(aa, ab))


def _norm_box(b: dict[str, Any], teacher: str) -> dict[str, Any]:
    pts = b.get("points") or b.get("polygon") or []
    ori = int(b["orientation_flag"]) if "orientation_flag" in b else (1 if b.get("is_vertical") else 0)
    return {
        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
        "orientation_flag": ori,
        "teacher": teacher,
        "score": round(float(b.get("score", 1.0)), 4),
    }


def build_default_page_state(
    pid: str,
    raw_v6: list[dict[str, Any]],
    raw_v5: list[dict[str, Any]],
    raw_ym: list[dict[str, Any]],
    fused_page: dict[str, Any],
) -> dict[str, Any]:
    """Build initial editable boxes + conflict queue with per-teacher candidate options."""
    teachers_raw = {
        "v6": [_norm_box(b, "v6") for b in raw_v6 if len(b.get("points") or b.get("polygon") or []) >= 3],
        "v5": [_norm_box(b, "v5") for b in raw_v5 if len(b.get("points") or b.get("polygon") or []) >= 3],
        "ym": [_norm_box(b, "ym") for b in raw_ym if len(b.get("points") or b.get("polygon") or []) >= 3],
    }

    boxes: list[dict[str, Any]] = []
    next_id = 1
    for tier_key, src_tag in (("pos_3of3", "3of3"), ("pos_2of3", "2of3")):
        for item in fused_page.get(tier_key, []):
            boxes.append({
                "id": f"b{next_id}",
                "points": item["points"],
                "orientation_flag": int(item.get("orientation_flag", 0)),
                "ignore": False,
                "source": item.get("reason", src_tag),
                "chosen_from": item.get("chosen_from", ""),
            })
            next_id += 1

    # Build conflict / 1-of-3 review queue with overlapping candidates from each teacher
    conflicts: list[dict[str, Any]] = []
    cid = 1
    for group_key in ("mask_conflict", "mask_1of3"):
        for item in fused_page.get(group_key, []):
            pts = item["points"]
            if len(pts) < 3:
                continue
            ref_bb = _bbox(pts)
            cands: dict[str, list[dict[str, Any]]] = {"v6": [], "v5": [], "ym": []}
            for t in ("v6", "v5", "ym"):
                for tb in teachers_raw[t]:
                    if _bbox_iou_or_cover(ref_bb, _bbox(tb["points"])) >= 0.35:
                        cands[t].append(tb)
            conflicts.append({
                "id": f"c{cid}",
                "reason": item.get("reason", group_key),
                "points": pts,
                "orientation_flag": int(item.get("orientation_flag", 0)),
                "candidates": cands,
                "resolved": False,
                "resolution": None,
            })
            cid += 1

    return {
        "page_id": pid,
        "status": "unreviewed",
        "boxes": boxes,
        "conflicts": conflicts,
        "updated_at": None,
    }


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DBNet Gold Polygon Annotator · 3-Teacher Assisted</title>
<style>
:root{color-scheme:dark;--bg:#0c1116;--panel:#151d25;--panel2:#1b2530;--line:#2b3a47;--ink:#edf3f5;--muted:#93a8b5;
  --c-pos:#22c55e;--c-p2:#38bdf8;--c-man:#a78bfa;--c-mask:#f59e0b;--c-conf:#ef4444;
  --c-v6:#38e8c6;--c-v5:#f6c453;--c-ym:#ff5ea8}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:13px system-ui,sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{padding:8px 14px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{font-size:15px;margin:0;white-space:nowrap}
button,select{background:#22303c;border:1px solid #3c5163;color:var(--ink);padding:5px 10px;border-radius:6px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#66d9ef}
button.active{background:#183a28;border-color:var(--c-pos);color:var(--c-pos);font-weight:600}
button.primary{background:#1b4d33;border-color:#22c55e;color:#dcfce7;font-weight:600}
button.danger{background:#471b1b;border-color:#ef4444;color:#fecaca}
button.warn{background:#453111;border-color:#f59e0b;color:#fde68a}
.badge{padding:2px 7px;border-radius:99px;font:11px monospace;background:#22303c;color:var(--muted)}
.badge.ok{background:#163a26;color:#4ade80}
.workspace{flex:1;display:grid;grid-template-columns:1fr 370px;min-height:0}
.canvas-wrap{position:relative;background:#05080b;overflow:hidden;user-select:none}
.toolbar-float{position:absolute;top:10px;left:10px;z-index:20;display:flex;gap:6px;flex-wrap:wrap;background:#151d25e8;padding:6px 8px;border:1px solid var(--line);border-radius:8px;backdrop-filter:blur(4px)}
.status-float{position:absolute;bottom:10px;left:10px;z-index:20;background:#151d25e8;padding:5px 10px;border:1px solid var(--line);border-radius:7px;font:12px monospace;color:var(--muted)}
.viewport{width:100%;height:100%;overflow:hidden;position:relative;cursor:default}
.stage{position:absolute;top:0;left:0;transform-origin:0 0;line-height:0}
.stage img{display:block;pointer-events:none;user-select:none}
.stage svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
polygon.box-pos{fill:#22c55e1c;stroke:var(--c-pos);stroke-width:2;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.box-p2{fill:#38bdf81c;stroke:var(--c-p2);stroke-width:2;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.box-man{fill:#a78bfa22;stroke:var(--c-man);stroke-width:2.2;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.box-mask{fill:#f59e0b22;stroke:var(--c-mask);stroke-width:2;stroke-dasharray:5 3;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.box-horiz{stroke-dasharray:7 3}
polygon.box-sel{fill:#ffffff22 !important;stroke:#ffffff !important;stroke-width:2.8 !important;stroke-dasharray:none !important}
polygon.conf-box{fill:#ef444424;stroke:var(--c-conf);stroke-width:2;stroke-dasharray:4 2;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.conf-sel{fill:#ef444438;stroke:#ff7b7b;stroke-width:3;stroke-dasharray:none;vector-effect:non-scaling-stroke}
polygon.cand-v6{fill:#38e8c622;stroke:var(--c-v6);stroke-width:2.4;vector-effect:non-scaling-stroke;pointer-events:none}
polygon.cand-v5{fill:#f6c45322;stroke:var(--c-v5);stroke-width:2.4;vector-effect:non-scaling-stroke;pointer-events:none}
polygon.cand-ym{fill:#ff5ea822;stroke:var(--c-ym);stroke-width:2.4;vector-effect:non-scaling-stroke;pointer-events:none}
polygon.raw-bg{fill:none;stroke-width:1.2;opacity:0.45;vector-effect:non-scaling-stroke;pointer-events:none}
circle.v-handle{fill:#fff;stroke:#0c1116;stroke-width:1.5;cursor:move}
circle.v-handle.v-sel{fill:#facc15;stroke:#ef4444;stroke-width:2.2}
circle.m-handle{fill:#38bdf8;stroke:#0c1116;stroke-width:1.2;opacity:0.85;cursor:copy}
circle.m-handle:hover{fill:#22c55e;opacity:1}
rect.marquee{fill:#facc1520;stroke:#facc15;stroke-width:1.8;stroke-dasharray:5 3;vector-effect:non-scaling-stroke;pointer-events:none}
.sidebar{background:var(--panel);border-left:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
.side-sec{padding:10px 12px;border-bottom:1px solid var(--line)}
.side-sec h3{margin:0 0 7px;font-size:13px;display:flex;justify-content:space-between;align-items:center}
.side-scroll{flex:1;overflow:auto;padding:8px 12px}
.row{padding:7px 9px;border:1px solid var(--line);border-radius:7px;margin-bottom:6px;background:var(--panel2);cursor:pointer;font-size:12px}
.row:hover{border-color:#5b7890}
.row.active{border-color:#fff;background:#243444}
.row.resolved{opacity:0.45}
.btn-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px}
.kbd{display:inline-block;padding:1px 5px;border-radius:4px;background:#0c1116;border:1px solid #3c5163;font:11px monospace;color:#cbd5e1;margin-right:4px}
.help{font-size:11.5px;color:var(--muted);line-height:1.55}
label.chk{display:inline-flex;align-items:center;gap:4px;font-size:12px;cursor:pointer}
</style></head><body>
<header>
  <h1>DBNet Gold Polygon Annotator</h1>
  <button id="prevBtn" type="button">← Prev</button>
  <select id="pageSel" style="min-width:290px"></select>
  <button id="nextBtn" type="button">Next →</button>
  <button id="jumpBtn" type="button" title="Jump to retty_100001344399_15337121">Jump 15337121</button>
  <span id="progBadge" class="badge">0 / 100 verified</span>
  <div style="margin-left:auto;display:flex;gap:6px;align-items:center">
    <button id="resetPageBtn" type="button" title="Reset current page to 3-teacher default">Reset Page</button>
    <button id="saveBtn" class="primary" type="button">Save (S)</button>
    <button id="saveNextBtn" class="primary" type="button">Verify & Next →</button>
  </div>
</header>

<div class="workspace">
  <div class="canvas-wrap">
    <div class="toolbar-float">
      <button id="toolSel" class="active" type="button"><span class="kbd">V</span>Select / Edit</button>
      <button id="toolRect" type="button"><span class="kbd">R</span>Add Rect</button>
      <button id="toolPoly" type="button"><span class="kbd">P</span>Add Poly</button>
      <button id="undoBtn" type="button"><span class="kbd">Ctrl+Z</span>Undo</button>
      <button id="zoomIn" type="button">+</button>
      <button id="zoomOut" type="button">−</button>
      <button id="zoomFit" type="button"><span class="kbd">0</span>Fit</button>
      <label class="chk"><input id="chkRaw" type="checkbox">Raw 3 Teachers</label>
      <label class="chk"><input id="chkConf" type="checkbox" checked>Conflicts</label>
    </div>
    <div id="viewport" class="viewport">
      <div id="stage" class="stage">
        <img id="menuImg" alt="menu">
        <svg id="svg"></svg>
      </div>
    </div>
    <div id="statusBar" class="status-float">Ready</div>
  </div>

  <aside class="sidebar">
    <div class="side-sec" id="selPanel">
      <h3>Selected Box <span id="selMeta" class="badge">None</span></h3>
      <div id="selActions" class="help">Click any box to edit vertices. Drag white dots to move; drag blue '+' midpoints to add curve vertices; right-click a vertex to delete.</div>
    </div>

    <div class="side-sec" id="confPanel">
      <h3>Conflict Resolver <span id="confCount" class="badge">0 left</span></h3>
      <div id="confActions" class="help">Click a red dashed conflict box (or press <span class="kbd">Tab</span>) to pick a teacher version, Mask it, or mark All Wrong.</div>
    </div>

    <div class="side-scroll" id="confList"></div>

    <div class="side-sec">
      <div class="help">
        <b>Shortcuts:</b> <span class="kbd">Tab</span>Next conflict · <span class="kbd">1/2/3</span>Pick v6/v5/YM · <span class="kbd">M</span>Mask · <span class="kbd">X</span>All Wrong · <span class="kbd">O</span>Flip H/V · <span class="kbd">Del</span>Delete box · <span class="kbd">Space+Drag</span>Pan · <span class="kbd">Wheel</span>Zoom
      </div>
    </div>
  </aside>
</div>

<script>
'use strict';
const $=id=>document.getElementById(id);
let META=null, PAGE=null, RAW=null, CUR_IDX=0;
let TOOL='select'; // 'select' | 'rect' | 'poly'
let SEL_BOX_ID=null, SEL_CONF_ID=null, PREVIEW_TEACHER=null;
let SEL_VERTS=new Set();
let UNDO_STACK=[];
let SCALE=1, TX=0, TY=0, IMG_W=1, IMG_H=1;
let DRAG=null; // {type:'pan'|'vertex'|'rect', ...}
let POLY_DRAFT=[];
let SPACE_DOWN=false;

function pushUndo(){
  UNDO_STACK.push(JSON.stringify({boxes:PAGE.boxes, conflicts:PAGE.conflicts}));
  if(UNDO_STACK.length>40) UNDO_STACK.shift();
}
function undo(){
  if(!UNDO_STACK.length) return;
  const prev=JSON.parse(UNDO_STACK.pop());
  PAGE.boxes=prev.boxes; PAGE.conflicts=prev.conflicts;
  renderAll();
}

function setTool(t){
  TOOL=t; POLY_DRAFT=[];
  $('toolSel').classList.toggle('active', t==='select');
  $('toolRect').classList.toggle('active', t==='rect');
  $('toolPoly').classList.toggle('active', t==='poly');
  $('viewport').style.cursor = (t==='select') ? 'default' : 'crosshair';
  renderSVG();
}

function applyTransform(){
  $('stage').style.transform = `translate(${TX}px,${TY}px) scale(${SCALE})`;
}
function fitView(){
  const vp=$('viewport').getBoundingClientRect();
  if(!IMG_W || !IMG_H) return;
  SCALE = Math.min((vp.width-24)/IMG_W, (vp.height-24)/IMG_H);
  TX = (vp.width - IMG_W*SCALE)/2;
  TY = (vp.height - IMG_H*SCALE)/2;
  applyTransform();
  renderSVG();
}
function screenToImg(clientX, clientY){
  const vp=$('viewport').getBoundingClientRect();
  return [
    Math.round(((clientX - vp.left - TX) / SCALE)*10)/10,
    Math.round(((clientY - vp.top - TY) / SCALE)*10)/10,
  ];
}

function inferOri(pts){
  const xs=pts.map(p=>p[0]), ys=pts.map(p=>p[1]);
  const w=Math.max(...xs)-Math.min(...xs), h=Math.max(...ys)-Math.min(...ys);
  return h > w*1.15 ? 1 : 0;
}
function nextBoxId(){
  let mx=0;
  for(const b of PAGE.boxes){ const n=parseInt((b.id||'').replace(/\D/g,''))||0; if(n>mx) mx=n; }
  return 'b'+(mx+1);
}

function polyStr(pts){ return pts.map(p=>p[0]+','+p[1]).join(' '); }

function renderSVG(){
  if(!PAGE) return;
  const svg=$('svg');
  svg.setAttribute('viewBox', `0 0 ${IMG_W} ${IMG_H}`);
  let h='';

  if($('chkRaw').checked && RAW){
    for(const [t,col] of [['v6','#38e8c6'],['v5','#f6c453'],['ym','#ff5ea8']]){
      for(const b of (RAW[t]||[])){
        h += `<polygon class="raw-bg" stroke="${col}" points="${polyStr(b.points)}"/>`;
      }
    }
  }

  for(const b of PAGE.boxes){
    const isSel = b.id===SEL_BOX_ID;
    let cls = b.ignore ? 'box-mask' : (b.source==='manual' ? 'box-man' : (b.source==='3of3' ? 'box-pos' : 'box-p2'));
    if(!b.ignore && b.orientation_flag===0) cls += ' box-horiz';
    if(isSel) cls += ' box-sel';
    h += `<polygon data-bid="${b.id}" class="${cls}" points="${polyStr(b.points)}"/>`;
  }

  if($('chkConf').checked){
    for(const c of PAGE.conflicts){
      if(c.resolved) continue;
      const isSel = c.id===SEL_CONF_ID;
      h += `<polygon data-cid="${c.id}" class="${isSel?'conf-sel':'conf-box'}" points="${polyStr(c.points)}"/>`;
    }
  }

  // Preview candidate teacher polygons for selected conflict
  if(SEL_CONF_ID){
    const conf = PAGE.conflicts.find(c=>c.id===SEL_CONF_ID && !c.resolved);
    if(conf){
      const showT = PREVIEW_TEACHER ? [PREVIEW_TEACHER] : ['v6','v5','ym'];
      for(const t of showT){
        for(const cb of (conf.candidates[t]||[])){
          h += `<polygon class="cand-${t}" points="${polyStr(cb.points)}"/>`;
        }
      }
    }
  }

  // Vertex & midpoint handles for selected box
  if(SEL_BOX_ID && TOOL==='select'){
    const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
    if(b){
      const rV = Math.max(3.5, 5.5/SCALE);
      const rM = Math.max(2.8, 4.2/SCALE);
      const n = b.points.length;
      for(let i=0;i<n;i++){
        const p1=b.points[i], p2=b.points[(i+1)%n];
        const mx=(p1[0]+p2[0])/2, my=(p1[1]+p2[1])/2;
        h += `<circle class="m-handle" data-mid="${i}" cx="${mx}" cy="${my}" r="${rM}"/>`;
      }
      for(let i=0;i<n;i++){
        const p=b.points[i];
        const vCls = SEL_VERTS.has(i) ? 'v-handle v-sel' : 'v-handle';
        const rr = SEL_VERTS.has(i) ? rV*1.25 : rV;
        h += `<circle class="${vCls}" data-vid="${i}" cx="${p[0]}" cy="${p[1]}" r="${rr}"/>`;
      }
    }
  }

  // Draft rect / poly
  if(DRAG && DRAG.type==='rect' && DRAG.cur){
    const x0=Math.min(DRAG.x0,DRAG.cur[0]), y0=Math.min(DRAG.y0,DRAG.cur[1]);
    const x1=Math.max(DRAG.x0,DRAG.cur[0]), y1=Math.max(DRAG.y0,DRAG.cur[1]);
    h += `<polygon class="box-man" points="${x0},${y0} ${x1},${y0} ${x1},${y1} ${x0},${y1}"/>`;
  }
  if(DRAG && DRAG.type==='marquee' && DRAG.cur){
    const x0=Math.min(DRAG.x0,DRAG.cur[0]), y0=Math.min(DRAG.y0,DRAG.cur[1]);
    const w=Math.abs(DRAG.cur[0]-DRAG.x0), ht=Math.abs(DRAG.cur[1]-DRAG.y0);
    if(w>=1 || ht>=1) h += `<rect class="marquee" x="${x0}" y="${y0}" width="${w}" height="${ht}"/>`;
  }
  if(TOOL==='poly' && POLY_DRAFT.length){
    const rV = Math.max(3.5, 5/SCALE);
    h += `<polyline fill="none" stroke="#a78bfa" stroke-width="${2.2/SCALE}" points="${polyStr(POLY_DRAFT)}"/>`;
    for(const p of POLY_DRAFT) h += `<circle cx="${p[0]}" cy="${p[1]}" r="${rV}" fill="#a78bfa"/>`;
  }

  svg.innerHTML = h;
}

function renderSidebar(){
  if(!PAGE) return;
  const openConfs = PAGE.conflicts.filter(c=>!c.resolved);
  $('confCount').textContent = `${openConfs.length} left`;
  $('confCount').className = 'badge' + (openConfs.length===0 ? ' ok' : '');

  // Selected box panel
  const selB = PAGE.boxes.find(b=>b.id===SEL_BOX_ID);
  if(selB){
    const oriTxt = selB.orientation_flag===1 ? 'Vertical (V)' : 'Horizontal (H)';
    const vCnt = SEL_VERTS.size;
    $('selMeta').textContent = `${selB.id} · ${selB.points.length} pts · ${oriTxt}` + (vCnt ? ` · ${vCnt}v sel` : '');
    const delVertBtn = vCnt
      ? `<button type="button" class="danger" onclick="deleteSelVerts()"><span class="kbd">Del</span>Remove ${vCnt} Vertex${vCnt>1?'es':''}</button>`
      : `<button type="button" onclick="simplifyBox()">Simplify Poly</button>`;
    $('selActions').innerHTML = `
      <div style="font-size:11.5px;color:var(--muted);margin-bottom:5px">Source: <b>${selB.source}</b> ${selB.chosen_from?`(${selB.chosen_from})`:''} · State: <b>${selB.ignore?'MASKED (loss_mask=0)':'POSITIVE (gt=1)'}</b></div>
      <div class="btn-grid">
        <button type="button" onclick="flipOri()"><span class="kbd">O</span>Flip H ↔ V</button>
        <button type="button" class="warn" onclick="toggleMask()"><span class="kbd">M</span>${selB.ignore?'Set Positive':'Set Masked'}</button>
        <button type="button" onclick="subdivideBox()">+ Subdivide Edges</button>
        ${delVertBtn}
      </div>
      <div style="margin-top:6px"><button type="button" class="danger" style="width:100%" onclick="deleteSelBox()"><span class="kbd">Del</span>Delete Entire Box ${vCnt?'(clear vertex sel first)':''}</button></div>`;
  } else {
    $('selMeta').textContent = `${PAGE.boxes.length} boxes`;
    $('selActions').innerHTML = `<div class="help">Click any box to edit vertices. Drag white dots to move; drag blue midpoint dots to add curve vertices; right-click a vertex to delete.</div>`;
  }

  // Selected conflict panel
  const conf = PAGE.conflicts.find(c=>c.id===SEL_CONF_ID && !c.resolved);
  if(conf){
    const n6=(conf.candidates.v6||[]).length, n5=(conf.candidates.v5||[]).length, ny=(conf.candidates.ym||[]).length;
    $('confActions').innerHTML = `
      <div style="font-size:12px;margin-bottom:6px"><b>${conf.id}</b> · ${conf.reason}</div>
      <div class="btn-grid">
        <button type="button" ${n6?'':'disabled'} onmouseenter="previewT('v6')" onmouseleave="previewT(null)" onclick="resolveConf('v6')" style="border-color:var(--c-v6)"><span class="kbd">1</span>Take PPv6 (${n6})</button>
        <button type="button" ${n5?'':'disabled'} onmouseenter="previewT('v5')" onmouseleave="previewT(null)" onclick="resolveConf('v5')" style="border-color:var(--c-v5)"><span class="kbd">2</span>Take PPv5 (${n5})</button>
        <button type="button" ${ny?'':'disabled'} onmouseenter="previewT('ym')" onmouseleave="previewT(null)" onclick="resolveConf('ym')" style="border-color:var(--c-ym)"><span class="kbd">3</span>Take YomiToku (${ny})</button>
        <button type="button" class="warn" onclick="resolveConf('mask')"><span class="kbd">M</span>Keep Masked</button>
      </div>
      <div style="margin-top:6px"><button type="button" class="danger" style="width:100%" onclick="resolveConf('drop')"><span class="kbd">X</span>All Wrong (Drop → Background)</button></div>`;
  } else {
    $('confActions').innerHTML = openConfs.length
      ? `<div class="help">Press <span class="kbd">Tab</span> or click a conflict below to review.</div>`
      : `<div class="help" style="color:#4ade80">All conflicts resolved on this page! You can still add/edit boxes or click <b>Verify & Next →</b>.</div>`;
  }

  // Conflict list
  $('confList').innerHTML = PAGE.conflicts.map(c=>{
    const n6=(c.candidates.v6||[]).length, n5=(c.candidates.v5||[]).length, ny=(c.candidates.ym||[]).length;
    const act = c.id===SEL_CONF_ID ? ' active' : '';
    const res = c.resolved ? ' resolved' : '';
    const tag = c.resolved ? `[${c.resolution}]` : `v6:${n6} v5:${n5} ym:${ny}`;
    return `<div class="row${act}${res}" onclick="focusConflict('${c.id}')"><b>${c.id}</b> ${c.reason} <span style="float:right;color:var(--muted)">${tag}</span></div>`;
  }).join('');

  $('statusBar').textContent = `Page: ${PAGE.page_id} [${PAGE.status}] · Pos: ${PAGE.boxes.filter(b=>!b.ignore).length} · Masked: ${PAGE.boxes.filter(b=>b.ignore).length} · Open conflicts: ${openConfs.length} · Zoom: ${Math.round(SCALE*100)}%`;
}

function renderAll(){ renderSVG(); renderSidebar(); }

window.previewT = function(t){ PREVIEW_TEACHER=t; renderSVG(); };

window.focusConflict = function(cid){
  SEL_CONF_ID = cid; SEL_BOX_ID = null; PREVIEW_TEACHER = null;
  const c = PAGE.conflicts.find(x=>x.id===cid);
  if(c){
    const xs=c.points.map(p=>p[0]), ys=c.points.map(p=>p[1]);
    const cx=(Math.min(...xs)+Math.max(...xs))/2, cy=(Math.min(...ys)+Math.max(...ys))/2;
    const vp=$('viewport').getBoundingClientRect();
    SCALE = Math.max(SCALE, 1.35);
    TX = vp.width/2 - cx*SCALE;
    TY = vp.height/2 - cy*SCALE;
    applyTransform();
  }
  renderAll();
};

function nextOpenConflict(){
  const open = PAGE.conflicts.filter(c=>!c.resolved);
  if(!open.length){ SEL_CONF_ID=null; renderAll(); return; }
  const idx = open.findIndex(c=>c.id===SEL_CONF_ID);
  focusConflict(open[(idx+1)%open.length].id);
}

window.resolveConf = function(choice){
  const c = PAGE.conflicts.find(x=>x.id===SEL_CONF_ID && !x.resolved);
  if(!c) return;
  pushUndo();
  if(choice==='v6' || choice==='v5' || choice==='ym'){
    const list = c.candidates[choice] || [];
    if(!list.length) return;
    let lastId=null;
    for(const cb of list){
      lastId = nextBoxId();
      PAGE.boxes.push({
        id: lastId,
        points: cb.points.map(p=>[p[0],p[1]]),
        orientation_flag: cb.orientation_flag,
        ignore: false,
        source: 'resolved_'+choice,
        chosen_from: choice,
      });
    }
    SEL_BOX_ID = lastId;
  } else if(choice==='mask'){
    PAGE.boxes.push({
      id: nextBoxId(),
      points: c.points.map(p=>[p[0],p[1]]),
      orientation_flag: c.orientation_flag,
      ignore: true,
      source: 'masked_user',
      chosen_from: 'mask',
    });
  }
  // choice === 'drop' -> simply don't add to boxes (becomes clean background 0)
  c.resolved = true;
  c.resolution = choice;
  PREVIEW_TEACHER = null;
  SEL_CONF_ID = null;
  renderAll();
  // Auto-advance to next open conflict if any
  const rem = PAGE.conflicts.find(x=>!x.resolved);
  if(rem) focusConflict(rem.id);
};

window.flipOri = function(){
  const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
  if(!b) return;
  pushUndo(); b.orientation_flag = b.orientation_flag ? 0 : 1; renderAll();
};
window.toggleMask = function(){
  const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
  if(!b) return;
  pushUndo(); b.ignore = !b.ignore; renderAll();
};
window.subdivideBox = function(){
  const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
  if(!b || b.points.length>=24) return;
  pushUndo();
  const out=[], n=b.points.length;
  for(let i=0;i<n;i++){
    const p1=b.points[i], p2=b.points[(i+1)%n];
    out.push(p1);
    out.push([Math.round((p1[0]+p2[0])*5)/10, Math.round((p1[1]+p2[1])*5)/10]);
  }
  b.points = out; renderAll();
};
window.deleteSelVerts = function(){
  const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
  if(!b || !SEL_VERTS.size) return;
  const maxRem = b.points.length - 3;
  if(maxRem <= 0) return;
  pushUndo();
  const idxs = [...SEL_VERTS].filter(i=>i>=0 && i<b.points.length).sort((a,c)=>c-a).slice(0, maxRem);
  for(const i of idxs) b.points.splice(i, 1);
  SEL_VERTS.clear();
  renderAll();
};
window.simplifyBox = function(){
  const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
  if(!b || b.points.length <= 4) return;
  pushUndo();
  // Remove collinear/redundant vertices with smallest perpendicular deviation
  let pts = b.points.slice();
  const target = Math.max(4, Math.min(8, Math.ceil(pts.length / 2)));
  while(pts.length > target){
    let minD = Infinity, minI = -1;
    const n = pts.length;
    for(let i=0;i<n;i++){
      const a=pts[(i-1+n)%n], p=pts[i], c=pts[(i+1)%n];
      const dx=c[0]-a[0], dy=c[1]-a[1], len=Math.hypot(dx,dy)||1e-6;
      const d = Math.abs(dy*p[0] - dx*p[1] + c[0]*a[1] - c[1]*a[0]) / len;
      if(d < minD){ minD = d; minI = i; }
    }
    if(minI < 0) break;
    pts.splice(minI, 1);
  }
  b.points = pts;
  SEL_VERTS.clear();
  renderAll();
};
window.deleteSelBox = function(){
  if(!SEL_BOX_ID) return;
  pushUndo();
  PAGE.boxes = PAGE.boxes.filter(x=>x.id!==SEL_BOX_ID);
  SEL_BOX_ID = null; SEL_VERTS.clear(); renderAll();
};

async function savePage(markVerified){
  if(!PAGE) return;
  if(markVerified) PAGE.status = 'verified';
  else if(PAGE.status==='unreviewed') PAGE.status = 'in_progress';
  const r = await fetch(`/api/page/${encodeURIComponent(PAGE.page_id)}`, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(PAGE),
  });
  const res = await r.json();
  META.statuses[PAGE.page_id] = PAGE.status;
  updatePageDropdown();
  $('statusBar').textContent = `Saved ${PAGE.page_id} (${PAGE.status}) · ${res.verified_count}/${META.menus.length} verified`;
}

async function loadPage(idx){
  CUR_IDX = (idx + META.menus.length) % META.menus.length;
  const pid = META.menus[CUR_IDX].page_id;
  $('pageSel').value = pid;
  UNDO_STACK=[]; SEL_BOX_ID=null; SEL_CONF_ID=null; SEL_VERTS.clear(); POLY_DRAFT=[];
  const res = await fetch(`/api/page/${encodeURIComponent(pid)}`).then(r=>r.json());
  PAGE = res.state; RAW = res.raw;
  const img = $('menuImg');
  img.onload = ()=>{ IMG_W=img.naturalWidth; IMG_H=img.naturalHeight; fitView(); renderAll(); };
  img.src = `/img/${encodeURIComponent(pid)}`;
}

function updatePageDropdown(){
  const ver = Object.values(META.statuses).filter(s=>s==='verified').length;
  $('progBadge').textContent = `${ver} / ${META.menus.length} verified`;
  $('progBadge').className = 'badge' + (ver>0 ? ' ok' : '');
  const cur = META.menus[CUR_IDX] ? META.menus[CUR_IDX].page_id : '';
  $('pageSel').innerHTML = META.menus.map((m,i)=>{
    const st = META.statuses[m.page_id] || 'unreviewed';
    const mark = st==='verified' ? '✓ ' : (st==='in_progress' ? '● ' : '○ ');
    return `<option value="${m.page_id}">${mark}${i+1}. ${m.page_id} (R${m.rating})</option>`;
  }).join('');
  if(cur) $('pageSel').value = cur;
}

// Mouse / Wheel / Keyboard handlers
function bindEvents(){
  const vp=$('viewport'), svg=$('svg');

  vp.addEventListener('wheel', e=>{
    e.preventDefault();
    const rect=vp.getBoundingClientRect();
    const mx=e.clientX-rect.left, my=e.clientY-rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 1/1.15;
    const ns = Math.max(0.15, Math.min(8, SCALE*factor));
    TX = mx - (mx-TX)*(ns/SCALE);
    TY = my - (my-TY)*(ns/SCALE);
    SCALE = ns;
    applyTransform(); renderSVG();
  }, {passive:false});

  vp.addEventListener('mousedown', e=>{
    if(e.button===1 || (e.button===0 && SPACE_DOWN)){
      DRAG = {type:'pan', sx:e.clientX, sy:e.clientY, tx:TX, ty:TY};
      return;
    }
    if(e.button!==0) return;

    const pt = screenToImg(e.clientX, e.clientY);
    if(TOOL==='rect'){
      DRAG = {type:'rect', x0:pt[0], y0:pt[1], cur:pt};
      return;
    }
    if(TOOL==='poly'){
      POLY_DRAFT.push(pt);
      renderSVG();
      return;
    }

    // Select / Vertex / Midpoint
    const vid = e.target.getAttribute && e.target.getAttribute('data-vid');
    if(vid!==null && SEL_BOX_ID){
      const vi = parseInt(vid);
      if(e.shiftKey){
        if(SEL_VERTS.has(vi)) SEL_VERTS.delete(vi); else SEL_VERTS.add(vi);
        renderAll();
      } else {
        SEL_VERTS = new Set([vi]);
        DRAG = {type:'vertex', bid:SEL_BOX_ID, vi:vi, pushed:false};
        renderAll();
      }
      return;
    }
    const mid = e.target.getAttribute && e.target.getAttribute('data-mid');
    if(mid!==null && SEL_BOX_ID){
      const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
      if(b){
        pushUndo();
        const insIdx = parseInt(mid)+1;
        b.points.splice(insIdx, 0, pt);
        SEL_VERTS = new Set([insIdx]);
        DRAG = {type:'vertex', bid:SEL_BOX_ID, vi:insIdx, pushed:true};
        renderAll();
      }
      return;
    }
    const cid = e.target.getAttribute && e.target.getAttribute('data-cid');
    const bid = e.target.getAttribute && e.target.getAttribute('data-bid');
    if(SEL_BOX_ID && (e.shiftKey || bid===SEL_BOX_ID || (!bid && !cid))){
      DRAG = {type:'marquee', x0:pt[0], y0:pt[1], cur:pt, sx:e.clientX, sy:e.clientY, additive:e.shiftKey, clickedEmpty:(!bid && !cid && !e.shiftKey), clickedBid:bid};
      return;
    }
    if(cid){ SEL_CONF_ID=cid; SEL_BOX_ID=null; SEL_VERTS.clear(); renderAll(); return; }
    if(bid){ SEL_BOX_ID=bid; SEL_CONF_ID=null; SEL_VERTS.clear(); renderAll(); return; }
    SEL_BOX_ID=null; SEL_CONF_ID=null; SEL_VERTS.clear(); renderAll();
  });

  window.addEventListener('mousemove', e=>{
    if(!DRAG) return;
    if(DRAG.type==='pan'){
      TX = DRAG.tx + (e.clientX - DRAG.sx);
      TY = DRAG.ty + (e.clientY - DRAG.sy);
      applyTransform();
    } else if(DRAG.type==='vertex'){
      const b = PAGE.boxes.find(x=>x.id===DRAG.bid);
      if(b){
        if(!DRAG.pushed){ pushUndo(); DRAG.pushed=true; }
        b.points[DRAG.vi] = screenToImg(e.clientX, e.clientY);
        renderSVG();
      }
    } else if(DRAG.type==='rect' || DRAG.type==='marquee'){
      DRAG.cur = screenToImg(e.clientX, e.clientY);
      renderSVG();
    }
  });

  window.addEventListener('mouseup', e=>{
    if(!DRAG) return;
    if(DRAG.type==='rect' && DRAG.cur){
      const x0=Math.min(DRAG.x0,DRAG.cur[0]), y0=Math.min(DRAG.y0,DRAG.cur[1]);
      const x1=Math.max(DRAG.x0,DRAG.cur[0]), y1=Math.max(DRAG.y0,DRAG.cur[1]);
      if((x1-x0)>=4 && (y1-y0)>=4){
        pushUndo();
        const pts=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
        const id=nextBoxId();
        PAGE.boxes.push({id, points:pts, orientation_flag:inferOri(pts), ignore:false, source:'manual', chosen_from:'human'});
        SEL_BOX_ID=id;
        setTool('select');
      }
    }
    if(DRAG.type==='marquee' && DRAG.cur && SEL_BOX_ID){
      const moved = Math.hypot(e.clientX - DRAG.sx, e.clientY - DRAG.sy);
      if(moved >= 5){
        const x0=Math.min(DRAG.x0,DRAG.cur[0]), y0=Math.min(DRAG.y0,DRAG.cur[1]);
        const x1=Math.max(DRAG.x0,DRAG.cur[0]), y1=Math.max(DRAG.y0,DRAG.cur[1]);
        const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
        if(b){
          if(!DRAG.additive) SEL_VERTS.clear();
          b.points.forEach((p, idx)=>{
            if(p[0]>=x0 && p[0]<=x1 && p[1]>=y0 && p[1]<=y1) SEL_VERTS.add(idx);
          });
        }
      } else {
        if(DRAG.clickedEmpty){ SEL_BOX_ID=null; SEL_VERTS.clear(); }
        else if(DRAG.clickedBid===SEL_BOX_ID){ SEL_VERTS.clear(); }
      }
    }
    DRAG=null;
    renderAll();
  });

  vp.addEventListener('dblclick', e=>{
    if(TOOL==='poly' && POLY_DRAFT.length>=3){
      pushUndo();
      const pts=POLY_DRAFT.slice();
      const id=nextBoxId();
      PAGE.boxes.push({id, points:pts, orientation_flag:inferOri(pts), ignore:false, source:'manual', chosen_from:'human'});
      SEL_BOX_ID=id; POLY_DRAFT=[];
      setTool('select'); renderAll();
    }
  });

  // Right-click vertex to delete
  vp.addEventListener('contextmenu', e=>{
    const vid = e.target.getAttribute && e.target.getAttribute('data-vid');
    if(vid!==null && SEL_BOX_ID){
      e.preventDefault();
      const b = PAGE.boxes.find(x=>x.id===SEL_BOX_ID);
      if(b && b.points.length>3){
        pushUndo(); b.points.splice(parseInt(vid),1); renderAll();
      }
    }
  });

  document.addEventListener('keydown', e=>{
    if(e.target.tagName==='SELECT' || e.target.tagName==='INPUT') return;
    if(e.code==='Space'){ SPACE_DOWN=true; $('viewport').style.cursor='grab'; e.preventDefault(); return; }
    if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==='z'){ e.preventDefault(); undo(); return; }
    const k = e.key.toLowerCase();
    if(e.key==='Tab'){ e.preventDefault(); nextOpenConflict(); return; }
    if(e.key==='Enter' && TOOL==='poly' && POLY_DRAFT.length>=3){
      pushUndo();
      const id=nextBoxId();
      PAGE.boxes.push({id, points:POLY_DRAFT.slice(), orientation_flag:inferOri(POLY_DRAFT), ignore:false, source:'manual', chosen_from:'human'});
      SEL_BOX_ID=id; POLY_DRAFT=[]; setTool('select'); renderAll(); return;
    }
    if(e.key==='Escape'){
      if(SEL_VERTS.size){ SEL_VERTS.clear(); renderAll(); return; }
      POLY_DRAFT=[]; setTool('select'); return;
    }
    if(k==='v') setTool('select');
    else if(k==='r') setTool('rect');
    else if(k==='p') setTool('poly');
    else if(k==='0') fitView();
    else if(k==='s'){ e.preventDefault(); savePage(false); }
    else if(k==='o' && SEL_BOX_ID) flipOri();
    else if(k==='m'){ if(SEL_CONF_ID) resolveConf('mask'); else if(SEL_BOX_ID) toggleMask(); }
    else if(k==='x' && SEL_CONF_ID) resolveConf('drop');
    else if(k==='1' && SEL_CONF_ID) resolveConf('v6');
    else if(k==='2' && SEL_CONF_ID) resolveConf('v5');
    else if(k==='3' && SEL_CONF_ID) resolveConf('ym');
    else if((e.key==='Delete' || e.key==='Backspace') && SEL_BOX_ID){
      e.preventDefault();
      if(SEL_VERTS.size > 0) deleteSelVerts(); else deleteSelBox();
    }
  });
  document.addEventListener('keyup', e=>{
    if(e.code==='Space'){ SPACE_DOWN=false; $('viewport').style.cursor = (TOOL==='select')?'default':'crosshair'; }
  });

  $('toolSel').onclick = ()=>setTool('select');
  $('toolRect').onclick = ()=>setTool('rect');
  $('toolPoly').onclick = ()=>setTool('poly');
  $('undoBtn').onclick = undo;
  $('zoomIn').onclick = ()=>{ SCALE=Math.min(8,SCALE*1.25); applyTransform(); renderSVG(); };
  $('zoomOut').onclick = ()=>{ SCALE=Math.max(0.15,SCALE/1.25); applyTransform(); renderSVG(); };
  $('zoomFit').onclick = fitView;
  $('chkRaw').onchange = renderSVG;
  $('chkConf').onchange = renderSVG;
  $('prevBtn').onclick = ()=>loadPage(CUR_IDX-1);
  $('nextBtn').onclick = ()=>loadPage(CUR_IDX+1);
  $('pageSel').onchange = ()=>{ const i=META.menus.findIndex(m=>m.page_id===$('pageSel').value); if(i>=0) loadPage(i); };
  $('jumpBtn').onclick = ()=>{ const i=META.menus.findIndex(m=>m.page_id==='retty_100001344399_15337121'); if(i>=0) loadPage(i); };
  $('saveBtn').onclick = ()=>savePage(false);
  $('saveNextBtn').onclick = async()=>{ await savePage(true); loadPage(CUR_IDX+1); };
  $('resetPageBtn').onclick = async()=>{
    if(!confirm('Reset this page back to 3-teacher default?')) return;
    await fetch(`/api/reset/${encodeURIComponent(PAGE.page_id)}`, {method:'POST'});
    META.statuses[PAGE.page_id]='unreviewed'; updatePageDropdown(); loadPage(CUR_IDX);
  };
}

fetch('/api/meta').then(r=>r.json()).then(d=>{
  META=d; bindEvents(); updatePageDropdown(); loadPage(0);
});
</script></body></html>
"""


def _run_mnv4_proposals_for_dir(
    images_dir: Path,
    det_ckpt: Path,
    cache_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, dict[str, Any]]]:
    """Deduplicate images by SHA-256 and pre-populate initial polygons using our polished MNv4-Med 2-ch DBNet."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_files = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: (" (1)" in p.stem, p.name),
    )
    seen_sha: set[str] = set()
    menus: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    dup_count = 0
    for p in raw_files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen_sha:
            dup_count += 1
            continue
        seen_sha.add(h)
        pid = p.stem
        img_map[pid] = p.resolve()
        menus.append({"page_id": pid, "rating": "HW2", "batch": images_dir.name, "sha256": h[:16]})

    print(f"[ANNOTATOR] Found {len(menus)} unique images in {images_dir} (skipped {dup_count} exact SHA duplicates)", flush=True)

    cached_pages: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if obj.get("det_ckpt") == str(det_ckpt.resolve()):
                cached_pages = obj.get("pages", {})
        except Exception:
            cached_pages = {}

    missing = [m["page_id"] for m in menus if m["page_id"] not in cached_pages]
    if missing:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(det_ckpt), map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        has_embed = any(k.startswith("embed_head.") for k in sd.keys())
        acfg = ck.get("arch_cfg", {"embed_dim": 8}) if (isinstance(ck, dict) and has_embed) else {}
        model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2, enable_embed=has_embed, **acfg).to(device).eval()
        model.load_state_dict(sd, strict=True)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        S = 960
        t0 = time.perf_counter()
        with torch.inference_mode():
            for pid in missing:
                with Image.open(img_map[pid]) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                src_h, src_w = rgb.shape[:2]
                scale = min(S / float(src_w), S / float(src_h))
                nw, nh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
                canvas = np.zeros((S, S, 3), dtype=np.float32)
                canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                x = torch.from_numpy(((canvas - mean) / std).transpose(2, 0, 1))[None].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    prob = model(x)["prob"][0].float().cpu().numpy()
                preds = decode_2ch_dbnet(
                    prob, src_w, src_h, nw, nh,
                    thresh=0.22, box_thresh=0.45, unclip_cross=2.10, unclip_along=1.10,
                    split_v_tail_h_price=True,
                )
                boxes = []
                for bi, pred in enumerate(preds, 1):
                    pts = [[round(float(px), 1), round(float(py), 1)] for px, py in pred["polygon"]]
                    boxes.append({
                        "id": f"b{bi}",
                        "points": pts,
                        "orientation_flag": int(pred["orientation_flag"]),
                        "ignore": False,
                        "source": "mnv4_med_2ch",
                        "chosen_from": det_ckpt.name,
                    })
                cached_pages[pid] = {
                    "page_id": pid,
                    "status": "unreviewed",
                    "boxes": boxes,
                    "conflicts": [],
                    "updated_at": None,
                }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"det_ckpt": str(det_ckpt.resolve()), "pages": cached_pages}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[ANNOTATOR] Pre-ran MNv4-Med 2-ch DBNet on {len(missing)} pages in {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)

    return menus, img_map, cached_pages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port_pos", nargs="?", type=int, default=None)
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--images-dir", type=Path, default=None, help="Directory of custom/HW images to annotate with MNv4-Med own detections.")
    ap.add_argument("--save-path", type=Path, default=None, help="Output JSON path for verified annotations.")
    ap.add_argument("--det-checkpoint", type=Path, default=DEFAULT_MNV4_CKPT, help="MNv4-Med 2-ch DBNet checkpoint for default proposals.")
    args = ap.parse_args()
    port = args.port_pos if args.port_pos is not None else args.port

    save_path = args.save_path.resolve() if args.save_path else SAVE_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_map: dict[str, Path] = {}
    raw_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    menus: list[dict[str, Any]] = []
    mnv4_default_pages: dict[str, dict[str, Any]] | None = None
    def_pad = def_ym = fused_all = None

    if args.images_dir is not None:
        img_dir = args.images_dir.resolve()
        cache_p = ROOT / "outputs/detection" / f"annotator_proposals_{img_dir.name}.json"
        menus, img_map, mnv4_default_pages = _run_mnv4_proposals_for_dir(img_dir, args.det_checkpoint.resolve(), cache_p)
        for m in menus:
            pid = m["page_id"]
            raw_map[pid] = {"v6": [], "v5": [], "ym": []}
        source_tag = f"mnv4_med_own_{img_dir.name}"
    else:
        samples = json.loads((BENCH_DIR / "sampled_100_hw_menus.json").read_text(encoding="utf-8"))
        def_pad = json.loads((BENCH_DIR / "paddle_detectors_hw100.json").read_text(encoding="utf-8"))
        def_ym = json.loads((BENCH_DIR / "yomitoku_hw100.json").read_text(encoding="utf-8"))
        fused_all = json.loads((FUSION_DIR / "fused_3teachers_hw100.json").read_text(encoding="utf-8"))["default_thresh"]["pages"]
        for item in samples:
            pid = item["page_id"]
            img_map[pid] = Path(item["image_abs"])
            menus.append({"page_id": pid, "rating": item.get("rating", "?"), "batch": item.get("batch", "")})
            v6 = def_pad["ppocrv6_small"]["pages"].get(pid, {}).get("boxes", [])
            v5 = def_pad["ppocrv5_server"]["pages"].get(pid, {}).get("boxes", [])
            ym = def_ym["pages"].get(pid, {}).get("boxes", [])
            raw_map[pid] = {
                "v6": [_norm_box(b, "v6") for b in v6],
                "v5": [_norm_box(b, "v5") for b in v5],
                "ym": [_norm_box(b, "ym") for b in ym],
            }
        source_tag = "hw100_default_thresh_3teacher"

    saved_db: dict[str, dict[str, Any]] = {}
    if save_path.is_file():
        try:
            saved_db = json.loads(save_path.read_text(encoding="utf-8")).get("pages", {})
        except Exception:
            saved_db = {}

    def persist() -> None:
        payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_benchmark": source_tag,
            "images_dir": str(args.images_dir.resolve()) if args.images_dir else None,
            "pages": saved_db,
        }
        tmp = save_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(save_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/meta":
                statuses = {m["page_id"]: saved_db.get(m["page_id"], {}).get("status", "unreviewed") for m in menus}
                self._json({"menus": menus, "statuses": statuses})
                return
            if path.startswith("/api/page/"):
                pid = unquote(path[len("/api/page/"):])
                if pid not in img_map:
                    self.send_error(404)
                    return
                if pid in saved_db:
                    state = saved_db[pid]
                elif mnv4_default_pages is not None:
                    state = mnv4_default_pages[pid]
                else:
                    v6 = def_pad["ppocrv6_small"]["pages"].get(pid, {}).get("boxes", [])
                    v5 = def_pad["ppocrv5_server"]["pages"].get(pid, {}).get("boxes", [])
                    ym = def_ym["pages"].get(pid, {}).get("boxes", [])
                    state = build_default_page_state(pid, v6, v5, ym, fused_all.get(pid, {}))
                self._json({"state": state, "raw": raw_map[pid]})
                return
            if path.startswith("/img/"):
                pid = unquote(path[len("/img/"):])
                p = img_map.get(pid)
                if p and p.is_file():
                    data = p.read_bytes()
                    ext = p.suffix.lower()
                    ctype = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/page/"):
                pid = unquote(path[len("/api/page/"):])
                nbytes = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                body["page_id"] = pid
                body["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                saved_db[pid] = body
                persist()
                ver = sum(1 for v in saved_db.values() if v.get("status") == "verified")
                self._json({"ok": True, "verified_count": ver})
                return
            if path.startswith("/api/reset/"):
                pid = unquote(path[len("/api/reset/"):])
                saved_db.pop(pid, None)
                persist()
                self._json({"ok": True})
                return
            self.send_error(404)

    class ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True
        address_family = socket.AF_INET

    srv = ReusableServer(("127.0.0.1", port), Handler)
    print(f"DBNet Gold Polygon Annotator ready: http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
