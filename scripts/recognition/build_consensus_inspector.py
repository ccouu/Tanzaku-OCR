#!/usr/bin/env python3
"""Build interactive 3-Model Agreement-Rate Inspector & Manual Crop Selection Tool.

Generates:
  - <out-dir>/index.html          (rich interactive UI: agreement buckets, prefecture/restaurant/text filters,
                                   bulk-select bucket, individual toggle, editable label, JSONL export)
  - <out-dir>/data.json           (all crop records with relative image URLs)
  - <out-dir>/serve_inspector.py  (tiny zero-dep HTTP server serving index.html + crop images + POST /save)

Zero cloud VLM calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Retty Batch 8 — 3-Model Consensus Crop Inspector</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --fg:#f1f5f9; --acc:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; --border:#334155; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--fg); }
  header { position:sticky; top:0; z-index:20; background:#0b1220; border-bottom:1px solid var(--border); padding:12px 18px; }
  h1 { margin:0 0 8px; font-size:17px; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .stats { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  .pill { padding:4px 10px; border-radius:999px; font-size:12px; cursor:pointer; border:1px solid var(--border); background:var(--card); color:var(--fg); }
  .pill.active { border-color:var(--acc); background:#0c4a6e; font-weight:600; }
  .controls { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  input, select, button { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }
  button { cursor:pointer; }
  button.primary { background:#0284c7; border-color:#0369a1; font-weight:600; }
  button.ok { background:#15803d; border-color:#166534; font-weight:600; }
  main { padding:14px 18px 80px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(360px, 1fr)); gap:12px; }
  .card { background:var(--card); border:2px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:8px; }
  .card.low-conf { border-color:#f59e0b; box-shadow: inset 4px 0 0 #f59e0b; }
  .card.selected { border-color:var(--ok); background:#132a24; }
  .card.selected.low-conf { box-shadow: inset 4px 0 0 #f59e0b; }
  .conf-badge { padding:2px 6px; border-radius:999px; font-size:10px; font-weight:700; }
  .conf-low { background:#78350f; color:#fde047; }
  .conf-hi { background:#1e3a5f; color:#7dd3fc; }
  .unseen-badge { padding:2px 6px; border-radius:999px; font-size:10px; font-weight:700; background:#0e7490; color:#cffafe; }
  .rot-badge { padding:2px 6px; border-radius:999px; font-size:10px; font-weight:700; background:#581c87; color:#e9d5ff; }
  .rot-row { display:flex; gap:4px; align-items:center; font-size:11px; color:var(--muted); }
  .rot-btn { padding:2px 7px; font-size:11px; border-radius:5px; }
  .rot-btn.active { background:#7e22ce; border-color:#a855f7; color:#fff; font-weight:700; }
  .card-head { display:flex; justify-content:space-between; align-items:center; font-size:11px; color:var(--muted); gap:6px; }
  .badge { padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; }
  .b-3of3 { background:#14532d; color:#86efac; }
  .b-2of3 { background:#713f12; color:#fde047; }
  .b-0of3 { background:#7f1d1d; color:#fca5a5; }
  .img-wrap { background:#020617; border-radius:6px; padding:6px; display:flex; justify-content:center; align-items:center; min-height:64px; max-height:140px; overflow:hidden; cursor:pointer; position:relative; }
  .img-wrap:hover::after { content:"Click image to unselect (drop)"; position:absolute; bottom:4px; right:6px; font-size:10px; background:rgba(15,23,42,0.85); color:#cbd5e1; padding:2px 6px; border-radius:4px; }
  .img-wrap img { max-width:100%; max-height:128px; object-fit:contain; }
  .preds { display:grid; grid-template-columns:72px 1fr 68px; gap:5px 6px; font-size:13px; align-items:center; }
  .preds .lbl { color:var(--muted); font-size:11px; }
  .preds .val { font-family:"Yu Gothic","Meiryo",sans-serif; background:#0f172a; padding:4px 7px; border-radius:4px; word-break:break-all; min-height:26px; }
  .preds .sel-btn { padding:4px 6px; font-size:11px; text-align:center; }
  .preds .sel-btn.chosen { background:#15803d; border-color:#22c55e; color:#fff; font-weight:700; }
  .card-foot { display:flex; gap:6px; align-items:center; }
  .card-foot input { flex:1; font-size:13px; }
  button.vlm-btn { font-size:12px; padding:5px 9px; white-space:nowrap; }
  button.vlm-btn.chosen { background:#15803d; border-color:#22c55e; color:#fff; font-weight:700; }
  .pager { display:flex; gap:8px; align-items:center; justify-content:center; margin-top:16px; }
</style>
</head>
<body>
<header>
  <h1>
    <span>Retty Batch 8 — 3-Model Agreement Inspector</span>
    <span id="selCount" style="font-size:13px;color:#86efac;"></span>
  </h1>
  <div class="stats" id="bucketBar"></div>
  <div class="controls">
    <select id="prefFilter"><option value="">All Prefectures</option></select>
    <input id="searchBox" placeholder="Search text / restaurant / page..." style="width:220px;" />
    <select id="selFilter">
      <option value="all">All (Selected + Dropped)</option>
      <option value="selected">Selected Only (All Green)</option>
      <option value="gt">Selected: Ground Truth</option>
      <option value="vlm">Selected: Send to VLM</option>
      <option value="rotated">↻ Has Rotation Correction</option>
      <option value="unselected">Unselected (Dropped)</option>
    </select>
    <select id="confFilter">
      <option value="all">All L4 Char Conf</option>
      <option value="lt85">⚠ L4 Any Char &lt; 85% (Highlighted)</option>
      <option value="ge85">✓ L4 All Chars ≥ 85%</option>
    </select>
    <select id="seenFilter">
      <option value="all">All Crops (Seen + Unseen)</option>
      <option value="unseen">★ Unseen (New Batch Only)</option>
      <option value="seen">Seen (Prior Batches)</option>
    </select>
    <button id="btnMarkPageSeen">Mark Page Seen</button>
    <select id="pageSize">
      <option value="60">60 / page</option>
      <option value="120" selected>120 / page</option>
      <option value="250">250 / page</option>
    </select>
    <button id="btnSelFiltered" class="ok">Select Filtered (L4)</button>
    <button id="btnSelQwenFiltered" class="ok">Select Filtered (Qwen3)</button>
    <button id="btnSelPaddleFiltered" class="ok">Select Filtered (Paddle)</button>
    <button id="btnVlmFiltered" class="ok">Mark Filtered → VLM</button>
    <button id="btnUnselFiltered">Drop Filtered</button>
    <button id="btnExport" class="primary">Export Selected JSONL</button>
    <button id="btnSaveServer">Save to Disk</button>
    <span id="statusMsg" style="font-size:12px;color:#38bdf8;"></span>
  </div>
</header>
<main>
  <div class="grid" id="grid"></div>
  <div class="pager">
    <button id="prevBtn">← Prev</button>
    <span id="pageInfo" style="font-size:13px;color:var(--muted);"></span>
    <button id="nextBtn">Next →</button>
  </div>
</main>
<script>
const BUCKETS = [
  { id: "", label: "All Crops" },
  { id: "agree_3of3", label: "3/3 All Agree" },
  { id: "agree_2of3_l4_qwen", label: "2/3 L4 + Qwen" },
  { id: "agree_2of3_l4_paddle", label: "2/3 L4 + Paddle" },
  { id: "agree_2of3_qwen_paddle", label: "2/3 Qwen + Paddle" },
  { id: "disagree_all", label: "0/3 All Disagree" },
];
let ALL = [];
let SUMMARY = {};
let activeBucket = "";
let page = 1;
// crop_id -> { mode: "ground_truth" | "send_to_vlm", source: "l4_v15"|"qwen3vl"|"paddleocr_vl"|"custom"|"vlm", text: string }
const selected = new Map();
const manualSeen = new Set();
const rotations = new Map(); // crop_id -> 90 | 180 | 270 (CW degrees; 0 omitted)

function loadSaved() {
  try {
    const raw = localStorage.getItem("b8_consensus_selected_v2") || localStorage.getItem("b8_consensus_selected_v1");
    if (raw) {
      for (const [k, v] of Object.entries(JSON.parse(raw))) {
        if (typeof v === "string") {
          selected.set(k, { mode: "ground_truth", source: "l4_v15", text: v });
        } else if (v && typeof v === "object") {
          selected.set(k, v);
        }
      }
    }
    const rawSeen = localStorage.getItem("b8_consensus_manual_seen_v1");
    if (rawSeen) {
      for (const id of JSON.parse(rawSeen)) manualSeen.add(id);
    }
    const rawRot = localStorage.getItem("b8_consensus_rotations_v1");
    if (rawRot) {
      for (const [k, v] of Object.entries(JSON.parse(rawRot))) {
        const deg = Number(v);
        if (deg === 90 || deg === 180 || deg === 270) rotations.set(k, deg);
      }
    }
  } catch {}
}
function isCropUnseen(r) {
  return Boolean(r.is_unseen) && !manualSeen.has(r.crop_id);
}
function persistSeen() {
  try { localStorage.setItem("b8_consensus_manual_seen_v1", JSON.stringify([...manualSeen])); } catch {}
}
function persistRotations() {
  try { localStorage.setItem("b8_consensus_rotations_v1", JSON.stringify(Object.fromEntries(rotations))); } catch {}
}
function persistLocal() {
  try { localStorage.setItem("b8_consensus_selected_v2", JSON.stringify(Object.fromEntries(selected))); } catch {}
  let gtCnt = 0, vlmCnt = 0, unseenCnt = 0;
  for (const v of selected.values()) {
    if (v.mode === "send_to_vlm") vlmCnt++; else gtCnt++;
  }
  for (const r of ALL) {
    if (isCropUnseen(r)) unseenCnt++;
  }
  document.getElementById("selCount").textContent =
    `Selected: ${selected.size.toLocaleString()} (GT: ${gtCnt.toLocaleString()} · VLM: ${vlmCnt.toLocaleString()} · Rot: ${rotations.size.toLocaleString()}) · Unseen: ${unseenCnt.toLocaleString()} / ${ALL.length.toLocaleString()}`;
}

function renderBucketBar() {
  const bar = document.getElementById("bucketBar");
  bar.innerHTML = "";
  for (const b of BUCKETS) {
    const info = b.id ? (SUMMARY.buckets?.[b.id] || { count: 0, pct: 0 }) : { count: ALL.length, pct: 100 };
    const el = document.createElement("button");
    el.className = "pill" + (activeBucket === b.id ? " active" : "");
    el.textContent = `${b.label}: ${info.count.toLocaleString()} (${info.pct}%)`;
    el.onclick = () => { activeBucket = b.id; page = 1; renderBucketBar(); renderGrid(); };
    bar.appendChild(el);
  }
}

function getFiltered() {
  const pref = document.getElementById("prefFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const sf = document.getElementById("selFilter").value;
  const cf = document.getElementById("confFilter").value;
  const seenF = document.getElementById("seenFilter").value;
  return ALL.filter(r => {
    if (activeBucket && r.agreement_bucket !== activeBucket) return false;
    if (pref && r.prefecture !== pref) return false;
    const minP = typeof r.l4_min_char_prob === "number" ? r.l4_min_char_prob : 1.0;
    if (cf === "lt85" && !(minP < 0.85)) return false;
    if (cf === "ge85" && !(minP >= 0.85)) return false;
    const un = isCropUnseen(r);
    if (seenF === "unseen" && !un) return false;
    if (seenF === "seen" && un) return false;
    const entry = selected.get(r.crop_id);
    if (sf === "selected" && !entry) return false;
    if (sf === "gt" && (!entry || entry.mode !== "ground_truth")) return false;
    if (sf === "vlm" && (!entry || entry.mode !== "send_to_vlm")) return false;
    if (sf === "rotated" && !rotations.has(r.crop_id)) return false;
    if (sf === "unselected" && entry) return false;
    if (q) {
      const hay = `${r.pred_l4_v15} ${r.pred_qwen3vl} ${r.pred_paddleocr_vl} ${r.restaurant_name} ${r.page_id}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function badgeClass(b) {
  if (b === "agree_3of3") return "b-3of3";
  if (b.startsWith("agree_2of3")) return "b-2of3";
  return "b-0of3";
}

function renderGrid() {
  const rows = getFiltered();
  const ps = parseInt(document.getElementById("pageSize").value, 10) || 120;
  const totalPages = Math.max(1, Math.ceil(rows.length / ps));
  if (page > totalPages) page = totalPages;
  const slice = rows.slice((page - 1) * ps, page * ps);

  document.getElementById("pageInfo").textContent = `Page ${page} / ${totalPages} (${rows.length.toLocaleString()} matching crops)`;
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  for (const r of slice) {
    const entry = selected.get(r.crop_id);
    const isSel = Boolean(entry);
    const hasConf = typeof r.l4_min_char_prob === "number";
    const minP = hasConf ? r.l4_min_char_prob : 1.0;
    const isLowConf = hasConf && minP < 0.85;
    const card = document.createElement("div");
    card.className = "card" + (isSel ? " selected" : "") + (isLowConf ? " low-conf" : "");

    const src = entry?.source || "";
    const curText = entry && entry.mode === "ground_truth" ? entry.text : (r.pred_l4_v15 || "");
    const confBadge = hasConf
      ? `<span class="conf-badge ${isLowConf ? 'conf-low' : 'conf-hi'}" title="L4_v15 lowest emitted char probability">${isLowConf ? '⚠ ' : ''}L4 min ${Math.round(minP * 100)}%</span>`
      : "";
    const unseenBadge = isCropUnseen(r)
      ? `<span class="unseen-badge">UNSEEN</span>`
      : "";
    const curRot = rotations.get(r.crop_id) || 0;

    card.innerHTML = `
      <div class="card-head">
        <span>${esc(r.prefecture || "?")} · ${esc(r.restaurant_name || r.restaurant_id)}</span>
        <span style="display:flex;gap:4px;align-items:center;">${unseenBadge}<span class="rot-badge" style="display:${curRot ? 'inline' : 'none'}">↻ ${curRot}°</span>${confBadge}<span class="badge ${badgeClass(r.agreement_bucket)}">${esc(r.agreement_bucket)}</span></span>
      </div>
      <div class="img-wrap" title="Click crop image to unselect (drop) or re-select L4_v15">
        <img loading="lazy" src="/img/${encodeURIComponent(r.img_rel)}" style="transform:rotate(${curRot}deg);transition:transform 0.15s;" />
      </div>
      <div class="rot-row">
        <span>Rotate CW:</span>
        <button class="rot-btn ${curRot === 0 ? 'active' : ''}" data-rot="0">0°</button>
        <button class="rot-btn ${curRot === 90 ? 'active' : ''}" data-rot="90">90°↻</button>
        <button class="rot-btn ${curRot === 180 ? 'active' : ''}" data-rot="180">180°</button>
        <button class="rot-btn ${curRot === 270 ? 'active' : ''}" data-rot="270">270°↺</button>
      </div>
      <div class="preds">
        <div class="lbl">L4_v15 ★</div>
        <div class="val">${esc(r.pred_l4_v15)}</div>
        <button class="sel-btn ${src === 'l4_v15' ? 'chosen' : ''}" data-src="l4_v15">${src === 'l4_v15' ? '✓ GT' : 'Select'}</button>

        <div class="lbl">Qwen3-VL</div>
        <div class="val">${esc(r.pred_qwen3vl)}</div>
        <button class="sel-btn ${src === 'qwen3vl' ? 'chosen' : ''}" data-src="qwen3vl">${src === 'qwen3vl' ? '✓ GT' : 'Select'}</button>

        <div class="lbl">PaddleOCR</div>
        <div class="val">${esc(r.pred_paddleocr_vl)}</div>
        <button class="sel-btn ${src === 'paddleocr_vl' ? 'chosen' : ''}" data-src="paddleocr_vl">${src === 'paddleocr_vl' ? '✓ GT' : 'Select'}</button>
      </div>
      <div class="card-foot">
        <input type="text" value="${esc(curText)}" placeholder="Ground truth label (default: L4_v15)..." />
        <button class="vlm-btn ${src === 'vlm' ? 'chosen' : ''}">${src === 'vlm' ? '✓ VLM' : 'Send to VLM'}</button>
      </div>
    `;

    const inp = card.querySelector("input");
    const vlmBtn = card.querySelector(".vlm-btn");
    const modelBtns = card.querySelectorAll(".sel-btn");
    const rotBtns = card.querySelectorAll(".rot-btn");
    const rotBadge = card.querySelector(".rot-badge");
    const imgEl = card.querySelector(".img-wrap img");

    const syncCardUI = () => {
      const cur = selected.get(r.crop_id);
      card.classList.toggle("selected", Boolean(cur));
      const curSrc = cur?.source || "";
      modelBtns.forEach(b => {
        const isCh = curSrc === b.dataset.src;
        b.classList.toggle("chosen", isCh);
        b.textContent = isCh ? "✓ GT" : "Select";
      });
      const isVlm = curSrc === "vlm";
      vlmBtn.classList.toggle("chosen", isVlm);
      vlmBtn.textContent = isVlm ? "✓ VLM" : "Send to VLM";
      if (cur && cur.mode === "ground_truth") {
        inp.value = cur.text;
      }
      const rot = rotations.get(r.crop_id) || 0;
      rotBtns.forEach(b => b.classList.toggle("active", Number(b.dataset.rot) === rot));
      rotBadge.style.display = rot ? "inline" : "none";
      rotBadge.textContent = `↻ ${rot}°`;
      imgEl.style.transform = `rotate(${rot}deg)`;
      persistLocal();
    };

    rotBtns.forEach(b => {
      b.onclick = (e) => {
        e.stopPropagation();
        const deg = Number(b.dataset.rot);
        if (deg === 0) rotations.delete(r.crop_id);
        else rotations.set(r.crop_id, deg);
        persistRotations();
        syncCardUI();
      };
    });

    const predBySrc = {
      l4_v15: r.pred_l4_v15 || "",
      qwen3vl: r.pred_qwen3vl || "",
      paddleocr_vl: r.pred_paddleocr_vl || "",
    };

    modelBtns.forEach(b => {
      b.onclick = (e) => {
        e.stopPropagation();
        const s = b.dataset.src;
        selected.set(r.crop_id, { mode: "ground_truth", source: s, text: predBySrc[s] });
        syncCardUI();
      };
    });

    vlmBtn.onclick = (e) => {
      e.stopPropagation();
      selected.set(r.crop_id, { mode: "send_to_vlm", source: "vlm", text: "" });
      syncCardUI();
    };

    inp.oninput = () => {
      selected.set(r.crop_id, { mode: "ground_truth", source: "custom", text: inp.value.trim() });
      syncCardUI();
    };

    // Clicking the crop image section unselects (drops) if currently green; if unselected, selects default L4_v15
    card.querySelector(".img-wrap").onclick = () => {
      if (selected.has(r.crop_id)) {
        selected.delete(r.crop_id);
      } else {
        selected.set(r.crop_id, { mode: "ground_truth", source: "l4_v15", text: r.pred_l4_v15 || "" });
      }
      syncCardUI();
    };

    grid.appendChild(card);
  }
}

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function buildSelectedJsonl() {
  const byId = new Map(ALL.map(r => [r.crop_id, r]));
  const lines = [];
  for (const [cid, entry] of selected.entries()) {
    const r = byId.get(cid);
    if (!r) continue;
    lines.push(JSON.stringify({
      ...r,
      selection_mode: entry.mode,
      selected_source: entry.source,
      selected_text: entry.mode === "ground_truth" ? entry.text : "",
      rotation_correction_cw: rotations.get(cid) || 0,
    }));
  }
  return lines.join("\n") + (lines.length ? "\n" : "");
}

async function init() {
  loadSaved();
  const res = await fetch("/data.json");
  const payload = await res.json();
  ALL = payload.rows || [];
  SUMMARY = payload.summary || {};
  const prefs = [...new Set(ALL.map(r => r.prefecture).filter(Boolean))].sort();
  const pf = document.getElementById("prefFilter");
  for (const p of prefs) {
    const o = document.createElement("option"); o.value = p; o.textContent = p; pf.appendChild(o);
  }
  persistLocal();
  renderBucketBar();
  renderGrid();
}

document.getElementById("prefFilter").onchange = () => { page = 1; renderGrid(); };
document.getElementById("selFilter").onchange = () => { page = 1; renderGrid(); };
document.getElementById("confFilter").onchange = () => { page = 1; renderGrid(); };
document.getElementById("seenFilter").onchange = () => { page = 1; renderGrid(); };
document.getElementById("btnMarkPageSeen").onclick = () => {
  const rows = getFiltered();
  const ps = parseInt(document.getElementById("pageSize").value, 10) || 120;
  const slice = rows.slice((page - 1) * ps, page * ps);
  for (const r of slice) manualSeen.add(r.crop_id);
  persistSeen(); persistLocal(); renderGrid();
};
document.getElementById("pageSize").onchange = () => { page = 1; renderGrid(); };
document.getElementById("searchBox").oninput = () => { page = 1; renderGrid(); };
document.getElementById("prevBtn").onclick = () => { if (page > 1) { page--; renderGrid(); window.scrollTo(0, 0); } };
document.getElementById("nextBtn").onclick = () => { page++; renderGrid(); window.scrollTo(0, 0); };
document.getElementById("btnSelFiltered").onclick = () => {
  for (const r of getFiltered()) {
    selected.set(r.crop_id, { mode: "ground_truth", source: "l4_v15", text: r.pred_l4_v15 || "" });
  }
  persistLocal(); renderGrid();
};
document.getElementById("btnSelQwenFiltered").onclick = () => {
  for (const r of getFiltered()) {
    selected.set(r.crop_id, { mode: "ground_truth", source: "qwen3vl", text: r.pred_qwen3vl || "" });
  }
  persistLocal(); renderGrid();
};
document.getElementById("btnSelPaddleFiltered").onclick = () => {
  for (const r of getFiltered()) {
    selected.set(r.crop_id, { mode: "ground_truth", source: "paddleocr_vl", text: r.pred_paddleocr_vl || "" });
  }
  persistLocal(); renderGrid();
};
document.getElementById("btnVlmFiltered").onclick = () => {
  for (const r of getFiltered()) {
    selected.set(r.crop_id, { mode: "send_to_vlm", source: "vlm", text: "" });
  }
  persistLocal(); renderGrid();
};
document.getElementById("btnUnselFiltered").onclick = () => {
  for (const r of getFiltered()) selected.delete(r.crop_id);
  persistLocal(); renderGrid();
};
document.getElementById("btnExport").onclick = () => {
  const blob = new Blob([buildSelectedJsonl()], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "retty_batch8_selected_training_crops.jsonl";
  a.click();
};
document.getElementById("btnSaveServer").onclick = async () => {
  const msg = document.getElementById("statusMsg");
  msg.textContent = "Saving...";
  try {
    const res = await fetch("/save", { method: "POST", body: buildSelectedJsonl() });
    const j = await res.json();
    msg.textContent = `Saved ${j.count} crops to ${j.path}`;
  } catch (e) {
    msg.textContent = "Save failed (use Export Selected JSONL)";
  }
};
init();
</script>
</body>
</html>
"""

SERVER_TEMPLATE = r'''#!/usr/bin/env python3
"""Local HTTP server for the Retty Batch 8 3-Model Consensus Inspector."""
import http.server
import json
import socketserver
import urllib.parse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(r"__REPO_ROOT__").resolve()
SAVE_PATH = BASE_DIR / "selected_training_crops.jsonl"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def do_GET(self):
        if self.path.startswith("/img/"):
            rel = urllib.parse.unquote(self.path[len("/img/"):])
            target = (REPO_ROOT / rel).resolve()
            if not target.is_relative_to(REPO_ROOT) or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            ctype = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def do_POST(self):
        if self.path == "/save":
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n).decode("utf-8")
            SAVE_PATH.write_text(body, encoding="utf-8")
            cnt = sum(1 for ln in body.splitlines() if ln.strip())
            resp = json.dumps({"ok": True, "count": cnt, "path": str(SAVE_PATH)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return
        self.send_error(404)


if __name__ == "__main__":
    port = 8765
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"Consensus Inspector running at http://127.0.0.1:{port}/index.html", flush=True)
        httpd.serve_forever()
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--consensus-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))

    # Any crop_id recorded in seen_wave12_crop_ids.json is marked as seen (prior batches);
    # newly added crops from later waves are marked is_unseen=True so they never mix silently!
    seen_ids_path = out_dir / "seen_wave12_crop_ids.json"
    seen_ids: set[str] = set()
    if seen_ids_path.is_file():
        seen_ids = set(json.loads(seen_ids_path.read_text(encoding="utf-8")))

    rows = []
    unseen_count = 0
    for ln in args.consensus_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        img_abs = Path(r.get("disp_abs") or r.get("ctc_abs"))
        try:
            img_rel = str(img_abs.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except Exception:
            img_rel = ""
        is_unseen = bool(seen_ids) and (r["crop_id"] not in seen_ids)
        if is_unseen:
            unseen_count += 1
        rows.append(
            {
                "crop_id": r["crop_id"],
                "page_id": r["page_id"],
                "restaurant_id": r.get("restaurant_id", ""),
                "restaurant_name": r.get("restaurant_name", ""),
                "prefecture": r.get("prefecture", ""),
                "orientation_flag": r.get("orientation_flag", 0),
                "img_rel": img_rel,
                "ctc_abs": r.get("ctc_abs", ""),
                "disp_abs": r.get("disp_abs", ""),
                "pred_l4_v15": r.get("pred_l4_v15", ""),
                "pred_qwen3vl": r.get("pred_qwen3vl", ""),
                "pred_paddleocr_vl": r.get("pred_paddleocr_vl", ""),
                "agreement_bucket": r.get("agreement_bucket", ""),
                "consensus_text": r.get("consensus_text", ""),
                "max_pairwise_ed": r.get("max_pairwise_ed", 0),
                "l4_min_char_prob": r.get("l4_min_char_prob"),
                "l4_max_char_prob": r.get("l4_max_char_prob"),
                "is_unseen": is_unseen,
            }
        )
    print(f"[INSPECTOR] seen_prior={len(rows) - unseen_count}, unseen_new={unseen_count}", flush=True)

    (out_dir / "data.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")
    (out_dir / "serve_inspector.py").write_text(
        SERVER_TEMPLATE.replace("__REPO_ROOT__", str(ROOT.resolve())),
        encoding="utf-8",
    )
    print(f"[INSPECTOR BUILT] {len(rows)} crops -> {out_dir / 'index.html'}", flush=True)
    print(f"  Launch server: .venv-recognition\\Scripts\\python.exe {out_dir / 'serve_inspector.py'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
