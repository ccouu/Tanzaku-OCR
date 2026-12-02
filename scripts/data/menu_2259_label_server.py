"""Fast keyboard-first manual inspection & labeling server for the 2,259 VLM-filtered & oriented menu images.

Features:
  - Serves all 2,259 oriented menus (Phase 1: 544, Phase 2: 640, Batch 5: 1,075) from localhost only (127.0.0.1).
  - Keys `1`..`5` (top row or numpad): atomically save label to disk and auto-advance to next image.
  - Key `r`: toggle `rotated` flag (saves immediately; can be combined with `1`..`5` or used standalone).
  - `Left` / `Backspace` / `A`: go back to revise any previous selection; `Right` / `D`: next; `J`: jump to first unlabeled.
  - Preloads next 3 images in browser memory for zero-lag triage.
  - Persists every edit atomically to `reviews/menu_2259_manual_labels.json` (plus append-only audit log `.jsonl`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = [
    ("phase1", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/pages_manifest.jsonl"),
    ("phase2", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/pages_manifest.jsonl"),
    ("batch5", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/pages_manifest.jsonl"),
]
LABELS_JSON = ROOT / "reviews/menu_2259_manual_labels.json"
LABELS_AUDIT_JSONL = ROOT / "reviews/menu_2259_manual_labels_audit.jsonl"

_SAVE_LOCK = threading.Lock()


def load_all_items() -> tuple[list[dict[str, Any]], dict[str, Path]]:
    items: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    for cohort, mp in MANIFESTS:
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            rel = r.get("upright_png_rel") or r.get("image_rel") or r.get("upright_path")
            if not rel:
                continue
            abs_p = (ROOT / rel).resolve()
            if not abs_p.is_file():
                continue
            uid = f"{cohort}__{r.get('page_id', len(items))}"
            items.append(
                {
                    "idx": len(items),
                    "uid": uid,
                    "cohort": cohort,
                    "page_id": str(r.get("page_id", "")),
                    "split": str(r.get("split", "unknown")),
                    "restaurant_id": str(r.get("restaurant_id", "")),
                    "domain_type": str(r.get("domain_type", "")),
                    "upright_png_rel": rel,
                    "rotation_cw_applied": r.get("rotation_cw_applied", r.get("rotation_deg", 0)),
                }
            )
            img_map[uid] = abs_p
    return items, img_map


def load_labels() -> dict[str, dict[str, Any]]:
    if LABELS_JSON.is_file():
        try:
            data = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("labels"), dict):
                return data["labels"]
        except Exception:
            pass
    return {}


def save_labels_atomic(labels: dict[str, dict[str, Any]], audit_entry: dict[str, Any] | None = None) -> None:
    LABELS_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_labeled": sum(
            1
            for v in labels.values()
            if v.get("label") in ("1", "2", "3", "4", "5") or v.get("rotated") or v.get("heavily_handwritten")
        ),
        "labels": labels,
    }
    tmp = LABELS_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(LABELS_JSON)
    if audit_entry is not None:
        with LABELS_AUDIT_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Menu 2,259 Manual Inspection &amp; Labeling (1-5 + r)</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f1217; color: #e8edf3; overflow: hidden; height: 100vh; display: flex; flex-direction: column; }
  header { background: #181d26; border-bottom: 1px solid #2b3342; padding: 10px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; flex-shrink: 0; }
  .title-block { display: flex; align-items: center; gap: 14px; }
  .title-block h1 { margin: 0; font-size: 16px; font-weight: 700; }
  .save-pill { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: #193c2a; color: #52e594; font-weight: 600; }
  .save-pill.saving { background: #3b2f14; color: #ffd166; }
  .save-pill.err { background: #4a1919; color: #ff7b7b; }
  .stats-row { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; align-items: center; }
  .chip { background: #232a36; border: 1px solid #323c4e; padding: 3px 8px; border-radius: 6px; color: #c7d1de; }
  .chip b { color: #fff; }
  .chip.rot { border-color: #d97706; color: #fbbf24; }
  .chip.hw { border-color: #9333ea; color: #d8b4fe; }
  .toolbar { background: #141820; border-bottom: 1px solid #252c39; padding: 7px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; flex-shrink: 0; font-size: 12px; }
  .filter-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  select, input[type="number"], button { background: #222936; color: #e8edf3; border: 1px solid #364054; border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button:hover { background: #2d3647; }
  button.primary { background: #1d4ed8; border-color: #2563eb; }
  button.primary:hover { background: #2563eb; }
  .progress-wrap { height: 4px; background: #1e2430; width: 100%; flex-shrink: 0; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); width: 0%; transition: width 0.15s ease; }

  main { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative; overflow: hidden; padding: 10px 18px; min-height: 0; }
  .meta-bar { width: 100%; max-width: 1400px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px; color: #9fb0c6; flex-shrink: 0; }
  .meta-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge { padding: 2px 8px; border-radius: 5px; font-size: 12px; font-weight: 700; }
  .badge-cohort { background: #1e3a5f; color: #7cc4fa; }
  .badge-split { background: #2b244d; color: #c4b5fd; text-transform: uppercase; }
  .badge-label { background: #14532d; color: #86efac; font-size: 14px; padding: 3px 11px; }
  .badge-unlabeled { background: #2a2f3a; color: #8b96a6; }
  .badge-rot { background: #78350f; color: #fde68a; border: 1px solid #f59e0b; font-size: 13px; padding: 3px 10px; }
  .badge-hw { background: #581c87; color: #f3e8ff; border: 1px solid #a855f7; font-size: 13px; padding: 3px 10px; }

  .viewer { flex: 1; width: 100%; display: flex; align-items: center; justify-content: center; overflow: auto; min-height: 0; position: relative; }
  .viewer img { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; box-shadow: 0 8px 32px rgba(0,0,0,0.65); background: #000; cursor: zoom-in; transition: transform 0.1s ease; }
  .viewer.zoomed { align-items: flex-start; justify-content: flex-start; }
  .viewer.zoomed img { max-width: none; max-height: none; cursor: zoom-out; }

  footer { background: #181d26; border-top: 1px solid #2b3342; padding: 10px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; flex-shrink: 0; }
  .key-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .rate-btn { min-width: 54px; padding: 8px 14px; font-size: 15px; font-weight: 700; border-radius: 8px; border: 2px solid #3a4559; background: #202734; color: #e8edf3; }
  .rate-btn:hover { border-color: #60a5fa; background: #263248; }
  .rate-btn.active { background: #16a34a; border-color: #4ade80; color: #fff; box-shadow: 0 0 12px rgba(74,222,128,0.4); }
  .rot-btn { padding: 8px 16px; font-size: 14px; font-weight: 700; border-radius: 8px; border: 2px solid #92400e; background: #2d1f0e; color: #fbbf24; }
  .rot-btn.active { background: #d97706; border-color: #fde68a; color: #fff; box-shadow: 0 0 12px rgba(245,158,11,0.5); }
  .hw-btn { padding: 8px 16px; font-size: 14px; font-weight: 700; border-radius: 8px; border: 2px solid #6b21a8; background: #241433; color: #d8b4fe; }
  .hw-btn.active { background: #9333ea; border-color: #e9d5ff; color: #fff; box-shadow: 0 0 12px rgba(168,85,247,0.5); }
  .clear-btn { padding: 8px 12px; font-size: 12px; border-radius: 8px; border: 1px solid #52323a; background: #2a1a1f; color: #fda4af; }
  .hint { font-size: 12px; color: #8c9bb0; }
  kbd { background: #2a3240; border: 1px solid #434f64; border-radius: 4px; padding: 1px 5px; font-family: monospace; font-size: 11px; color: #fff; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>VLM-Oriented Menu Labeling (2,259)</h1>
    <span id="savePill" class="save-pill">Saved &#10003;</span>
  </div>
  <div class="stats-row" id="statsRow">Loading...</div>
</header>

<div class="toolbar">
  <div class="filter-group">
    <label>Cohort:
      <select id="fCohort" onchange="applyFilters()">
        <option value="all">All (2,259)</option>
        <option value="phase1">Phase 1 (544)</option>
        <option value="phase2">Phase 2 (640)</option>
        <option value="batch5">Batch 5 (1,075)</option>
      </select>
    </label>
    <label>Split:
      <select id="fSplit" onchange="applyFilters()">
        <option value="all">All Splits</option>
        <option value="train">TRAIN</option>
        <option value="val">VAL</option>
        <option value="test">TEST</option>
      </select>
    </label>
    <label>Status:
      <select id="fStatus" onchange="applyFilters()">
        <option value="all">All</option>
        <option value="unlabeled">Unlabeled Only</option>
        <option value="labeled">Labeled Only</option>
        <option value="rotated">Rotated (r) Only</option>
        <option value="handwritten">Heavily Handwritten (h) Only</option>
        <option value="1">Label 1</option>
        <option value="2">Label 2</option>
        <option value="3">Label 3</option>
        <option value="4">Label 4</option>
        <option value="5">Label 5</option>
      </select>
    </label>
    <button class="primary" onclick="jumpFirstUnlabeled()" title="Shortcut: J">Next Unlabeled (J)</button>
  </div>
  <div class="filter-group">
    <label>Go to #:
      <input id="jumpInput" type="number" min="1" style="width:76px" onkeydown="if(event.key==='Enter'){jumpToIndex(); this.blur();}" />
    </label>
    <button onclick="jumpToIndex()">Go</button>
    <button onclick="toggleZoom()" title="Shortcut: Z">Zoom (Z)</button>
  </div>
</div>

<div class="progress-wrap"><div class="progress-bar" id="progressBar"></div></div>

<main>
  <div class="meta-bar">
    <div class="meta-left" id="metaLeft">Loading...</div>
    <div id="metaRight"></div>
  </div>
  <div class="viewer" id="viewer" onclick="toggleZoom()">
    <img id="menuImg" alt="Menu image" />
  </div>
</main>

<footer>
  <div class="key-group">
    <button onclick="step(-1)" title="Left / Backspace / A">&larr; Prev</button>
    <button onclick="step(1)" title="Right / D">Next &rarr;</button>
  </div>
  <div class="key-group">
    <button class="rate-btn" data-val="1" onclick="setLabelAndNext('1')">1</button>
    <button class="rate-btn" data-val="2" onclick="setLabelAndNext('2')">2</button>
    <button class="rate-btn" data-val="3" onclick="setLabelAndNext('3')">3</button>
    <button class="rate-btn" data-val="4" onclick="setLabelAndNext('4')">4</button>
    <button class="rate-btn" data-val="5" onclick="setLabelAndNext('5')">5</button>
    <button class="rot-btn" id="rotBtn" onclick="toggleRotated()">R &middot; Rotated</button>
    <button class="hw-btn" id="hwBtn" onclick="toggleHandwritten()">H &middot; Heavily Handwritten</button>
    <button class="clear-btn" onclick="clearCurrent()" title="Shortcut: 0 or Delete">Clear (0)</button>
  </div>
  <div class="hint">
    <kbd>1</kbd>-<kbd>5</kbd> save &amp; next &nbsp;|&nbsp;
    <kbd>R</kbd> rotated &nbsp;|&nbsp;
    <kbd>H</kbd> heavily handwritten &nbsp;|&nbsp;
    <kbd>&larr;</kbd>/<kbd>Backspace</kbd> back &nbsp;|&nbsp;
    <kbd>J</kbd> first unlabeled &nbsp;|&nbsp;
    <kbd>Z</kbd> zoom
  </div>
</footer>

<script>
let ALL_ITEMS = [];
let LABELS = {};
let FILTERED = [];
let POS = 0;
const PRELOAD_CACHE = new Map();

async function init() {
  const res = await fetch('/api/init');
  const data = await res.json();
  ALL_ITEMS = data.items;
  LABELS = data.labels || {};
  applyFilters(false);
  jumpFirstUnlabeled();
}

function applyFilters(keepCurrent = true) {
  const curUid = (FILTERED[POS] && keepCurrent) ? FILTERED[POS].uid : null;
  const c = document.getElementById('fCohort').value;
  const s = document.getElementById('fSplit').value;
  const st = document.getElementById('fStatus').value;

  FILTERED = ALL_ITEMS.filter(it => {
    if (c !== 'all' && it.cohort !== c) return false;
    if (s !== 'all' && it.split !== s) return false;
    const rec = LABELS[it.uid];
    const lbl = rec ? rec.label : null;
    const rot = rec ? !!rec.rotated : false;
    const hw = rec ? !!rec.heavily_handwritten : false;
    if (st === 'unlabeled') return !lbl && !rot && !hw;
    if (st === 'labeled') return !!lbl || rot || hw;
    if (st === 'rotated') return rot;
    if (st === 'handwritten') return hw;
    if (['1','2','3','4','5'].includes(st)) return lbl === st;
    return true;
  });

  if (curUid) {
    const idx = FILTERED.findIndex(x => x.uid === curUid);
    POS = idx >= 0 ? idx : Math.min(POS, Math.max(0, FILTERED.length - 1));
  } else {
    POS = 0;
  }
  render();
}

function jumpFirstUnlabeled() {
  const idx = FILTERED.findIndex(it => {
    const rec = LABELS[it.uid];
    return !rec || (!rec.label && !rec.rotated && !rec.heavily_handwritten);
  });
  if (idx >= 0) POS = idx;
  render();
}

function jumpToIndex() {
  const v = parseInt(document.getElementById('jumpInput').value, 10);
  if (!isNaN(v) && v >= 1 && v <= FILTERED.length) {
    POS = v - 1;
    render();
  }
}

function step(delta) {
  if (FILTERED.length === 0) return;
  POS = Math.max(0, Math.min(FILTERED.length - 1, POS + delta));
  render();
}

function toggleZoom() {
  document.getElementById('viewer').classList.toggle('zoomed');
}

function preloadUpcoming() {
  for (let d = 1; d <= 3; d++) {
    const it = FILTERED[POS + d];
    if (it && !PRELOAD_CACHE.has(it.uid)) {
      const im = new Image();
      im.src = '/img/' + encodeURIComponent(it.uid);
      PRELOAD_CACHE.set(it.uid, im);
      if (PRELOAD_CACHE.size > 24) {
        const firstKey = PRELOAD_CACHE.keys().next().value;
        PRELOAD_CACHE.delete(firstKey);
      }
    }
  }
}

function updateStats() {
  const counts = { '1': 0, '2': 0, '3': 0, '4': 0, '5': 0, rot: 0, hw: 0, done: 0 };
  for (const it of ALL_ITEMS) {
    const r = LABELS[it.uid];
    if (!r) continue;
    if (r.label && counts[r.label] !== undefined) counts[r.label]++;
    if (r.rotated) counts.rot++;
    if (r.heavily_handwritten) counts.hw++;
    if (r.label || r.rotated || r.heavily_handwritten) counts.done++;
  }
  const pct = ALL_ITEMS.length ? (100 * counts.done / ALL_ITEMS.length) : 0;
  document.getElementById('progressBar').style.width = pct.toFixed(2) + '%';
  document.getElementById('statsRow').innerHTML = `
    <span class="chip">Labeled: <b>${counts.done} / ${ALL_ITEMS.length}</b> (${pct.toFixed(1)}%)</span>
    <span class="chip">1: <b>${counts['1']}</b></span>
    <span class="chip">2: <b>${counts['2']}</b></span>
    <span class="chip">3: <b>${counts['3']}</b></span>
    <span class="chip">4: <b>${counts['4']}</b></span>
    <span class="chip">5: <b>${counts['5']}</b></span>
    <span class="chip rot">r (rotated): <b>${counts.rot}</b></span>
    <span class="chip hw">h (handwritten): <b>${counts.hw}</b></span>
  `;
}

function render() {
  updateStats();
  document.getElementById('viewer').classList.remove('zoomed');
  const img = document.getElementById('menuImg');
  if (FILTERED.length === 0) {
    img.removeAttribute('src');
    document.getElementById('metaLeft').innerHTML = '<span class="badge badge-unlabeled">No images match current filter</span>';
    document.getElementById('metaRight').textContent = '';
    return;
  }
  const it = FILTERED[POS];
  const rec = LABELS[it.uid] || {};
  const lbl = rec.label || null;
  const rot = !!rec.rotated;
  const hw = !!rec.heavily_handwritten;

  img.src = '/img/' + encodeURIComponent(it.uid);
  document.getElementById('jumpInput').value = String(POS + 1);
  document.getElementById('jumpInput').max = String(FILTERED.length);

  document.getElementById('metaLeft').innerHTML = `
    <b>#${POS + 1} / ${FILTERED.length}</b>
    <span class="badge badge-cohort">${it.cohort.toUpperCase()}</span>
    <span class="badge badge-split">${it.split}</span>
    <span>${it.page_id}</span>
    ${lbl ? `<span class="badge badge-label">Label: ${lbl}</span>` : `<span class="badge badge-unlabeled">Unlabeled</span>`}
    ${rot ? `<span class="badge badge-rot">ROTATED (r)</span>` : ''}
    ${hw ? `<span class="badge badge-hw">HEAVILY HANDWRITTEN (h)</span>` : ''}
  `;
  document.getElementById('metaRight').textContent = it.upright_png_rel;

  document.querySelectorAll('.rate-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.val === lbl);
  });
  document.getElementById('rotBtn').classList.toggle('active', rot);
  document.getElementById('hwBtn').classList.toggle('active', hw);
  preloadUpcoming();
}

async function persist(item, label, rotated, heavilyHandwritten) {
  const pill = document.getElementById('savePill');
  pill.textContent = 'Saving...';
  pill.className = 'save-pill saving';
  const payload = {
    uid: item.uid,
    cohort: item.cohort,
    page_id: item.page_id,
    split: item.split,
    upright_png_rel: item.upright_png_rel,
    label: label,
    rotated: !!rotated,
    heavily_handwritten: !!heavilyHandwritten
  };
  if (label === null && !rotated && !heavilyHandwritten) {
    delete LABELS[item.uid];
  } else {
    LABELS[item.uid] = payload;
  }
  try {
    const res = await fetch('/api/label', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    pill.textContent = 'Saved \u2713';
    pill.className = 'save-pill';
  } catch (e) {
    pill.textContent = 'Save FAILED!';
    pill.className = 'save-pill err';
    console.error(e);
  }
}

async function setLabelAndNext(val) {
  if (FILTERED.length === 0) return;
  const it = FILTERED[POS];
  const cur = LABELS[it.uid] || {};
  await persist(it, val, !!cur.rotated, !!cur.heavily_handwritten);
  if (document.getElementById('fStatus').value === 'unlabeled') {
    applyFilters(false);
  } else if (POS < FILTERED.length - 1) {
    POS++;
    render();
  } else {
    render();
  }
}

async function toggleRotated() {
  if (FILTERED.length === 0) return;
  const it = FILTERED[POS];
  const cur = LABELS[it.uid] || {};
  await persist(it, cur.label || null, !cur.rotated, !!cur.heavily_handwritten);
  render();
}

async function toggleHandwritten() {
  if (FILTERED.length === 0) return;
  const it = FILTERED[POS];
  const cur = LABELS[it.uid] || {};
  await persist(it, cur.label || null, !!cur.rotated, !cur.heavily_handwritten);
  render();
}

async function clearCurrent() {
  if (FILTERED.length === 0) return;
  const it = FILTERED[POS];
  await persist(it, null, false, false);
  render();
}

document.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (['1','2','3','4','5'].includes(k)) {
    e.preventDefault();
    setLabelAndNext(k);
  } else if (k === 'r' || k === 'R') {
    e.preventDefault();
    toggleRotated();
  } else if (k === 'h' || k === 'H') {
    e.preventDefault();
    toggleHandwritten();
  } else if (k === 'ArrowLeft' || k === 'Backspace' || k === 'a' || k === 'A') {
    e.preventDefault();
    step(-1);
  } else if (k === 'ArrowRight' || k === 'd' || k === 'D' || k === ' ') {
    e.preventDefault();
    step(1);
  } else if (k === '0' || k === 'Delete') {
    e.preventDefault();
    clearCurrent();
  } else if (k === 'j' || k === 'J') {
    e.preventDefault();
    jumpFirstUnlabeled();
  } else if (k === 'z' || k === 'Z') {
    e.preventDefault();
    toggleZoom();
  }
});

init();
</script>
</body>
</html>
"""


def make_handler(items: list[dict[str, Any]], img_map: dict[str, Path], labels: dict[str, dict[str, Any]]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet console

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/init":
                with _SAVE_LOCK:
                    snap = dict(labels)
                self._send_json({"total": len(items), "items": items, "labels": snap})
                return

            if parsed.path.startswith("/img/"):
                uid = parsed.path[len("/img/"):]
                from urllib.parse import unquote

                uid = unquote(uid)
                p = img_map.get(uid)
                if p is None or not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                ctype, _ = mimetypes.guess_type(str(p))
                raw = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/label":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid json"}, status=400)
                return
            uid = str(req.get("uid", ""))
            if uid not in img_map:
                self._send_json({"error": "unknown uid"}, status=404)
                return
            lbl = req.get("label")
            if lbl is not None and str(lbl) not in ("1", "2", "3", "4", "5"):
                self._send_json({"error": "invalid label"}, status=400)
                return
            rot = bool(req.get("rotated", False))
            hw = bool(req.get("heavily_handwritten", False))
            ts = datetime.now(timezone.utc).isoformat()
            rec = {
                "uid": uid,
                "cohort": req.get("cohort"),
                "page_id": req.get("page_id"),
                "split": req.get("split"),
                "upright_png_rel": req.get("upright_png_rel"),
                "label": str(lbl) if lbl is not None else None,
                "rotated": rot,
                "heavily_handwritten": hw,
                "updated_at_utc": ts,
            }
            with _SAVE_LOCK:
                if rec["label"] is None and not rec["rotated"] and not rec["heavily_handwritten"]:
                    labels.pop(uid, None)
                else:
                    labels[uid] = rec
                save_labels_atomic(labels, audit_entry=rec)
            self._send_json({"ok": True, "saved": rec})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Localhost manual labeling server for 2,259 VLM-oriented menus")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    items, img_map = load_all_items()
    labels = load_labels()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(items, img_map, labels))
    print(
        f"[READY] Serving {len(items)} VLM-oriented menu images at http://{args.host}:{args.port}/ "
        f"(saving to {LABELS_JSON})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
