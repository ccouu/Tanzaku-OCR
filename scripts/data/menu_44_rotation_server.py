"""Visual rotation-angle labeling tool for the 44 menus marked `rotated: true`.

Lets the user rotate each menu with live visual preview until it looks upright, then saves
`fix_rotate_cw_deg` in {0, 90, 180, 270} (clockwise degrees needed to make the current image upright)
atomically to `reviews/menu_44_rotation_angles.json`.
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
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
LABELS_2259_JSON = ROOT / "reviews/menu_2259_manual_labels.json"
ROTATION_OUT_JSON = ROOT / "reviews/menu_44_rotation_angles.json"

_SAVE_LOCK = threading.Lock()


def load_rotated_items(
    labels_json: Path = LABELS_2259_JSON,
    min_label: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    data = json.loads(labels_json.read_text(encoding="utf-8"))
    labels = data.get("labels", {})
    raw_items: list[tuple[int, str, dict[str, Any], Path]] = []
    for uid, rec in labels.items():
        if not rec.get("rotated"):
            continue
        lbl_raw = rec.get("label")
        try:
            lbl_int = int(str(lbl_raw).strip()) if lbl_raw is not None else 0
        except ValueError:
            lbl_int = 0
        if min_label > 0 and lbl_int < min_label:
            continue
        rel = rec.get("upright_png_rel") or rec.get("image_rel")
        if not rel:
            continue
        abs_p = (ROOT / rel).resolve()
        if not abs_p.is_file():
            continue
        raw_items.append((lbl_int, uid, rec, abs_p))
    raw_items.sort(key=lambda t: (-t[0], t[1]))
    items: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    for lbl_int, uid, rec, abs_p in raw_items:
        rel = rec.get("upright_png_rel") or rec.get("image_rel")
        items.append(
            {
                "idx": len(items),
                "uid": uid,
                "cohort": str(rec.get("cohort", "")),
                "page_id": str(rec.get("page_id", "")),
                "split": str(rec.get("split", "")),
                "quality_label": rec.get("label"),
                "heavily_handwritten": bool(rec.get("heavily_handwritten", False)),
                "upright_png_rel": rel,
            }
        )
        img_map[uid] = abs_p
    return items, img_map


def load_saved_angles() -> dict[str, dict[str, Any]]:
    if ROTATION_OUT_JSON.is_file():
        try:
            d = json.loads(ROTATION_OUT_JSON.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("rotations"), dict):
                return d["rotations"]
        except Exception:
            pass
    return {}


def save_angles_atomic(rotations: dict[str, dict[str, Any]]) -> None:
    ROTATION_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    counts = {str(k): 0 for k in (0, 90, 180, 270)}
    for v in rotations.values():
        deg = str(v.get("fix_rotate_cw_deg"))
        if deg in counts:
            counts[deg] += 1
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_note": "fix_rotate_cw_deg is clockwise degrees (0, 90, 180, 270) to apply to upright_png_rel to make it upright.",
        "total_marked": len(rotations),
        "counts_by_cw_deg": counts,
        "rotations": rotations,
    }
    tmp = ROTATION_OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(ROTATION_OUT_JSON)


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Menu Rotation Angle Tool</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f1217; color: #e8edf3; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { background: #181d26; border-bottom: 1px solid #2b3342; padding: 10px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; flex-shrink: 0; }
  .title-block { display: flex; align-items: center; gap: 12px; }
  .title-block h1 { margin: 0; font-size: 16px; }
  .save-pill { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: #193c2a; color: #52e594; font-weight: 600; }
  .save-pill.saving { background: #3b2f14; color: #ffd166; }
  .stats-row { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }
  .chip { background: #232a36; border: 1px solid #323c4e; padding: 3px 8px; border-radius: 6px; color: #c7d1de; }
  .chip b { color: #fff; }
  .progress-wrap { height: 4px; background: #1e2430; width: 100%; flex-shrink: 0; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, #f59e0b, #10b981); width: 0%; transition: width 0.15s ease; }

  main { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 10px 18px; min-height: 0; overflow: hidden; }
  .meta-bar { width: 100%; max-width: 1300px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px; color: #9fb0c6; flex-shrink: 0; flex-wrap: wrap; gap: 8px; }
  .meta-left { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 2px 8px; border-radius: 5px; font-size: 12px; font-weight: 700; }
  .badge-cohort { background: #1e3a5f; color: #7cc4fa; }
  .badge-split { background: #2b244d; color: #c4b5fd; text-transform: uppercase; }
  .badge-deg { background: #78350f; color: #fde68a; border: 1px solid #f59e0b; font-size: 13px; padding: 3px 10px; }
  .badge-saved { background: #14532d; color: #86efac; font-size: 12px; padding: 3px 9px; }
  .badge-pending { background: #2a2f3a; color: #9aa5b5; font-size: 12px; padding: 3px 9px; }

  .viewer { flex: 1; width: 100%; display: flex; align-items: center; justify-content: center; min-height: 0; overflow: hidden; position: relative; }
  .viewer canvas { max-width: 100%; max-height: 100%; border-radius: 6px; box-shadow: 0 8px 32px rgba(0,0,0,0.65); background: #000; }

  footer { background: #181d26; border-top: 1px solid #2b3342; padding: 10px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; flex-shrink: 0; }
  .btn-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  button { background: #222936; color: #e8edf3; border: 1px solid #3a4559; border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover { background: #2d3647; }
  .deg-btn { border: 2px solid #3a4559; min-width: 108px; }
  .deg-btn.active { background: #d97706; border-color: #fde68a; color: #fff; box-shadow: 0 0 12px rgba(245,158,11,0.45); }
  .confirm-btn { background: #16a34a; border: 2px solid #4ade80; color: #fff; font-size: 14px; padding: 8px 18px; }
  .confirm-btn:hover { background: #15803d; }
  .hint { font-size: 12px; color: #8c9bb0; }
  kbd { background: #2a3240; border: 1px solid #434f64; border-radius: 4px; padding: 1px 5px; font-family: monospace; font-size: 11px; color: #fff; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>Rotate Marked Menus (Live Upright Preview)</h1>
    <span id="savePill" class="save-pill">Ready</span>
  </div>
  <div class="stats-row" id="statsRow">Loading...</div>
</header>
<div class="progress-wrap"><div class="progress-bar" id="progressBar"></div></div>

<main>
  <div class="meta-bar">
    <div class="meta-left" id="metaLeft">Loading...</div>
    <div id="metaRight"></div>
  </div>
  <div class="viewer">
    <canvas id="rotCanvas"></canvas>
  </div>
</main>

<footer>
  <div class="btn-group">
    <button onclick="step(-1)" title="Left / Backspace">&larr; Prev</button>
    <button onclick="step(1)" title="Right">Next &rarr;</button>
  </div>
  <div class="btn-group">
    <button class="deg-btn" data-deg="270" onclick="setPreviewDeg(270)">&#8634; 90&deg; CCW (Q)</button>
    <button class="deg-btn" data-deg="90" onclick="setPreviewDeg(90)">&#8635; 90&deg; CW (E)</button>
    <button class="deg-btn" data-deg="180" onclick="setPreviewDeg(180)">&#8645; 180&deg; Flip (W)</button>
    <button class="deg-btn" data-deg="0" onclick="setPreviewDeg(0)">0&deg; Upright (0)</button>
    <button class="confirm-btn" onclick="saveAndNext()">Save &amp; Next (Enter / Space)</button>
  </div>
  <div class="hint">
    Rotate until upright with <kbd>Q</kbd> (CCW) / <kbd>E</kbd> (CW) / <kbd>W</kbd> (180&deg;) / <kbd>0</kbd> (already upright), then press <kbd>Enter</kbd> or <kbd>Space</kbd> to save &amp; advance. <kbd>&larr;</kbd>/<kbd>Backspace</kbd> to go back.
  </div>
</footer>

<script>
let ITEMS = [];
let SAVED = {};
let POS = 0;
let PREVIEW_DEG = 0; // clockwise degrees applied to current image so it displays upright
let CUR_IMG = null;

async function init() {
  const res = await fetch('/api/init');
  const data = await res.json();
  ITEMS = data.items || [];
  SAVED = data.rotations || {};
  const firstPending = ITEMS.findIndex(it => !SAVED[it.uid]);
  POS = firstPending >= 0 ? firstPending : 0;
  loadCurrent();
}

function updateStats() {
  const c = { 0: 0, 90: 0, 180: 0, 270: 0 };
  let done = 0;
  for (const it of ITEMS) {
    const r = SAVED[it.uid];
    if (r && c[r.fix_rotate_cw_deg] !== undefined) {
      c[r.fix_rotate_cw_deg]++;
      done++;
    }
  }
  const pct = ITEMS.length ? (100 * done / ITEMS.length) : 0;
  document.getElementById('progressBar').style.width = pct.toFixed(1) + '%';
  document.getElementById('statsRow').innerHTML = `
    <span class="chip">Done: <b>${done} / ${ITEMS.length}</b></span>
    <span class="chip">90&deg; CW: <b>${c[90]}</b></span>
    <span class="chip">180&deg;: <b>${c[180]}</b></span>
    <span class="chip">270&deg; CW (90&deg; CCW): <b>${c[270]}</b></span>
    <span class="chip">0&deg; (Already Upright): <b>${c[0]}</b></span>
  `;
}

function drawRotated() {
  const canvas = document.getElementById('rotCanvas');
  const ctx = canvas.getContext('2d');
  if (!CUR_IMG || !CUR_IMG.naturalWidth) return;
  const w = CUR_IMG.naturalWidth;
  const h = CUR_IMG.naturalHeight;
  const swap = (PREVIEW_DEG === 90 || PREVIEW_DEG === 270);
  canvas.width = swap ? h : w;
  canvas.height = swap ? w : h;
  ctx.save();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((PREVIEW_DEG * Math.PI) / 180);
  ctx.drawImage(CUR_IMG, -w / 2, -h / 2);
  ctx.restore();
}

function renderMeta() {
  updateStats();
  if (!ITEMS.length) {
    document.getElementById('metaLeft').textContent = 'No rotated menus found.';
    return;
  }
  const it = ITEMS[POS];
  const savedRec = SAVED[it.uid];
  const degLabel = PREVIEW_DEG === 270 ? '270\u00b0 CW (90\u00b0 CCW)' : `${PREVIEW_DEG}\u00b0 CW`;
  document.getElementById('metaLeft').innerHTML = `
    <b>#${POS + 1} / ${ITEMS.length}</b>
    <span class="badge badge-cohort">${it.cohort.toUpperCase()}</span>
    <span class="badge badge-split">${it.split}</span>
    <span>${it.page_id} (rating: ${it.quality_label || '-'})</span>
    <span class="badge badge-deg">Preview Fix: ${degLabel}</span>
    ${savedRec ? `<span class="badge badge-saved">Saved: ${savedRec.fix_rotate_cw_deg}&deg; CW</span>` : `<span class="badge badge-pending">Unsaved</span>`}
  `;
  document.getElementById('metaRight').textContent = it.upright_png_rel;
  document.querySelectorAll('.deg-btn').forEach(b => {
    b.classList.toggle('active', parseInt(b.dataset.deg, 10) === PREVIEW_DEG);
  });
}

function loadCurrent() {
  if (!ITEMS.length) { renderMeta(); return; }
  const it = ITEMS[POS];
  const savedRec = SAVED[it.uid];
  PREVIEW_DEG = savedRec ? savedRec.fix_rotate_cw_deg : 0;
  renderMeta();
  const img = new Image();
  img.onload = () => {
    CUR_IMG = img;
    drawRotated();
  };
  img.src = '/img/' + encodeURIComponent(it.uid);
}

function setPreviewDeg(deg) {
  PREVIEW_DEG = ((deg % 360) + 360) % 360;
  renderMeta();
  drawRotated();
}

function rotateStep(delta) {
  setPreviewDeg(PREVIEW_DEG + delta);
}

function step(delta) {
  if (!ITEMS.length) return;
  POS = Math.max(0, Math.min(ITEMS.length - 1, POS + delta));
  loadCurrent();
}

async function saveAndNext() {
  if (!ITEMS.length) return;
  const it = ITEMS[POS];
  const pill = document.getElementById('savePill');
  pill.textContent = 'Saving...';
  pill.className = 'save-pill saving';
  const payload = {
    uid: it.uid,
    cohort: it.cohort,
    page_id: it.page_id,
    split: it.split,
    upright_png_rel: it.upright_png_rel,
    fix_rotate_cw_deg: PREVIEW_DEG
  };
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (res.ok) {
    SAVED[it.uid] = payload;
    pill.textContent = 'Saved \u2713';
    pill.className = 'save-pill';
    if (POS < ITEMS.length - 1) {
      POS++;
      loadCurrent();
    } else {
      renderMeta();
    }
  } else {
    pill.textContent = 'Save FAILED!';
  }
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (k === 'q' || k === 'Q' || k === 'a' || k === 'A') {
    e.preventDefault(); rotateStep(-90);
  } else if (k === 'e' || k === 'E' || k === 'd' || k === 'D') {
    e.preventDefault(); rotateStep(90);
  } else if (k === 'w' || k === 'W' || k === 'f' || k === 'F') {
    e.preventDefault(); rotateStep(180);
  } else if (k === '0') {
    e.preventDefault(); setPreviewDeg(0);
  } else if (k === '1') {
    e.preventDefault(); setPreviewDeg(90);
  } else if (k === '2') {
    e.preventDefault(); setPreviewDeg(180);
  } else if (k === '3') {
    e.preventDefault(); setPreviewDeg(270);
  } else if (k === 'Enter' || k === ' ') {
    e.preventDefault(); saveAndNext();
  } else if (k === 'ArrowLeft' || k === 'Backspace') {
    e.preventDefault(); step(-1);
  } else if (k === 'ArrowRight') {
    e.preventDefault(); step(1);
  }
});

init();
</script>
</body>
</html>
"""


def make_handler(items: list[dict[str, Any]], img_map: dict[str, Path], rotations: dict[str, dict[str, Any]]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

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
                    snap = dict(rotations)
                self._send_json({"total": len(items), "items": items, "rotations": snap})
                return

            if parsed.path.startswith("/img/"):
                uid = unquote(parsed.path[len("/img/"):])
                p = img_map.get(uid)
                if p is None or not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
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
            if parsed.path != "/api/save":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            uid = str(req.get("uid", ""))
            if uid not in img_map:
                self._send_json({"error": "unknown uid"}, status=404)
                return
            deg = int(req.get("fix_rotate_cw_deg", 0))
            if deg not in (0, 90, 180, 270):
                self._send_json({"error": "invalid degree"}, status=400)
                return
            rec = {
                "uid": uid,
                "cohort": req.get("cohort"),
                "page_id": req.get("page_id"),
                "split": req.get("split"),
                "upright_png_rel": req.get("upright_png_rel"),
                "fix_rotate_cw_deg": deg,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            with _SAVE_LOCK:
                rotations[uid] = rec
                save_angles_atomic(rotations)
            self._send_json({"ok": True, "saved": rec})

    return Handler


def main() -> int:
    global LABELS_2259_JSON, ROTATION_OUT_JSON
    ap = argparse.ArgumentParser(description="Visual rotation-angle labeling tool for menus marked R")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--labels-json", type=Path, default=LABELS_2259_JSON)
    ap.add_argument("--out-json", type=Path, default=ROTATION_OUT_JSON)
    ap.add_argument("--min-label", type=int, default=0, help="Only include menus with numeric rating >= min-label")
    args = ap.parse_args()

    LABELS_2259_JSON = args.labels_json.resolve()
    ROTATION_OUT_JSON = args.out_json.resolve()

    items, img_map = load_rotated_items(LABELS_2259_JSON, min_label=args.min_label)
    rotations = load_saved_angles()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(items, img_map, rotations))
    print(
        f"[READY] Serving {len(items)} rotated menus at http://{args.host}:{args.port}/ "
        f"(saving to {ROTATION_OUT_JSON})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
