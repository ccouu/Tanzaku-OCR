#!/usr/bin/env python3
"""Localhost rotation-correction grid tool for the manually kept >80% CER crops (R5 -> R4 -> R3).

Loads ONLY the kept crop IDs from `reviews/high_cer_gt80_l4v15_kept_20261203.json`,
joined with `outputs/recognition/curation/high_cer_gt80_l4v15_20261203/candidates.json`.
Saves clockwise rotation corrections (`0`, `90`, `180`, `270`) atomically to
`reviews/high_cer_gt80_l4v15_rotations_20261203.json` using loopback session-token auth.
Never modifies original image files on disk.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import time
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES = ROOT / "outputs/recognition/curation/high_cer_gt80_l4v15_20261203/candidates.json"
DEFAULT_KEPT = ROOT / "reviews/high_cer_gt80_l4v15_kept_20261203.json"
DEFAULT_SAVE = ROOT / "reviews/high_cer_gt80_l4v15_rotations_20261203.json"


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Crop Rotation Corrector (Selected >80% CER Crops)</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --accent: #f59e0b;
    --ok: #10b981;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20;
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 10px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }
  h1 { font-size: 16px; margin: 0; white-space: nowrap; }
  .pill {
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: #1e293b; border: 1px solid var(--border);
  }
  .pill.rot { background: #451a03; border-color: var(--accent); color: #fcd34d; }
  button, select {
    font: inherit; font-size: 12px; padding: 5px 10px; border-radius: 6px;
    background: #1e293b; color: var(--text); border: 1px solid #475569; cursor: pointer;
  }
  button:hover { background: #334155; }
  button.primary { background: var(--ok); color: #052e16; border-color: var(--ok); font-weight: 700; }
  .spacer { flex: 1; }
  .toolbar {
    padding: 8px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: #0f172a; border-bottom: 1px solid var(--border); font-size: 13px;
  }
  main { padding: 12px 16px 32px; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
    gap: 10px;
  }
  .card {
    background: var(--card); border: 2px solid var(--border);
    border-radius: 10px; padding: 8px;
    display: flex; flex-direction: column; gap: 6px;
    transition: border-color 0.08s, background 0.08s;
  }
  .card.rotated {
    border-color: var(--accent);
    background: #271e12;
  }
  .card-top { display: flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 700; }
  .badge { padding: 2px 6px; border-radius: 4px; }
  .r5 { background: #065f46; color: #a7f3d0; }
  .r4 { background: #075985; color: #bae6fd; }
  .r3 { background: #78350f; color: #fde68a; }
  .hw { background: #581c87; color: #e9d5ff; }
  .ang { margin-left: auto; background: #334155; color: #e2e8f0; }
  .card.rotated .ang { background: var(--accent); color: #1c1917; }
  .img-wrap {
    width: 100%; height: 120px; background: #fff; border-radius: 6px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
    cursor: pointer; position: relative;
  }
  .img-wrap img {
    max-width: 92%; max-height: 92%; object-fit: contain;
    transition: transform 0.12s ease;
  }
  .btn-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }
  .btn-row button { padding: 5px 4px; font-size: 12px; font-weight: 700; }
  .btn-row button.active {
    background: var(--accent); color: #1c1917; border-color: var(--accent);
  }
  .btn-row button.active.zero {
    background: var(--ok); color: #052e16; border-color: var(--ok);
  }
  .txt { font-size: 12px; line-height: 1.3; overflow-wrap: anywhere; }
  .gt { color: #f8fafc; font-weight: 700; }
  .pred { color: #fda4af; }
  .meta { font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pager { display: flex; align-items: center; justify-content: center; gap: 10px; margin-top: 16px; }
  #saveStatus { font-size: 12px; color: #6ee7b7; }
</style>
</head>
<body>
<header>
  <h1>Crop Rotation Corrector (Selected Crops Only)</h1>
  <span id="summaryPill" class="pill">Loading…</span>
  <span id="rotPill" class="pill rot">Rotated: 0</span>
  <span id="saveStatus"></span>
  <div class="spacer"></div>
  <button id="exportBtn" class="primary">Download Rotations JSON</button>
</header>

<div class="toolbar">
  <label>Rank:
    <select id="rankFilter">
      <option value="all">All (R5 → R4 → R3)</option>
      <option value="5">Rank 5 only</option>
      <option value="4">Rank 4 only</option>
      <option value="3">Rank 3 only</option>
    </select>
  </label>
  <label>Show:
    <select id="rotFilter">
      <option value="all">All</option>
      <option value="rotated">Rotated (!= 0°)</option>
      <option value="zero">Unchanged (0°)</option>
    </select>
  </label>
  <label>Per page:
    <select id="pageSize">
      <option value="24">24</option>
      <option value="36" selected>36</option>
      <option value="60">60</option>
    </select>
  </label>
  <div class="spacer"></div>
  <span style="color:var(--muted);font-size:12px;">Click image to cycle 0° → +90° → 180° → -90° • Or click exact angle button • ←/→ keys to change page</span>
</div>

<main>
  <div id="grid" class="grid"></div>
  <div class="pager">
    <button id="prevBtn">← Previous</button>
    <span id="pageLabel">Page 1 / 1</span>
    <button id="nextBtn">Next →</button>
  </div>
</main>

<script>
const token = new URLSearchParams(location.hash.replace(/^#/, '')).get('token') || '';
let items = [];
let rotations = {}; // crop_id -> 0 | 90 | 180 | 270 (clockwise degrees to apply)
let filtered = [];
let page = 0;

const el = id => document.getElementById(id);
const ANGLES = [
  { deg: 0, label: '0°' },
  { deg: 270, label: '↶ -90°' },
  { deg: 90, label: '↷ +90°' },
  { deg: 180, label: '180°' },
];

function getDeg(id) {
  return Number(rotations[id] || 0);
}

function formatDeg(deg) {
  if (deg === 270) return '-90° (CCW)';
  if (deg === 90) return '+90° (CW)';
  if (deg === 180) return '180°';
  return '0°';
}

function updateCounts() {
  const nRot = Object.values(rotations).filter(v => Number(v) !== 0).length;
  el('rotPill').textContent = `Rotated: ${nRot}`;
}

async function saveState() {
  el('saveStatus').textContent = 'Saving…';
  try {
    const resp = await fetch('/api/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Review-Token': token },
      body: JSON.stringify({ rotations_cw_deg: rotations }),
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const data = await resp.json();
    el('saveStatus').textContent = `Saved (${data.rotated_count} rotated)`;
  } catch (e) {
    el('saveStatus').textContent = 'Save error: ' + e;
  }
}

function applyFilters(resetPage = true) {
  const rf = el('rankFilter').value;
  const rotf = el('rotFilter').value;
  filtered = items.filter(c => {
    if (rf !== 'all' && String(c.rating) !== rf) return false;
    const d = getDeg(c.crop_id);
    if (rotf === 'rotated' && d === 0) return false;
    if (rotf === 'zero' && d !== 0) return false;
    return true;
  });
  if (resetPage) page = 0;
  const ps = Number(el('pageSize').value);
  const totalPages = Math.max(1, Math.ceil(filtered.length / ps));
  if (page >= totalPages) page = totalPages - 1;
  render();
}

function setCardRotation(card, img, angBadge, btnRow, cropId, deg) {
  if (deg === 0) delete rotations[cropId]; else rotations[cropId] = deg;
  card.classList.toggle('rotated', deg !== 0);
  angBadge.textContent = formatDeg(deg);
  const scale = (deg === 90 || deg === 270) ? ' scale(0.72)' : '';
  img.style.transform = `rotate(${deg}deg)${scale}`;
  Array.from(btnRow.children).forEach(b => {
    const bDeg = Number(b.dataset.deg);
    b.classList.toggle('active', bDeg === deg);
    b.classList.toggle('zero', bDeg === 0 && deg === 0);
  });
  updateCounts();
  saveState();
}

function render() {
  const ps = Number(el('pageSize').value);
  const totalPages = Math.max(1, Math.ceil(filtered.length / ps));
  const start = page * ps;
  const slice = filtered.slice(start, start + ps);
  el('pageLabel').textContent = `Page ${page + 1} / ${totalPages} (${filtered.length} shown)`;
  el('prevBtn').disabled = page <= 0;
  el('nextBtn').disabled = page >= totalPages - 1;

  const grid = el('grid');
  grid.innerHTML = '';
  slice.forEach(c => {
    const deg = getDeg(c.crop_id);
    const card = document.createElement('div');
    card.className = 'card' + (deg !== 0 ? ' rotated' : '');

    const top = document.createElement('div');
    top.className = 'card-top';
    const rb = document.createElement('span');
    rb.className = `badge r${c.rating}`;
    rb.textContent = `R${c.rating}`;
    top.appendChild(rb);
    if (c.is_hw) {
      const hb = document.createElement('span');
      hb.className = 'badge hw';
      hb.textContent = 'HW';
      top.appendChild(hb);
    }
    const angBadge = document.createElement('span');
    angBadge.className = 'badge ang';
    angBadge.textContent = formatDeg(deg);
    top.appendChild(angBadge);
    card.appendChild(top);

    const wrap = document.createElement('div');
    wrap.className = 'img-wrap';
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.src = `/crop/${c.index}`;
    img.alt = c.crop_id;
    const scale = (deg === 90 || deg === 270) ? ' scale(0.72)' : '';
    img.style.transform = `rotate(${deg}deg)${scale}`;
    wrap.appendChild(img);
    card.appendChild(wrap);

    const btnRow = document.createElement('div');
    btnRow.className = 'btn-row';
    ANGLES.forEach(a => {
      const b = document.createElement('button');
      b.dataset.deg = String(a.deg);
      b.textContent = a.label;
      if (a.deg === deg) {
        b.classList.add('active');
        if (deg === 0) b.classList.add('zero');
      }
      b.addEventListener('click', () => setCardRotation(card, img, angBadge, btnRow, c.crop_id, a.deg));
      btnRow.appendChild(b);
    });
    card.appendChild(btnRow);

    wrap.addEventListener('click', () => {
      const order = [0, 90, 180, 270];
      const nextDeg = order[(order.indexOf(getDeg(c.crop_id)) + 1) % order.length];
      setCardRotation(card, img, angBadge, btnRow, c.crop_id, nextDeg);
    });

    const txt = document.createElement('div');
    txt.className = 'txt';
    const gtDiv = document.createElement('div');
    gtDiv.className = 'gt';
    gtDiv.textContent = `GT: ${c.gt}`;
    const prDiv = document.createElement('div');
    prDiv.className = 'pred';
    prDiv.textContent = `PR: ${c.pred || '∅'}`;
    txt.appendChild(gtDiv);
    txt.appendChild(prDiv);
    card.appendChild(txt);

    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${c.source_menu} • ${c.crop_id}`;
    card.appendChild(meta);

    grid.appendChild(card);
  });
  updateCounts();
}

el('rankFilter').addEventListener('change', () => applyFilters(true));
el('rotFilter').addEventListener('change', () => applyFilters(true));
el('pageSize').addEventListener('change', () => applyFilters(true));
el('prevBtn').addEventListener('click', () => { if (page > 0) { page--; render(); window.scrollTo(0, 0); } });
el('nextBtn').addEventListener('click', () => { page++; render(); window.scrollTo(0, 0); });
el('exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ rotations_cw_deg: rotations }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'kept_crop_rotations.json';
  a.click();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' && page > 0) { page--; render(); window.scrollTo(0, 0); }
  if (e.key === 'ArrowRight') {
    const ps = Number(el('pageSize').value);
    if ((page + 1) * ps < filtered.length) { page++; render(); window.scrollTo(0, 0); }
  }
});

(async () => {
  const resp = await fetch('/api/data');
  const data = await resp.json();
  items = data.items || [];
  rotations = data.rotations_cw_deg || {};
  const cr = data.counts_by_rank || {};
  el('summaryPill').textContent = `Selected crops: ${items.length} (R5: ${cr.R5 || 0}, R4: ${cr.R4 || 0}, R3: ${cr.R3 || 0})`;
  applyFilters(true);
})();
</script>
</body>
</html>
"""


def serve_rotation_corrector(
    candidates_path: Path,
    kept_path: Path,
    save_path: Path,
    host: str,
    port: int,
) -> None:
    cand_payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    kept_payload = json.loads(kept_path.read_text(encoding="utf-8"))
    kept_ids = set(kept_payload.get("kept_crop_ids") or [])

    # Preserve strict R5 -> R4 -> R3 order from candidates.json, filtered ONLY to kept crops
    selected: list[dict[str, Any]] = []
    for c in cand_payload["candidates"]:
        if c["crop_id"] in kept_ids:
            selected.append(c)

    asset_map = {c["index"]: (ROOT / c["image_rel"]).resolve() for c in selected}
    counts_by_rank = dict(Counter(f"R{c['rating']}" for c in selected))
    valid_ids = {c["crop_id"] for c in selected}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)

    def _load_rotations() -> dict[str, int]:
        if not save_path.exists():
            return {}
        try:
            obj = json.loads(save_path.read_text(encoding="utf-8"))
            raw = obj.get("rotations_cw_deg") or {}
            return {k: int(v) for k, v in raw.items() if k in valid_ids and int(v) in (90, 180, 270)}
        except Exception:
            return {}

    def _save_rotations(raw_map: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, int] = {}
        for k, v in raw_map.items():
            if k not in valid_ids:
                continue
            deg = int(v) % 360
            if deg in (90, 180, 270):
                cleaned[k] = deg
        angle_counts = dict(Counter(str(v) for v in cleaned.values()))
        out = {
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "selected_total": len(selected),
            "rotated_count": len(cleaned),
            "counts_by_angle_cw": angle_counts,
            "rotations_cw_deg": cleaned,
        }
        tmp = save_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(save_path)
        return out

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/data":
                body = json.dumps(
                    {
                        "counts_by_rank": counts_by_rank,
                        "items": selected,
                        "rotations_cw_deg": _load_rotations(),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            if parsed.path.startswith("/crop/"):
                try:
                    idx = int(parsed.path.split("/")[-1])
                    p = asset_map.get(idx)
                    if not p or not p.is_file() or not p.is_relative_to(ROOT.resolve()):
                        self._send(404, b"Not found", "text/plain")
                        return
                    ctype = mimetypes.guess_type(str(p))[0] or "image/png"
                    self._send(200, p.read_bytes(), ctype)
                    return
                except Exception:
                    self._send(400, b"Bad request", "text/plain")
                    return
            self._send(404, b"Not found", "text/plain")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/save":
                self._send(404, b"Not found", "text/plain")
                return
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self._send(403, b'{"error":"invalid token"}', "application/json")
                return
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(n, 5 * 1024 * 1024))
            try:
                body = json.loads(raw.decode("utf-8"))
                res = _save_rotations(dict(body.get("rotations_cw_deg") or {}))
                self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/#token={token}"
    print(f"ROTATION_READY url={url} selected={len(selected)} counts={counts_by_rank} save_path={save_path}", flush=True)
    server.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    ap.add_argument("--kept", type=Path, default=DEFAULT_KEPT)
    ap.add_argument("--save-path", type=Path, default=DEFAULT_SAVE)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8779)
    args = ap.parse_args()
    serve_rotation_corrector(
        candidates_path=args.candidates,
        kept_path=args.kept,
        save_path=args.save_path,
        host=args.host,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
