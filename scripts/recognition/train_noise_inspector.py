#!/usr/bin/env python3
"""Local web inspector to manually FILTER OUT (drop) noisy training crops.

Default state: KEPT. Clicking a card marks it RED (FILTER OUT / DROP).
Auto-saves every change to `<data_dir>/dropped_noise_ids.json`.
Supports pagination (100 cards/page), CER band filters, and bulk page actions.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --card: #1d212d;
    --border: #2c3244;
    --text: #e6e9f2;
    --muted: #9aa3b8;
    --drop-bg: #35161c;
    --drop-border: #ef4444;
    --btn: #252b3b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Meiryo", "Yu Gothic UI", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header {
    position: sticky; top: 0; z-index: 20;
    background: rgba(15, 17, 23, 0.96); backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 10px 18px; display: flex; flex-direction: column; gap: 8px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
  .title-block h1 { margin: 0; font-size: 16px; font-weight: 700; }
  .title-block .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .stats { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: var(--panel); border: 1px solid var(--border); }
  .pill.drop { background: #3b141a; border-color: #ef4444; color: #fca5a5; }
  .pill.keep { background: #122b1e; border-color: #22c55e; color: #86efac; }
  .controls { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }
  select, input[type="text"], button {
    background: var(--btn); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer;
  }
  input[type="text"] { cursor: text; width: 160px; }
  button:hover { border-color: #60a5fa; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  button.danger { background: #5a1820; border-color: #ef4444; color: #fecaca; }
  button.primary { background: #1d4ed8; border-color: #3b82f6; color: #fff; font-weight: 600; }
  .pager { display: flex; gap: 8px; align-items: center; font-size: 12px; color: var(--muted); }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
    gap: 10px; padding: 14px 18px 80px;
  }
  .card {
    background: var(--card); border: 2px solid var(--border); border-radius: 10px;
    padding: 9px 11px; cursor: pointer; transition: border-color 0.12s, background 0.12s;
    display: flex; flex-direction: column; gap: 6px; user-select: none;
  }
  .card:hover { border-color: #64748b; }
  .card.dropped { background: var(--drop-bg); border-color: var(--drop-border); }
  .card-top { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); gap: 8px; }
  .badge { padding: 2px 7px; border-radius: 999px; font-weight: 700; font-size: 11px; }
  .badge.keep { background: #122b1e; color: #86efac; border: 1px solid #166534; }
  .badge.drop { background: #7f1d1d; color: #fecaca; border: 1px solid #ef4444; }
  .img-wrap {
    background: #0b0d12; border: 1px solid #262c3d; border-radius: 6px;
    padding: 5px; min-height: 74px; display: flex; align-items: center; justify-content: flex-start; overflow-x: auto;
  }
  .img-wrap img { max-height: 70px; width: auto; display: block; }
  .gt { font-size: 14px; font-weight: 700; color: #fff; word-break: break-all; }
  .preds { font-size: 12px; color: #cbd5e1; display: flex; flex-direction: column; gap: 2px; word-break: break-all; }
  .preds span.tag { display: inline-block; width: 78px; color: var(--muted); font-weight: 600; }
  .toast {
    position: fixed; bottom: 16px; right: 18px; background: #1e293b; color: #e2e8f0;
    border: 1px solid #475569; padding: 8px 14px; border-radius: 8px; font-size: 12px;
    opacity: 0; transition: opacity 0.2s; pointer-events: none; z-index: 30;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <div class="row">
    <div class="title-block">
      <h1>__TITLE__</h1>
      <div class="sub">Click any card to mark <strong style="color:#fca5a5">✕ FILTER OUT (DROP)</strong>. Unselected cards stay KEPT. Auto-saved on every click.</div>
    </div>
    <div class="stats">
      <span class="pill" id="statTotal">Total: 0</span>
      <span class="pill" id="statFiltered">Filtered: 0</span>
      <span class="pill drop" id="statDrop">Filter Out (Drop): 0</span>
      <span class="pill keep" id="statKeep">Keep: 0</span>
    </div>
  </div>
  <div class="row">
    <div class="controls">
      <select id="filterMode">
        <option value="all">Show: All</option>
        <option value="dropped">Show: Marked to Drop</option>
        <option value="kept">Show: Kept Only</option>
      </select>
      <select id="cerBand">
        <option value="all">CER Band: All</option>
        <option value="l5_gt80">L5B &gt; 80%</option>
        <option value="l5_70_80">L5B 70–80%</option>
        <option value="l5_50_70">L5B 50–70%</option>
        <option value="r2_gt50">R2 also &gt; 50%</option>
        <option value="r2_eq0">R2 == 0% (Exact GT)</option>
      </select>
      <select id="sourceFilter"><option value="all">Source: All</option></select>
      <select id="sortMode">
        <option value="l5_desc">Sort: L5B CER (High → Low)</option>
        <option value="l6_desc">Sort: R2 CER (High → Low)</option>
        <option value="cer_desc">Sort: Avg CER (High → Low)</option>
        <option value="width_asc">Sort: Width (Short → Long)</option>
        <option value="width_desc">Sort: Width (Long → Short)</option>
      </select>
      <input type="text" id="searchBox" placeholder="Search GT / pred / id..." />
      <button class="danger" id="btnDropPage">Drop Page</button>
      <button id="btnKeepPage">Keep Page</button>
      <button class="primary" id="btnSave">Save Now</button>
    </div>
    <div class="pager">
      <button id="btnPrev">← Prev</button>
      <span id="pageInfo">Page 1 / 1</span>
      <button id="btnNext">Next →</button>
    </div>
  </div>
</header>
<main class="grid" id="grid"></main>
<div class="toast" id="toast">Saved</div>

<script>
const PAGE_SIZE = 100;
let ITEMS = [];
let DROPPED = new Set();
let CUR_PAGE = 0;

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window._t);
  window._t = setTimeout(() => el.classList.remove("show"), 1600);
}

async function saveDropped(silent = false) {
  const payload = { dropped_ids: Array.from(DROPPED).sort() };
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const j = await res.json();
  if (!silent) showToast(`Saved ${j.dropped_count} dropped IDs`);
}

function getFiltered() {
  const mode = document.getElementById("filterMode").value;
  const band = document.getElementById("cerBand").value;
  const src = document.getElementById("sourceFilter").value;
  const sort = document.getElementById("sortMode").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();

  let list = ITEMS.filter(it => {
    const isDrop = DROPPED.has(it.id);
    if (mode === "dropped" && !isDrop) return false;
    if (mode === "kept" && isDrop) return false;
    if (band === "l5_gt80" && !(it.cer_l5b > 0.80)) return false;
    if (band === "l5_70_80" && !(it.cer_l5b > 0.70 && it.cer_l5b <= 0.80)) return false;
    if (band === "l5_50_70" && !(it.cer_l5b > 0.50 && it.cer_l5b <= 0.70)) return false;
    if (band === "r2_gt50" && !(it.cer_l6d > 0.50)) return false;
    if (band === "r2_eq0" && !(it.cer_l6d === 0)) return false;
    if (src !== "all" && it.source !== src) return false;
    if (q) {
      const hay = `${it.id} ${it.gt} ${it.pred_l5b} ${it.pred_l6d} ${it.source}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sort === "l5_desc") list.sort((a, b) => (b.cer_l5b - a.cer_l5b) || (b.cer_l6d - a.cer_l6d));
  else if (sort === "l6_desc") list.sort((a, b) => (b.cer_l6d - a.cer_l6d) || (b.cer_l5b - a.cer_l5b));
  else if (sort === "cer_desc") list.sort((a, b) => b.cer_avg - a.cer_avg);
  else if (sort === "width_asc") list.sort((a, b) => a.valid_width - b.valid_width);
  else if (sort === "width_desc") list.sort((a, b) => b.valid_width - a.valid_width);
  return list;
}

function updateStats(filteredLen) {
  document.getElementById("statTotal").textContent = `Total: ${ITEMS.length}`;
  if (filteredLen !== undefined) document.getElementById("statFiltered").textContent = `Filtered: ${filteredLen}`;
  document.getElementById("statDrop").textContent = `Filter Out (Drop): ${DROPPED.size}`;
  document.getElementById("statKeep").textContent = `Keep: ${ITEMS.length - DROPPED.size}`;
}

function render(resetPage = false) {
  const list = getFiltered();
  const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
  if (resetPage) CUR_PAGE = 0;
  if (CUR_PAGE >= totalPages) CUR_PAGE = totalPages - 1;
  updateStats(list.length);

  document.getElementById("pageInfo").textContent = `Page ${CUR_PAGE + 1} / ${totalPages} (${list.length} items)`;
  document.getElementById("btnPrev").disabled = CUR_PAGE <= 0;
  document.getElementById("btnNext").disabled = CUR_PAGE >= totalPages - 1;

  const start = CUR_PAGE * PAGE_SIZE;
  const pageItems = list.slice(start, start + PAGE_SIZE);
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  pageItems.forEach((it, idx) => {
    const isDrop = DROPPED.has(it.id);
    const card = document.createElement("div");
    card.className = "card" + (isDrop ? " dropped" : "");
    const ori = it.orientation_flag === 1 ? "V" : "H";
    card.innerHTML = `
      <div class="card-top">
        <span>#${start + idx + 1} · <b>${it.source}</b> · ${it.crop_file} · ${ori} · w=${it.valid_width}</span>
        <span class="badge ${isDrop ? "drop" : "keep"}">${isDrop ? "✕ FILTER OUT" : "✓ KEEP"}</span>
      </div>
      <div class="img-wrap"><img loading="lazy" src="/crops/${encodeURIComponent(it.crop_file)}" alt="${it.crop_file}" /></div>
      <div class="gt">GT: ${escapeHtml(it.gt)}</div>
      <div class="preds">
        <div><span class="tag">L5B ${(it.cer_l5b * 100).toFixed(0)}%:</span> ${escapeHtml(it.pred_l5b || "(empty)")}</div>
        <div><span class="tag">R2  ${(it.cer_l6d * 100).toFixed(0)}%:</span> ${escapeHtml(it.pred_l6d || "(empty)")}</div>
      </div>
    `;
    card.addEventListener("click", () => {
      if (DROPPED.has(it.id)) DROPPED.delete(it.id);
      else DROPPED.add(it.id);
      const nowDrop = DROPPED.has(it.id);
      card.classList.toggle("dropped", nowDrop);
      const b = card.querySelector(".badge");
      b.className = "badge " + (nowDrop ? "drop" : "keep");
      b.textContent = nowDrop ? "✕ FILTER OUT" : "✓ KEEP";
      updateStats();
      saveDropped(true);
    });
    frag.appendChild(card);
  });
  grid.appendChild(frag);
  window.scrollTo({ top: 0, behavior: "instant" });
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

async function init() {
  const res = await fetch("/api/data");
  const data = await res.json();
  ITEMS = data.items || [];
  DROPPED = new Set(data.dropped_ids || []);
  const srcSel = document.getElementById("sourceFilter");
  const sources = Array.from(new Set(ITEMS.map(x => x.source))).sort();
  sources.forEach(s => {
    const o = document.createElement("option");
    o.value = s; o.textContent = `Source: ${s}`;
    srcSel.appendChild(o);
  });
  render(true);
}

["filterMode", "cerBand", "sourceFilter", "sortMode"].forEach(id => document.getElementById(id).addEventListener("change", () => render(true)));
document.getElementById("searchBox").addEventListener("input", () => render(true));
document.getElementById("btnPrev").addEventListener("click", () => { if (CUR_PAGE > 0) { CUR_PAGE--; render(false); } });
document.getElementById("btnNext").addEventListener("click", () => { CUR_PAGE++; render(false); });
document.getElementById("btnDropPage").addEventListener("click", () => {
  const list = getFiltered();
  const start = CUR_PAGE * PAGE_SIZE;
  list.slice(start, start + PAGE_SIZE).forEach(it => DROPPED.add(it.id));
  render(false);
  saveDropped(false);
});
document.getElementById("btnKeepPage").addEventListener("click", () => {
  const list = getFiltered();
  const start = CUR_PAGE * PAGE_SIZE;
  list.slice(start, start + PAGE_SIZE).forEach(it => DROPPED.delete(it.id));
  render(false);
  saveDropped(false);
});
document.getElementById("btnSave").addEventListener("click", () => saveDropped(false));
init();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--title", type=str, default="Train Noise Filter-Out Inspector")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    jsonl_p = data_dir / "candidates.jsonl"
    if not jsonl_p.is_file():
        jsonl_p = data_dir / "both_gt70_candidates.jsonl"
    crops_dir = data_dir / "crops"
    drop_p = data_dir / "dropped_noise_ids.json"
    assert jsonl_p.is_file(), f"Missing candidates jsonl in {data_dir}"

    items = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    html_bytes = HTML_PAGE.replace("__TITLE__", args.title).encode("utf-8")

    def load_dropped() -> list[str]:
        if drop_p.is_file():
            try:
                return list(json.loads(drop_p.read_text(encoding="utf-8")).get("dropped_ids", []))
            except Exception:
                return []
        return []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, html_bytes, "text/html; charset=utf-8")
                return
            if path == "/api/data":
                payload = json.dumps({"items": items, "dropped_ids": load_dropped()}, ensure_ascii=False).encode("utf-8")
                self._send(200, payload, "application/json; charset=utf-8")
                return
            if path.startswith("/crops/"):
                fname = Path(unquote(path[len("/crops/"):])).name
                fp = crops_dir / fname
                if fp.is_file():
                    self._send(200, fp.read_bytes(), "image/jpeg")
                    return
                self._send(404, b"Not found", "text/plain")
                return
            self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/api/save":
                ln = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(ln)
                obj = json.loads(raw.decode("utf-8"))
                dropped = sorted(set(str(x) for x in obj.get("dropped_ids", [])))
                out = {"dropped_count": len(dropped), "dropped_ids": dropped}
                drop_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
                resp = json.dumps({"ok": True, "dropped_count": len(dropped), "path": str(drop_p)}).encode("utf-8")
                self._send(200, resp, "application/json; charset=utf-8")
                return
            self._send(404, b"Not found", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{args.title} ready: http://127.0.0.1:{args.port} ({len(items)} items)", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
