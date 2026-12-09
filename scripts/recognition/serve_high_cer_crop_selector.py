#!/usr/bin/env python3
"""Localhost grid multi-selection tool for filtering >80% CER crops (Rank 5 -> Rank 4 -> Rank 3).

1. Scores Clean Held-Out v2 (Rank 5, 4, 3) with L4_v15 epoch_02 EMA + Adaptive CharLM v4
   (cached to `outputs/recognition/curation/high_cer_gt80_l4v15_20261203/candidates.json`).
2. Serves a dense paginated grid on 127.0.0.1 with click & Shift+Click multi-select,
   Rank 5 -> Rank 4 -> Rank 3 ordering, atomic saves to `reviews/high_cer_gt80_l4v15_kept_20261203.json`,
   and loopback session-token authentication (`#token=...` -> `X-Review-Token`).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import sys
import time
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_lineage_checkpoint import DEFAULT_VOCAB, _levenshtein, load_arm_arch  # noqa: E402
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std  # noqa: E402
from src.recognition.canonical_ctc import fold_parenthesis_logits  # noqa: E402
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config  # noqa: E402
from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402
from src.recognition.long_line_inference import stitch_window_logps, window_ranges  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints/l4_v15/epoch_02.pt"
DEFAULT_CHAR_LM = ROOT / "data/processed/lexicon/char_lm_4g_v4_2326.json.gz"
DEFAULT_MANIFEST = ROOT / "data/processed/recognition/clean_heldout_v2_20261201/clean_heldout_v2.jsonl"
DEFAULT_CACHE_DIR = ROOT / "outputs/recognition/curation/high_cer_gt80_l4v15_20261203"
DEFAULT_SAVE_PATH = ROOT / "reviews/high_cer_gt80_l4v15_kept_20261203.json"

WORKSPACE_MAP = sorted(
    json.loads((ROOT / "workspace_paths.json").read_text(encoding="utf-8")).items(),
    key=lambda kv: -len(kv[0]),
)


def resolve_moved_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    norm = raw_path.replace("\\", "/")
    root_s = str(ROOT).replace("\\", "/").rstrip("/") + "/"
    rel = norm[len(root_s):] if norm.lower().startswith(root_s.lower()) else norm
    for old_pref, new_pref in WORKSPACE_MAP:
        if rel == old_pref or rel.startswith(old_pref + "/"):
            cand = ROOT / (new_pref + rel[len(old_pref):])
            if cand.exists():
                return cand
    return p


@torch.no_grad()
def build_candidates(
    *,
    manifest_path: Path,
    ckpt_path: Path,
    char_lm_path: Path,
    cache_path: Path,
    cer_threshold: float = 0.80,
    batch_size: int = 64,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for r in raw_rows:
        try:
            rating = int(r.get("rating", r.get("manual_rating", 0)))
        except (TypeError, ValueError):
            rating = 0
        if rating not in (5, 4, 3):
            continue
        gt = normalize_digits(normalize_parentheses(str(r.get("text") or ""))).strip()
        if not gt:
            continue
        img_p = resolve_moved_path(str(r.get("image_abs") or ""))
        if not img_p.exists():
            continue
        rows.append(
            {
                **r,
                "_rating": rating,
                "_gt": gt,
                "_img_path": img_p,
            }
        )

    print(f"Loaded {len(rows)} Rank 5/4/3 crops from {manifest_path.name}. Running L4_v15 inference...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = load_arm_arch(
        ckpt_path, "ema", DEFAULT_VOCAB, "l4_h4_conformer2", device
    )
    lm = ImmutableCharNGramLM.load_gz(char_lm_path)
    dec_cfg = DecodeConfig(
        mode="beam4g_dn",
        alpha_lm=0.30,
        beam_width=5,
        topk_t=6,
        digit_neutral=True,
        routing="r1_short_greedy",
        short_greedy_max_chars=2,
        adaptive_confidence=True,
    )

    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = {
        b: [] for b in V2_RECOGNIZER_BUCKETS
    }
    item_ranges: list[list[tuple[int, int]]] = []
    for idx, r in enumerate(rows):
        with Image.open(r["_img_path"]) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(8, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
        w = rgb.width
        ori = int(r.get("orientation_flag", 0))
        ranges = window_ranges(w, max_width=512, overlap=100) if w > 512 else [(0, w)]
        item_ranges.append(ranges)
        for win_i, (left, right) in enumerate(ranges):
            crop = rgb if (left == 0 and right == w and w <= 512) else rgb.crop((left, 0, right, 64))
            vw = max(1, min(right - left, 512))
            bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
            t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
            vt = max(1, (vw + 3) // 4)
            by_bucket[bucket].append((idx, win_i, t_in[0], ori, vt))

    item_logps: list[list[torch.Tensor | None]] = [[None for _ in r] for r in item_ranges]
    with torch.inference_mode():
        for bucket in V2_RECOGNIZER_BUCKETS:
            group = by_bucket[bucket]
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().float()
                folded = fold_parenthesis_logits(logits, char_to_id, drop_aliases=False)
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    item_logps[orig_idx][win_i] = F.log_softmax(folded[:vt, b_i, :], dim=-1)

    preds: list[str] = []
    for i in range(len(rows)):
        stitched = stitch_window_logps(
            [x for x in item_logps[i] if x is not None], item_ranges[i]
        )
        d = decode_with_config(stitched, id_to_char, dec_cfg, lm=lm)
        preds.append(str(d["text"]))

    candidates: list[dict[str, Any]] = []
    for idx, (r, pred) in enumerate(zip(rows, preds)):
        gt = r["_gt"]
        pr = normalize_digits(normalize_parentheses(pred)).strip()
        ed = _levenshtein(gt, pr)
        cer = ed / max(1, len(gt))
        if cer > cer_threshold:
            rel_img = str(r["_img_path"].resolve().relative_to(ROOT.resolve())).replace("\\", "/")
            candidates.append(
                {
                    "crop_id": str(r.get("crop_id") or f"row_{idx}"),
                    "split": str(r.get("split") or ""),
                    "source_menu": str(r.get("source_menu") or ""),
                    "rating": r["_rating"],
                    "is_hw": bool(r.get("is_hw", False)),
                    "gt": gt,
                    "pred": pr,
                    "edits": ed,
                    "gt_len": len(gt),
                    "cer": round(cer, 4),
                    "cer_pct": round(cer * 100.0, 1),
                    "image_rel": rel_img,
                }
            )

    # Strict order: Rank 5 first -> Rank 4 -> Rank 3, then highest CER first
    candidates.sort(key=lambda c: (-c["rating"], -c["cer"], c["source_menu"], c["crop_id"]))
    for i, c in enumerate(candidates):
        c["index"] = i

    counts = dict(Counter(f"R{c['rating']}" for c in candidates))
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "cer_threshold": cer_threshold,
        "total_scored_r3_to_r5": len(rows),
        "total_candidates": len(candidates),
        "counts_by_rank": counts,
        "candidates": candidates,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_path)
    print(
        f"Built {len(candidates)} candidates (CER > {cer_threshold*100:.0f}%) in {payload['elapsed_sec']}s: "
        f"{counts} -> {cache_path}",
        flush=True,
    )
    return payload


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>High-CER (>80%) Crop Multi-Selector — R5 → R4 → R3</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --keep: #10b981;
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
  .pill.keep { background: #064e3b; border-color: var(--keep); color: #6ee7b7; }
  button, select {
    font: inherit; font-size: 13px; padding: 6px 11px; border-radius: 6px;
    background: #1e293b; color: var(--text); border: 1px solid #475569; cursor: pointer;
  }
  button:hover { background: #334155; }
  button.primary { background: var(--keep); color: #052e16; border-color: var(--keep); font-weight: 700; }
  button.primary:hover { background: #34d399; }
  button.danger { background: #7f1d1d; border-color: #ef4444; color: #fecaca; }
  .spacer { flex: 1; }
  .toolbar {
    padding: 8px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: #0f172a; border-bottom: 1px solid var(--border); font-size: 13px;
  }
  main { padding: 12px 16px 32px; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 10px;
  }
  .card {
    position: relative; background: var(--card); border: 2px solid var(--border);
    border-radius: 10px; padding: 8px; cursor: pointer; user-select: none;
    transition: border-color 0.08s, transform 0.06s, background 0.08s;
    display: flex; flex-direction: column; gap: 6px;
  }
  .card:hover { border-color: #64748b; }
  .card.kept {
    border-color: var(--keep);
    background: #0b2922;
    box-shadow: 0 0 0 1px var(--keep) inset;
  }
  .card-top { display: flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 700; }
  .badge { padding: 2px 6px; border-radius: 4px; }
  .r5 { background: #065f46; color: #a7f3d0; }
  .r4 { background: #075985; color: #bae6fd; }
  .r3 { background: #78350f; color: #fde68a; }
  .hw { background: #581c87; color: #e9d5ff; }
  .cer { background: #7f1d1d; color: #fecaca; margin-left: auto; }
  .keep-mark {
    position: absolute; top: 6px; right: 6px; width: 22px; height: 22px;
    border-radius: 999px; background: var(--keep); color: #052e16;
    display: none; align-items: center; justify-content: center; font-weight: 900; font-size: 13px;
  }
  .card.kept .keep-mark { display: flex; }
  .img-wrap {
    width: 100%; height: 84px; background: #fff; border-radius: 6px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
  }
  .img-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .txt { font-size: 13px; line-height: 1.3; overflow-wrap: anywhere; }
  .gt { color: #f8fafc; font-weight: 700; }
  .pred { color: #fda4af; }
  .meta { font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pager {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    margin-top: 16px;
  }
  #saveStatus { font-size: 12px; color: #6ee7b7; }
</style>
</head>
<body>
<header>
  <h1>High-CER (&gt;80%) Crop Selector (R5 → R4 → R3)</h1>
  <span id="summaryPill" class="pill">Loading…</span>
  <span id="keptPill" class="pill keep">Kept: 0</span>
  <span id="saveStatus"></span>
  <div class="spacer"></div>
  <button id="exportBtn" class="primary">Download Kept JSONL</button>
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
    <select id="keptFilter">
      <option value="all">All</option>
      <option value="kept">Kept only</option>
      <option value="unkept">Unkept only</option>
    </select>
  </label>
  <label>Per page:
    <select id="pageSize">
      <option value="24">24</option>
      <option value="36" selected>36</option>
      <option value="60">60</option>
      <option value="100">100</option>
    </select>
  </label>
  <button id="keepPageBtn">Keep All on Page</button>
  <button id="clearPageBtn" class="danger">Unkeep Page</button>
  <div class="spacer"></div>
  <span style="color:var(--muted);font-size:12px;">Click card to toggle KEEP • Shift+Click for range select • ←/→ keys to change page</span>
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
let allCandidates = [];
let keptSet = new Set();
let filtered = [];
let page = 0;
let lastClickedIdxInPage = null;

const el = id => document.getElementById(id);

async function saveState() {
  el('saveStatus').textContent = 'Saving…';
  try {
    const resp = await fetch('/api/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Review-Token': token },
      body: JSON.stringify({ kept_crop_ids: Array.from(keptSet).sort() }),
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const data = await resp.json();
    el('saveStatus').textContent = `Saved (${data.kept_count} kept)`;
  } catch (e) {
    el('saveStatus').textContent = 'Save error: ' + e;
  }
}

function updateCounts() {
  el('keptPill').textContent = `Kept: ${keptSet.size}`;
}

function applyFilters(resetPage = true) {
  const rf = el('rankFilter').value;
  const kf = el('keptFilter').value;
  filtered = allCandidates.filter(c => {
    if (rf !== 'all' && String(c.rating) !== rf) return false;
    const isKept = keptSet.has(c.crop_id);
    if (kf === 'kept' && !isKept) return false;
    if (kf === 'unkept' && isKept) return false;
    return true;
  });
  if (resetPage) page = 0;
  const ps = Number(el('pageSize').value);
  const totalPages = Math.max(1, Math.ceil(filtered.length / ps));
  if (page >= totalPages) page = totalPages - 1;
  render();
}

function render() {
  const ps = Number(el('pageSize').value);
  const totalPages = Math.max(1, Math.ceil(filtered.length / ps));
  const start = page * ps;
  const slice = filtered.slice(start, start + ps);
  el('pageLabel').textContent = `Page ${page + 1} / ${totalPages} (${filtered.length} shown)`;
  el('prevBtn').disabled = page <= 0;
  el('nextBtn').disabled = page >= totalPages - 1;
  lastClickedIdxInPage = null;

  const grid = el('grid');
  grid.innerHTML = '';
  slice.forEach((c, localIdx) => {
    const card = document.createElement('div');
    card.className = 'card' + (keptSet.has(c.crop_id) ? ' kept' : '');
    card.dataset.id = c.crop_id;

    const mark = document.createElement('div');
    mark.className = 'keep-mark';
    mark.textContent = '✓';
    card.appendChild(mark);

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
    const cb = document.createElement('span');
    cb.className = 'badge cer';
    cb.textContent = `CER ${c.cer_pct}%`;
    top.appendChild(cb);
    card.appendChild(top);

    const wrap = document.createElement('div');
    wrap.className = 'img-wrap';
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.src = `/crop/${c.index}`;
    img.alt = c.crop_id;
    wrap.appendChild(img);
    card.appendChild(wrap);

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

    card.addEventListener('click', (ev) => {
      const wantKeep = !keptSet.has(c.crop_id);
      if (ev.shiftKey && lastClickedIdxInPage !== null) {
        const lo = Math.min(lastClickedIdxInPage, localIdx);
        const hi = Math.max(lastClickedIdxInPage, localIdx);
        for (let k = lo; k <= hi; k++) {
          const id = slice[k].crop_id;
          if (wantKeep) keptSet.add(id); else keptSet.delete(id);
          const node = grid.children[k];
          if (node) node.classList.toggle('kept', wantKeep);
        }
      } else {
        if (wantKeep) keptSet.add(c.crop_id); else keptSet.delete(c.crop_id);
        card.classList.toggle('kept', wantKeep);
      }
      lastClickedIdxInPage = localIdx;
      updateCounts();
      saveState();
    });
    grid.appendChild(card);
  });
  updateCounts();
}

el('rankFilter').addEventListener('change', () => applyFilters(true));
el('keptFilter').addEventListener('change', () => applyFilters(true));
el('pageSize').addEventListener('change', () => applyFilters(true));
el('prevBtn').addEventListener('click', () => { if (page > 0) { page--; render(); window.scrollTo(0, 0); } });
el('nextBtn').addEventListener('click', () => { page++; render(); window.scrollTo(0, 0); });

el('keepPageBtn').addEventListener('click', () => {
  const ps = Number(el('pageSize').value);
  filtered.slice(page * ps, (page + 1) * ps).forEach(c => keptSet.add(c.crop_id));
  render();
  saveState();
});
el('clearPageBtn').addEventListener('click', () => {
  const ps = Number(el('pageSize').value);
  filtered.slice(page * ps, (page + 1) * ps).forEach(c => keptSet.delete(c.crop_id));
  render();
  saveState();
});
el('exportBtn').addEventListener('click', () => {
  const lines = allCandidates
    .filter(c => keptSet.has(c.crop_id))
    .map(c => JSON.stringify(c))
    .join('\n') + '\n';
  const blob = new Blob([lines], { type: 'application/x-ndjson' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'kept_high_cer_gt80_crops.jsonl';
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
  allCandidates = data.candidates || [];
  keptSet = new Set(data.kept_crop_ids || []);
  const cr = data.counts_by_rank || {};
  el('summaryPill').textContent = `Total >80% CER: ${allCandidates.length} (R5: ${cr.R5 || 0}, R4: ${cr.R4 || 0}, R3: ${cr.R3 || 0})`;
  applyFilters(true);
})();
</script>
</body>
</html>
"""


def serve_selector(cache_path: Path, save_path: Path, host: str, port: int) -> None:
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = payload["candidates"]
    asset_map = {c["index"]: (ROOT / c["image_rel"]).resolve() for c in candidates}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)

    def _load_kept() -> list[str]:
        if not save_path.exists():
            return []
        try:
            obj = json.loads(save_path.read_text(encoding="utf-8"))
            return list(obj.get("kept_crop_ids") or [])
        except Exception:
            return []

    def _save_kept(kept_ids: list[str]) -> dict[str, Any]:
        valid_ids = {c["crop_id"] for c in candidates}
        cleaned = sorted(i for i in set(kept_ids) if i in valid_ids)
        kept_rows = [c for c in candidates if c["crop_id"] in set(cleaned)]
        out = {
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cer_threshold": payload["cer_threshold"],
            "kept_count": len(cleaned),
            "kept_by_rank": dict(Counter(f"R{c['rating']}" for c in kept_rows)),
            "kept_crop_ids": cleaned,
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
                        "counts_by_rank": payload["counts_by_rank"],
                        "candidates": candidates,
                        "kept_crop_ids": _load_kept(),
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
                res = _save_kept(list(body.get("kept_crop_ids") or []))
                self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/#token={token}"
    print(f"SELECTOR_READY url={url} total={len(candidates)} save_path={save_path}", flush=True)
    server.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--char-lm", type=Path, default=DEFAULT_CHAR_LM)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--save-path", type=Path, default=DEFAULT_SAVE_PATH)
    ap.add_argument("--cer-threshold", type=float, default=0.80)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8778)
    args = ap.parse_args()

    cache_path = args.cache_dir / "candidates.json"
    if args.rebuild or not cache_path.exists():
        build_candidates(
            manifest_path=args.manifest,
            ckpt_path=args.ckpt,
            char_lm_path=args.char_lm,
            cache_path=cache_path,
            cer_threshold=args.cer_threshold,
        )
    if args.build_only:
        return 0
    serve_selector(cache_path=cache_path, save_path=args.save_path, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
