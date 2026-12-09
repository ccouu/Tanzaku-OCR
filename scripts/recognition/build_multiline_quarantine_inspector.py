#!/usr/bin/env python3
"""Build a standalone HTML inspection page for PaddleOCR-VL quarantined multiline crops."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
QUAR_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/r35_multiline_quarantine.jsonl"
OUT_HTML = ROOT / "outputs/recognition/inspection/retty_batch8_multiline_quarantine_20261206/index.html"


def img_to_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def main() -> int:
    if not QUAR_JSONL.is_file():
        raise FileNotFoundError(f"Missing quarantine file: {QUAR_JSONL}")

    rows: list[dict[str, Any]] = [
        json.loads(ln) for ln in QUAR_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    items = []
    for r in rows:
        p = Path(r.get("disp_abs") or r.get("ctc_abs") or "")
        items.append(
            {
                "crop_id": str(r.get("crop_id") or ""),
                "page_id": str(r.get("page_id") or ""),
                "rating": int(r.get("menu_rating") or 0),
                "orient": int(r.get("orientation_flag") or 0),
                "hw": bool(r.get("menu_heavily_handwritten", False)),
                "num_lines": int(r.get("paddle_num_lines") or 2),
                "raw_paddle": str(r.get("raw_paddle_multiline") or ""),
                "pred_qwen3": str(r.get("pred_qwen3vl") or ""),
                "pred_l4": str(r.get("pred_l4_v15") or ""),
                "orig_src": str(r.get("original_label_source") or ""),
                "img": img_to_data_uri(p),
            }
        )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Batch 8 Multiline Quarantine Inspector ({len(items)} crops)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f1217; color: #e8edf3; }}
  header {{ position: sticky; top: 0; z-index: 10; background: #181d26; border-bottom: 1px solid #2b3342; padding: 12px 18px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
  h1 {{ margin: 0; font-size: 16px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  select, input {{ background: #232a36; color: #e8edf3; border: 1px solid #3a4559; border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  .stats {{ font-size: 13px; color: #9fb0c6; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; padding: 16px; }}
  .card {{ background: #181d26; border: 1px solid #2b3342; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card-head {{ padding: 8px 12px; background: #1e2532; border-bottom: 1px solid #2b3342; display: flex; justify-content: space-between; align-items: center; font-size: 12px; gap: 6px; flex-wrap: wrap; }}
  .badge {{ padding: 2px 7px; border-radius: 5px; font-weight: 700; font-size: 11px; }}
  .b-ml {{ background: #7f1d1d; color: #fecaca; }}
  .b-rat {{ background: #1e3a5f; color: #93c5fd; }}
  .b-ori {{ background: #312e81; color: #c7d2fe; }}
  .b-hw {{ background: #78350f; color: #fde68a; }}
  .img-box {{ background: #090b0f; padding: 10px; display: flex; align-items: center; justify-content: center; min-height: 90px; max-height: 220px; overflow: hidden; }}
  .img-box img {{ max-width: 100%; max-height: 200px; object-fit: contain; border-radius: 4px; }}
  .preds {{ padding: 10px 12px; font-size: 13px; display: flex; flex-direction: column; gap: 6px; }}
  .pred-row {{ display: flex; gap: 8px; align-items: flex-start; }}
  .lbl {{ min-width: 78px; color: #94a3b8; font-size: 11px; font-weight: 700; text-transform: uppercase; padding-top: 2px; }}
  .val {{ flex: 1; white-space: pre-wrap; word-break: break-word; font-family: "Yu Gothic UI", "Meiryo", sans-serif; background: #11151d; padding: 4px 8px; border-radius: 5px; border: 1px solid #252e3d; }}
  .val-paddle {{ border-color: #991b1b; color: #fecaca; }}
  .val-l4 {{ color: #93c5fd; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Batch 8 Multiline Quarantine Inspector (Excluded from CTC Training)</h1>
    <div class="stats" id="stats">Loading...</div>
  </div>
  <div class="controls">
    <select id="fRat">
      <option value="all">All Ratings</option>
      <option value="5">Rating 5</option>
      <option value="4">Rating 4</option>
      <option value="3">Rating 3</option>
    </select>
    <select id="fOri">
      <option value="all">All Orientations</option>
      <option value="0">Horizontal</option>
      <option value="1">Vertical</option>
    </select>
    <select id="fLines">
      <option value="all">All Line Counts</option>
      <option value="2">2 Lines</option>
      <option value="3+">3+ Lines</option>
    </select>
    <input id="fSearch" type="text" placeholder="Search text / crop_id..." />
  </div>
</header>
<div class="grid" id="grid"></div>
<script>
const ITEMS = {data_json};
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));

function render() {{
  const rat = document.getElementById('fRat').value;
  const ori = document.getElementById('fOri').value;
  const lines = document.getElementById('fLines').value;
  const q = document.getElementById('fSearch').value.trim().toLowerCase();

  const filtered = ITEMS.filter(it => {{
    if (rat !== 'all' && String(it.rating) !== rat) return false;
    if (ori !== 'all' && String(it.orient) !== ori) return false;
    if (lines === '2' && it.num_lines !== 2) return false;
    if (lines === '3+' && it.num_lines < 3) return false;
    if (q && !(it.crop_id.toLowerCase().includes(q) || it.raw_paddle.toLowerCase().includes(q) || it.pred_l4.toLowerCase().includes(q))) return false;
    return true;
  }});

  document.getElementById('stats').textContent = `Showing ${{filtered.length}} / ${{ITEMS.length}} quarantined multiline crops`;
  document.getElementById('grid').innerHTML = filtered.map(it => `
    <div class="card">
      <div class="card-head">
        <span><b>${{esc(it.crop_id)}}</b></span>
        <span>
          <span class="badge b-ml">${{it.num_lines}} lines</span>
          <span class="badge b-rat">R${{it.rating}}</span>
          <span class="badge b-ori">${{it.orient === 1 ? 'Vert' : 'Horiz'}}</span>
          ${{it.hw ? '<span class="badge b-hw">HW</span>' : ''}}
        </span>
      </div>
      <div class="img-box">${{it.img ? `<img src="${{it.img}}" loading="lazy" />` : '<span>No image</span>'}}</div>
      <div class="preds">
        <div class="pred-row"><span class="lbl">Paddle Raw</span><div class="val val-paddle">${{esc(it.raw_paddle)}}</div></div>
        <div class="pred-row"><span class="lbl">Qwen3-VL</span><div class="val">${{esc(it.pred_qwen3)}}</div></div>
        <div class="pred-row"><span class="lbl">L4_v15</span><div class="val val-l4">${{esc(it.pred_l4)}}</div></div>
      </div>
    </div>
  `).join('');
}}

['fRat','fOri','fLines','fSearch'].forEach(id => document.getElementById(id).addEventListener('input', render));
render();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"[MULTILINE INSPECTOR] Built {len(items)} crops -> {OUT_HTML} ({OUT_HTML.stat().st_size/1024/1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
