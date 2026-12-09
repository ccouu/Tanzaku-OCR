#!/usr/bin/env python3
"""Build a standalone HTML inspection page for a random 100-crop sample of Batch 8 gemini-3.8-flash OK labels."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import random
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
POOL_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/r35_final_ctc_training_pool.jsonl"
OUT_HTML = ROOT / "outputs/recognition/inspection/retty_batch8_gemini38_ok_sample100_20261206/index.html"


def img_to_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    rows: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in POOL_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    gem_ok = [r for r in rows if r.get("label_source") == "vlm_gemini38_ok"]
    rng = random.Random(20261206)
    sample = rng.sample(gem_ok, min(100, len(gem_ok)))

    items = []
    for idx, r in enumerate(sample, 1):
        p = Path(r.get("disp_abs") or r.get("ctc_abs") or "")
        items.append(
            {
                "idx": idx,
                "crop_id": str(r.get("crop_id") or ""),
                "rating": int(r.get("menu_rating") or 0),
                "orient": int(r.get("orientation_flag") or 0),
                "hw": bool(r.get("menu_heavily_handwritten", False)),
                "gem_text": str(r.get("final_text") or ""),
                "pred_l4": str(r.get("pred_l4_v15") or ""),
                "pred_qwen3": str(r.get("pred_qwen3vl") or ""),
                "pred_paddle": str(r.get("pred_paddleocr_vl") or ""),
                "img": img_to_data_uri(p),
            }
        )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Batch 8 Gemini-3.8-Flash OK — Random 100 Sample</title>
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
  .b-ok {{ background: #14532d; color: #86efac; }}
  .b-rat {{ background: #1e3a5f; color: #93c5fd; }}
  .b-ori {{ background: #312e81; color: #c7d2fe; }}
  .b-hw {{ background: #78350f; color: #fde68a; }}
  .img-box {{ background: #090b0f; padding: 10px; display: flex; align-items: center; justify-content: center; min-height: 84px; max-height: 220px; overflow: hidden; }}
  .img-box img {{ max-width: 100%; max-height: 200px; object-fit: contain; border-radius: 4px; }}
  .preds {{ padding: 10px 12px; font-size: 13px; display: flex; flex-direction: column; gap: 5px; }}
  .pred-row {{ display: flex; gap: 8px; align-items: flex-start; }}
  .lbl {{ min-width: 78px; color: #94a3b8; font-size: 11px; font-weight: 700; text-transform: uppercase; padding-top: 3px; }}
  .val {{ flex: 1; white-space: pre-wrap; word-break: break-word; font-family: "Yu Gothic UI", "Meiryo", sans-serif; background: #11151d; padding: 4px 8px; border-radius: 5px; border: 1px solid #252e3d; }}
  .val-gem {{ border-color: #16a34a; background: #0d261a; color: #bbf7d0; font-size: 15px; font-weight: 700; }}
  .val-sub {{ color: #94a3b8; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Batch 8 Gemini-3.8-Flash OK — Random 100 Sample (from {len(gem_ok):,} OK crops)</h1>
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
    <select id="fHw">
      <option value="all">Printed + HW</option>
      <option value="false">Printed Only</option>
      <option value="true">Handwritten Only</option>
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
  const hw = document.getElementById('fHw').value;
  const q = document.getElementById('fSearch').value.trim().toLowerCase();

  const filtered = ITEMS.filter(it => {{
    if (rat !== 'all' && String(it.rating) !== rat) return false;
    if (ori !== 'all' && String(it.orient) !== ori) return false;
    if (hw !== 'all' && String(it.hw) !== hw) return false;
    if (q && !(it.crop_id.toLowerCase().includes(q) || it.gem_text.toLowerCase().includes(q) || it.pred_l4.toLowerCase().includes(q))) return false;
    return true;
  }});

  document.getElementById('stats').textContent = `Showing ${{filtered.length}} / ${{ITEMS.length}} random Gemini-3.8-flash OK crops`;
  document.getElementById('grid').innerHTML = filtered.map(it => `
    <div class="card">
      <div class="card-head">
        <span><b>#${{it.idx}}</b> ${{esc(it.crop_id)}}</span>
        <span>
          <span class="badge b-ok">OK</span>
          <span class="badge b-rat">R${{it.rating}}</span>
          <span class="badge b-ori">${{it.orient === 1 ? 'Vert' : 'Horiz'}}</span>
          ${{it.hw ? '<span class="badge b-hw">HW</span>' : ''}}
        </span>
      </div>
      <div class="img-box">${{it.img ? `<img src="${{it.img}}" loading="lazy" />` : '<span>No image</span>'}}</div>
      <div class="preds">
        <div class="pred-row"><span class="lbl">Gemini 3.8</span><div class="val val-gem">${{esc(it.gem_text)}}</div></div>
        <div class="pred-row"><span class="lbl">L4_v15</span><div class="val val-sub">${{esc(it.pred_l4)}}</div></div>
        <div class="pred-row"><span class="lbl">Qwen3-4B</span><div class="val val-sub">${{esc(it.pred_qwen3)}}</div></div>
        <div class="pred-row"><span class="lbl">Paddle-VL</span><div class="val val-sub">${{esc(it.pred_paddle)}}</div></div>
      </div>
    </div>
  `).join('');
}}

['fRat','fOri','fHw','fSearch'].forEach(id => document.getElementById(id).addEventListener('input', render));
render();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"[GEM38 OK INSPECTOR] Built {len(items)} / {len(gem_ok)} -> {OUT_HTML} ({OUT_HTML.stat().st_size/1024/1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
