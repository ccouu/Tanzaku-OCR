#!/usr/bin/env python3
"""Build a self-contained HTML visual diff inspector comparing:
  OLD: checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt
  NEW: outputs/detection/db_mnv4_medium_960_douter4_all169_x3_20261211/best_val_f1.pt

Highlights specifically:
  1. UNMERGED / SPLIT packed lines (1 OLD box -> 2+ NEW boxes)
  2. NEWLY RECALLED boxes (missed by OLD, detected by NEW; tagged TP vs extra)
  3. DROPPED / MERGED boxes (in OLD, gone in NEW; tagged FP dropped vs FN regression)
on frozen HW1_TEST (21 gold pages) + top-diff R5_TEST pages, with zoomed-in diff cards
and side-by-side full-page overlays.
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import Polygon
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.train_db_mobilenetv3_r5 import load_r5_dataset, merge_gold_annotations  # noqa: E402
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet  # noqa: E402

OLD_CKPT = ROOT / "checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt"
NEW_CKPT = ROOT / "outputs/detection/db_mnv4_medium_960_douter4_all169_x3_20261211/best_val_f1.pt"
HW1_GOLD_JSON = ROOT / "reviews/det_gold_hw100_clean.json"
OUT_HTML = ROOT / "outputs/recognition/evaluation/ad_hoc/det_douter4_vs_all86_diff_inspector.html"


def to_poly(pts: list) -> Polygon | None:
    if not pts or len(pts) < 3:
        return None
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return None if (p.is_empty or p.area < 4.0) else p
    except Exception:
        return None


def poly_iou(a: Polygon | None, b: Polygon | None) -> float:
    if a is None or b is None:
        return 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    return float(inter / max(1e-6, a.area + b.area - inter))


def poly_cover(child: Polygon | None, parent: Polygon | None) -> float:
    if child is None or parent is None:
        return 0.0
    return float(child.intersection(parent).area / max(1e-6, child.area))


def run_model_on_pages(ckpt: Path, pages: list[dict[str, Any]], device: torch.device) -> dict[str, list[dict[str, Any]]]:
    model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(device).eval()
    sd = torch.load(str(ckpt), map_location=device, weights_only=False)["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    out: dict[str, list[dict[str, Any]]] = {}
    with torch.inference_mode():
        for rec in pages:
            with Image.open(rec["image_abs"]) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            H, W = rgb.shape[:2]
            scale = 960.0 / float(max(H, W))
            nw, nh = int(round(W * scale)), int(round(H * scale))
            canvas = np.full((960, 960, 3), 128, dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(((canvas.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))[None].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                prob = model(x)["prob"][0].float().cpu().numpy()
            out[rec["page_id"]] = decode_2ch_dbnet(
                prob, src_w=W, src_h=H, new_w=nw, new_h=nh,
                thresh=0.3, box_thresh=0.45, unclip_cross=2.1, unclip_along=1.1,
            )
    return out


def b64_jpeg(arr_rgb: np.ndarray, quality: int = 86, max_side: int | None = None) -> str:
    im = Image.fromarray(arr_rgb)
    if max_side and max(im.size) > max_side:
        s = max_side / float(max(im.size))
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def draw_poly(img: np.ndarray, pts: list, color: tuple[int, int, int], thickness: int = 2, alpha: float = 0.0) -> None:
    ip = np.rint(np.asarray(pts, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
    if alpha > 0:
        ov = img.copy()
        cv2.fillPoly(ov, [ip], color)
        cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0, img)
    cv2.polylines(img, [ip], True, color, thickness, lineType=cv2.LINE_AA)


def crop_roi(rgb: np.ndarray, polys_list: list[list], pad: int = 40) -> tuple[np.ndarray, tuple[int, int]]:
    H, W = rgb.shape[:2]
    xs = [p[0] for pts in polys_list for p in pts]
    ys = [p[1] for pts in polys_list for p in pts]
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(W, int(max(xs)) + pad)
    y1 = min(H, int(max(ys)) + pad)
    return rgb[y0:y1, x0:x1].copy(), (x0, y0)


def shift_pts(pts: list, x0: int, y0: int) -> list:
    return [[p[0] - x0, p[1] - y0] for p in pts]


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = load_r5_dataset(allowed_ratings={"5"})
    _, _, te, _, gte = merge_gold_annotations(tr, va, te, HW1_GOLD_JSON, gold_oversample=3, gold_test_count=20, gold_val_count=6)

    # Evaluate all 21 HW1_TEST gold pages + first 45 R5_TEST pages
    eval_pages = [({**r, "_split": "HW1_TEST"}) for r in gte] + [({**r, "_split": "R5_TEST"}) for r in te[:45]]
    print(f"Running OLD vs NEW on {len(eval_pages)} unseen test pages ({len(gte)} HW1_TEST + 45 R5_TEST)...", flush=True)

    old_preds = run_model_on_pages(OLD_CKPT, eval_pages, device)
    new_preds = run_model_on_pages(NEW_CKPT, eval_pages, device)

    split_cards: list[dict[str, Any]] = []
    recalled_cards: list[dict[str, Any]] = []
    dropped_cards: list[dict[str, Any]] = []
    page_diffs: list[dict[str, Any]] = []

    tot_splits = tot_new_tp = tot_new_extra = tot_fp_dropped = tot_fn_reg = 0

    for rec in eval_pages:
        pid = rec["page_id"]
        split = rec["_split"]
        with Image.open(rec["image_abs"]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))

        gt_polys = [to_poly(b["points"]) for b in rec.get("polygons", []) if not b.get("ignore")]
        ob = old_preds[pid]
        nb = new_preds[pid]
        op = [to_poly(b["polygon"]) for b in ob]
        np_ = [to_poly(b["polygon"]) for b in nb]

        def matches_gt(p: Polygon | None) -> bool:
            return any(poly_iou(p, g) >= 0.45 for g in gt_polys)

        # 1. Detect UNMERGED / SPLIT packed lines: 1 OLD box covered by 2+ NEW boxes (each >= 0.45 inside OLD, IoU < 0.75)
        split_old_idxs: set[int] = set()
        split_new_idxs: set[int] = set()
        for oi, opoly in enumerate(op):
            if opoly is None:
                continue
            children = [
                ni for ni, npoly in enumerate(np_)
                if npoly is not None and poly_cover(npoly, opoly) >= 0.45 and poly_iou(npoly, opoly) < 0.78
            ]
            if len(children) >= 2:
                split_old_idxs.add(oi)
                split_new_idxs.update(children)
                tot_splits += 1
                if len(split_cards) < 32:
                    all_pts = [ob[oi]["polygon"]] + [nb[ni]["polygon"] for ni in children]
                    patch_old, (x0, y0) = crop_roi(rgb, all_pts, pad=36)
                    patch_new = patch_old.copy()
                    draw_poly(patch_old, shift_pts(ob[oi]["polygon"], x0, y0), (255, 60, 60), 3, 0.14)
                    for ni in children:
                        draw_poly(patch_new, shift_pts(nb[ni]["polygon"], x0, y0), (40, 230, 90), 3, 0.14)
                    gt_hits = sum(1 for ni in children if matches_gt(np_[ni]))
                    split_cards.append({
                        "pid": pid, "split": split,
                        "desc": f"1 OLD packed box -> {len(children)} NEW boxes ({gt_hits}/{len(children)} GT TP)",
                        "old_img": b64_jpeg(patch_old, max_side=420),
                        "new_img": b64_jpeg(patch_new, max_side=420),
                    })

        # 2. Newly recalled NEW boxes (not matched by any OLD box with IoU >= 0.40 and not part of a split)
        new_only_idxs: set[int] = set()
        for ni, npoly in enumerate(np_):
            if ni in split_new_idxs or npoly is None:
                continue
            best_iou = max((poly_iou(npoly, opoly) for opoly in op), default=0.0)
            if best_iou < 0.40:
                new_only_idxs.add(ni)
                is_tp = matches_gt(npoly)
                if is_tp:
                    tot_new_tp += 1
                else:
                    tot_new_extra += 1
                if (is_tp and len(recalled_cards) < 36) or (split == "HW1_TEST" and len(recalled_cards) < 42):
                    patch, (x0, y0) = crop_roi(rgb, [nb[ni]["polygon"]], pad=55)
                    # Draw nearby OLD boxes faintly in blue for context
                    for opoly, ob_i in zip(op, ob):
                        if opoly is not None and opoly.distance(npoly) < 45:
                            draw_poly(patch, shift_pts(ob_i["polygon"], x0, y0), (90, 160, 255), 2, 0.0)
                    col = (40, 230, 90) if is_tp else (255, 210, 50)
                    draw_poly(patch, shift_pts(nb[ni]["polygon"], x0, y0), col, 3, 0.16)
                    recalled_cards.append({
                        "pid": pid, "split": split, "is_tp": is_tp,
                        "desc": f"{'GT TP RECOVERED' if is_tp else 'NEW EXTRA BOX'} (score={nb[ni].get('score',0):.2f}, ori={'V' if nb[ni].get('orientation_flag') else 'H'})",
                        "img": b64_jpeg(patch, max_side=420),
                    })

        # 3. Dropped OLD boxes (not matched by any NEW box with IoU >= 0.40 and not part of a split)
        old_only_idxs: set[int] = set()
        for oi, opoly in enumerate(op):
            if oi in split_old_idxs or opoly is None:
                continue
            best_iou = max((poly_iou(opoly, npoly) for npoly in np_), default=0.0)
            if best_iou < 0.40:
                old_only_idxs.add(oi)
                was_tp = matches_gt(opoly)
                if was_tp:
                    tot_fn_reg += 1
                else:
                    tot_fp_dropped += 1
                if len(dropped_cards) < 28:
                    patch, (x0, y0) = crop_roi(rgb, [ob[oi]["polygon"]], pad=55)
                    col = (255, 70, 70) if was_tp else (180, 120, 255)
                    draw_poly(patch, shift_pts(ob[oi]["polygon"], x0, y0), col, 3, 0.16)
                    dropped_cards.append({
                        "pid": pid, "split": split, "was_tp": was_tp,
                        "desc": f"{'FN REGRESSION' if was_tp else 'FP NOISE DROPPED'} (score={ob[oi].get('score',0):.2f})",
                        "img": b64_jpeg(patch, max_side=420),
                    })

        n_changes = len(split_old_idxs) + len(new_only_idxs) + len(old_only_idxs)
        if n_changes > 0:
            ov = rgb.copy()
            # Faint gray for unchanged NEW boxes
            for ni, b in enumerate(nb):
                if ni not in split_new_idxs and ni not in new_only_idxs:
                    draw_poly(ov, b["polygon"], (155, 155, 155), 1, 0.0)
            # Red dashed-feel for OLD dropped / pre-split boxes
            for oi in (split_old_idxs | old_only_idxs):
                draw_poly(ov, ob[oi]["polygon"], (255, 65, 65), 3, 0.10)
            # Green for NEW split / recalled boxes
            for ni in (split_new_idxs | new_only_idxs):
                draw_poly(ov, nb[ni]["polygon"], (30, 235, 95), 3, 0.14)
            page_diffs.append({
                "pid": pid, "split": split, "n_changes": n_changes,
                "splits": len(split_old_idxs), "new_only": len(new_only_idxs), "old_only": len(old_only_idxs),
                "img": b64_jpeg(ov, max_side=900, quality=84),
            })

    page_diffs.sort(key=lambda x: (x["split"] != "HW1_TEST", -x["splits"], -x["n_changes"]))
    recalled_cards.sort(key=lambda x: (not x["is_tp"], x["split"] != "HW1_TEST"))
    dropped_cards.sort(key=lambda x: (not x["was_tp"], x["split"] != "HW1_TEST"))

    def esc(s: str) -> str:
        return html.escape(str(s))

    html_parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<title>DBNet Diff Inspector: D_outer=4px All-169 vs All-86</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #11141a; color: #e8edf5; margin: 18px; }}
h1, h2 {{ margin: 8px 0; }}
.kpi {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0 18px; }}
.box {{ background: #1b2230; border: 1px solid #2d384c; border-radius: 8px; padding: 10px 14px; }}
.box b {{ font-size: 20px; display: block; }}
.green {{ color: #4ade80; }} .red {{ color: #f87171; }} .yellow {{ color: #facc15; }} .purple {{ color: #c084fc; }}
.tabs {{ display: flex; gap: 8px; margin-bottom: 14px; position: sticky; top: 0; background: #11141a; padding: 8px 0; z-index: 10; }}
.tab {{ padding: 8px 14px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; cursor: pointer; font-weight: 600; }}
.tab.active {{ background: #2563eb; border-color: #60a5fa; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }}
.card {{ background: #19202c; border: 1px solid #2b3648; border-radius: 8px; padding: 10px; }}
.meta {{ font-size: 12px; color: #94a3b8; margin-bottom: 6px; }}
.pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
.pair img, .card > img {{ width: 100%; border-radius: 4px; background: #000; object-fit: contain; max-height: 320px; }}
.fullpage img {{ width: 100%; max-height: 760px; object-fit: contain; background: #000; border-radius: 4px; }}
.hidden {{ display: none; }}
</style></head><body>
<h1>DBNet Visual Diff Inspector — NEW (D_outer=4px + All 169 Gold) vs OLD (All-86)</h1>
<div class="meta">Evaluated on {len(eval_pages)} unseen test pages ({len(gte)} HW1_TEST + 45 R5_TEST). Legend on full pages: <span class="green">GREEN = NEW split/recalled box</span> | <span class="red">RED = OLD packed/dropped box</span> | Gray = unchanged.</div>
<div class="kpi">
  <div class="box"><b class="green">{tot_splits}</b>Packed Lines Split / Unmerged (1 OLD &rarr; 2+ NEW)</div>
  <div class="box"><b class="green">{tot_new_tp}</b>Missing GT Boxes Recovered (TP)</div>
  <div class="box"><b class="yellow">{tot_new_extra}</b>New Extra Boxes (unmatched to GT)</div>
  <div class="box"><b class="purple">{tot_fp_dropped}</b>OLD False Positives Dropped</div>
  <div class="box"><b class="red">{tot_fn_reg}</b>OLD GT TP Dropped (Regression)</div>
</div>
<div class="tabs">
  <button class="tab active" onclick="showTab('splits', this)">1. Packed Lines Split ({len(split_cards)})</button>
  <button class="tab" onclick="showTab('recalled', this)">2. Newly Detected / Missing Parts ({len(recalled_cards)})</button>
  <button class="tab" onclick="showTab('dropped', this)">3. Dropped OLD Boxes ({len(dropped_cards)})</button>
  <button class="tab" onclick="showTab('pages', this)">4. Full-Page Diff Overlays ({min(24, len(page_diffs))})</button>
</div>
"""]

    # Tab 1: Splits
    html_parts.append('<div id="tab-splits" class="grid">')
    for c in split_cards:
        html_parts.append(f'<div class="card"><div class="meta"><b>[{esc(c["split"])}] {esc(c["pid"])}</b><br><span class="green">{esc(c["desc"])}</span></div>'
                          f'<div class="pair"><div><div class="meta red">OLD (packed)</div><img src="{c["old_img"]}"></div>'
                          f'<div><div class="meta green">NEW (split)</div><img src="{c["new_img"]}"></div></div></div>')
    html_parts.append('</div>')

    # Tab 2: Recalled
    html_parts.append('<div id="tab-recalled" class="grid hidden">')
    for c in recalled_cards:
        cls = "green" if c["is_tp"] else "yellow"
        html_parts.append(f'<div class="card"><div class="meta"><b>[{esc(c["split"])}] {esc(c["pid"])}</b><br><span class="{cls}">{esc(c["desc"])}</span> (blue = nearby OLD boxes)</div>'
                          f'<img src="{c["img"]}"></div>')
    html_parts.append('</div>')

    # Tab 3: Dropped
    html_parts.append('<div id="tab-dropped" class="grid hidden">')
    for c in dropped_cards:
        cls = "red" if c["was_tp"] else "purple"
        html_parts.append(f'<div class="card"><div class="meta"><b>[{esc(c["split"])}] {esc(c["pid"])}</b><br><span class="{cls}">{esc(c["desc"])}</span></div>'
                          f'<img src="{c["img"]}"></div>')
    html_parts.append('</div>')

    # Tab 4: Full pages
    html_parts.append('<div id="tab-pages" class="grid hidden" style="grid-template-columns: repeat(auto-fill, minmax(560px, 1fr));">')
    for p in page_diffs[:24]:
        html_parts.append(f'<div class="card fullpage"><div class="meta"><b>[{esc(p["split"])}] {esc(p["pid"])}</b> — '
                          f'<span class="green">splits={p["splits"]}, new_only={p["new_only"]}</span>, <span class="red">old_only={p["old_only"]}</span></div>'
                          f'<img src="{p["img"]}"></div>')
    html_parts.append('</div>')

    html_parts.append("""<script>
function showTab(name, btn) {
  for (const id of ['splits','recalled','dropped','pages']) {
    document.getElementById('tab-' + id).classList.toggle('hidden', id !== name);
  }
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}
</script></body></html>""")

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[DONE] Wrote {OUT_HTML} ({OUT_HTML.stat().st_size/1024:.1f} KB) | splits={tot_splits}, new_tp={tot_new_tp}, new_extra={tot_new_extra}, fp_dropped={tot_fp_dropped}, fn_reg={tot_fn_reg}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
