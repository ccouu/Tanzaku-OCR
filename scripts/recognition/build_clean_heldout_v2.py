"""Build Clean Held-Out Benchmark v2 (straight-OBB re-rectified + single-line >=18 px/ch).

Keeps all original frozen 2026-11-27..11-30 held-out manifests untouched.
Outputs to: data/processed/recognition/clean_heldout_v2_20261201/
  - fixed_straight_obb_crops/*.png  (re-extracted from source_image + raw_polygon for any non-straight_obb_preserved crop)
  - clean_heldout_v2.jsonl          (clean single-line held-out crops across all 8 VAL/TEST splits)
  - dropped_packed_multiline.jsonl  (dropped <18 px/ch packed multi-line detector boxes for auditability)
  - audit.json                      (full counts per split, OBB fixes, drops, rating x hw breakdown)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(r"D:\profolio\japanese_translation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.recognition.experiments.l2_v13_oov76_a4b2_20261130.eval_l2_v13 import (
    BATCH6_MANIFESTS,
    LABELS_2259,
    LABELS_BATCH6,
    PRIOR_MANIFESTS,
)


def _extract_upright_display_crop_pil(src_im: Image.Image, pts: np.ndarray, pad_frac: float = 0.10) -> Image.Image:
    """Pure numpy+PIL minimum-area oriented bounding box rectification (zero cv2 dependency)."""
    w_img, h_img = src_im.size
    pts_f = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    # Find minimum-area enclosing rectangle via convex hull / edge angles (or PCA fallback)
    mean = pts_f.mean(axis=0)
    centered = pts_f - mean
    cov = np.cov(centered.T) if len(pts_f) >= 2 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Principal axis u (major), v (minor)
    u = eigvecs[:, 1]
    v = eigvecs[:, 0]
    proj_u = centered @ u
    proj_v = centered @ v
    u0, u1 = float(proj_u.min()), float(proj_u.max())
    v0, v1 = float(proj_v.min()), float(proj_v.max())
    span_u = max(1.0, u1 - u0)
    span_v = max(1.0, v1 - v0)
    pad = max(3.0, min(span_u, span_v) * pad_frac)
    u0, u1 = u0 - pad, u1 + pad
    v0, v1 = v0 - pad, v1 + pad
    corners = np.array([
        mean + u0 * u + v0 * v,
        mean + u1 * u + v0 * v,
        mean + u1 * u + v1 * v,
        mean + u0 * u + v1 * v,
    ], dtype=np.float64)
    corners[:, 0] = np.clip(corners[:, 0], 0.0, float(w_img - 1))
    corners[:, 1] = np.clip(corners[:, 1], 0.0, float(h_img - 1))
    # Order corners strictly: TL, TR, BR, BL (in image coordinates)
    s = corners.sum(axis=1)
    d = corners[:, 0] - corners[:, 1]
    tl = corners[int(np.argmin(s))]
    br = corners[int(np.argmax(s))]
    tr = corners[int(np.argmax(d))]
    bl = corners[int(np.argmin(d))]
    w_est = max(8, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    h_est = max(8, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    # PIL QUAD takes (x0,y0, x1,y1, x2,y2, x3,y3) = (TL, BL, BR, TR)
    quad = (float(tl[0]), float(tl[1]), float(bl[0]), float(bl[1]), float(br[0]), float(br[1]), float(tr[0]), float(tr[1]))
    return src_im.transform((w_est, h_est), Image.Transform.QUAD, quad, resample=Image.Resampling.BICUBIC)

OUT_DIR = ROOT / "data/processed/recognition/clean_heldout_v2_20261201"
FIXED_CROPS_DIR = OUT_DIR / "fixed_straight_obb_crops"
MIN_EFF_PX_PER_CHAR = 18.0


def eff_px_per_char(text: str, width: int) -> float:
    eff_chars = sum(0.55 if ord(c) < 128 else 1.0 for c in text)
    return float(width) / max(1.0, eff_chars)


def resolve_source_image(src_rel: str) -> Path | None:
    p = Path(src_rel)
    if p.is_file():
        return p
    cand = ROOT / src_rel
    if cand.is_file():
        return cand
    return None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIXED_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    label_by_pid: dict[str, dict[str, Any]] = {}
    for lp in (LABELS_2259, LABELS_BATCH6):
        for rec in json.loads(lp.read_text(encoding="utf-8")).get("labels", {}).values():
            label_by_pid[rec["page_id"]] = rec

    # Index crops_manifest.jsonl metadata for each cohort directory
    meta_by_dir: dict[Path, dict[str, dict[str, Any]]] = {}
    for _, mp in PRIOR_MANIFESTS + BATCH6_MANIFESTS:
        d = mp.parent
        if d in meta_by_dir:
            continue
        cm = d / "crops_manifest.jsonl"
        idx: dict[str, dict[str, Any]] = {}
        if cm.is_file():
            with cm.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    idx[str(r.get("crop_id") or "")] = r
        meta_by_dir[d] = idx

    src_cache: dict[Path, Image.Image] = {}
    clean_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    obb_fixed_count = 0
    obb_fix_failed = 0
    total_in = 0
    split_counts: Counter[str] = Counter()
    obb_fixed_by_split: Counter[str] = Counter()
    dropped_by_split: Counter[str] = Counter()

    for sname, mp in PRIOR_MANIFESTS + BATCH6_MANIFESTS:
        meta_idx = meta_by_dir.get(mp.parent, {})
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            total_in += 1
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            text = str(r.get("text") or r.get("canonical_text") or r.get("original_text") or "").strip()
            ori = int(r.get("orientation_flag", 0))
            img_abs = Path(str(r.get("image_abs") or r.get("image_rel") or ""))
            if not img_abs.is_file():
                cand = mp.parent / img_abs
                if cand.is_file():
                    img_abs = cand
            if not img_abs.is_file():
                continue

            pid = str(r.get("source_menu") or r.get("parent_id") or r.get("source_page_id") or cid.split("__")[0])
            lrec = label_by_pid.get(pid, {})
            rating = str(lrec.get("label") or r.get("manual_rating") or "")
            is_hw = bool(lrec.get("heavily_handwritten", False))

            # Check if legacy non-straight OBB warp was used
            m = meta_idx.get(cid, {})
            rect_method = str(m.get("rectify_method") or "straight_obb_preserved")
            was_obb_fixed = False
            final_img_path = img_abs

            if rect_method == "paired_boundary_arc_length" and m.get("raw_polygon") and m.get("source_image"):
                src_p = resolve_source_image(str(m["source_image"]))
                if src_p is not None:
                    if src_p not in src_cache:
                        if len(src_cache) > 64:
                            src_cache.clear()
                        with Image.open(src_p) as sim:
                            src_cache[src_p] = sim.convert("RGB")
                    pts = np.asarray(m["raw_polygon"], dtype=np.float32)
                    disp = _extract_upright_display_crop_pil(src_cache[src_p], pts, pad_frac=0.10)
                    ctc_im = disp.transpose(Image.Transpose.ROTATE_90) if ori == 1 else disp
                    nw = max(8, int(round(ctc_im.width * 64.0 / max(1, ctc_im.height))))
                    ctc_im = ctc_im.resize((nw, 64), Image.Resampling.BICUBIC)
                    fixed_p = (FIXED_CROPS_DIR / f"{sname}__{cid}.png").resolve()
                    ctc_im.save(fixed_p, format="PNG", compress_level=1)
                    final_img_path = fixed_p
                    was_obb_fixed = True
                    obb_fixed_count += 1
                    obb_fixed_by_split[sname] += 1
                else:
                    obb_fix_failed += 1

            with Image.open(final_img_path) as cim:
                w_px, h_px = cim.size
                if h_px != 64:
                    w_px = max(8, int(round(w_px * 64.0 / max(1, h_px))))

            pxc = eff_px_per_char(text, w_px)
            rec_out = {
                "split": sname,
                "crop_id": cid,
                "source_menu": pid,
                "image_abs": str(final_img_path.resolve()),
                "text": text,
                "orientation_flag": ori,
                "width": int(w_px),
                "eff_px_per_char": round(pxc, 2),
                "rating": rating,
                "is_hw": is_hw,
                "orig_rectify_method": rect_method,
                "was_obb_fixed": was_obb_fixed,
            }
            if pxc < MIN_EFF_PX_PER_CHAR:
                dropped_rows.append(rec_out)
                dropped_by_split[sname] += 1
            else:
                clean_rows.append(rec_out)
                split_counts[sname] += 1

    clean_p = OUT_DIR / "clean_heldout_v2.jsonl"
    with clean_p.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    drop_p = OUT_DIR / "dropped_packed_multiline.jsonl"
    with drop_p.open("w", encoding="utf-8") as f:
        for r in dropped_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "total_input_crops": total_in,
        "clean_v2_crops": len(clean_rows),
        "dropped_packed_multiline_crops": len(dropped_rows),
        "dropped_pct": round(100.0 * len(dropped_rows) / max(1, total_in), 2),
        "obb_re_rectified_crops": obb_fixed_count,
        "obb_fix_failed": obb_fix_failed,
        "min_eff_px_per_char": MIN_EFF_PX_PER_CHAR,
        "clean_by_split": dict(split_counts),
        "obb_fixed_by_split": dict(obb_fixed_by_split),
        "dropped_by_split": dict(dropped_by_split),
        "r5_standard_clean_count": sum(1 for r in clean_rows if r["rating"] == "5" and not r["is_hw"]),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
