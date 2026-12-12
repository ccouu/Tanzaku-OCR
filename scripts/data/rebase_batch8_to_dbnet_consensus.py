#!/usr/bin/env python3
"""Full DBNet Rebase + 3-Teacher Local Consensus on Batch 8 R3-5 TRAIN pages (zero paid VLM calls).

Stage 1:
  - Runs pinned All-86 MNv4-Med 2-ch DBNet (`checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt`)
    on all Batch 8 R3-5 TRAIN pages (strictly excluding val/test).
  - Extracts rectified H64 CTC crops (neighbor-masked when overlapping) + native display crops.
  - Runs pinned L5_v08 (`checkpoints/l5_v08/epoch_01.pt`, with >512px window stitching).
  - Auto-resolves with 0 VLM tokens:
      * 1a_high_iou_0vlm: 1:1 OK match with IoU >= 0.82 (same H/V)
      * 1a_l5_verified_0vlm: 1:1 OK match with 0.60 <= IoU < 0.82 verified by L5_v08
      * 2a_split_concat_proof_0vlm: 2+ DBNet boxes inside 1 OK PP-OCRv6 box where non-empty L5_v08 concat == y(P)
      * 3a_merge_concat_proof_0vlm: 1 DBNet box containing 2+ OK PP-OCRv6 boxes where L5_v08 == concat(y(P))
  - Routes all remaining boxes (splits, former MULTILINE, margin shifts, merges, brand-new DBNet boxes)
    to `pending_3teacher.jsonl`.

Stage 2:
  - Runs Qwen3-VL-4B-Instruct (4-bit) + PaddleOCR-VL-1.6 sequentially on `pending_3teacher.jsonl`
    (with full JSONL resume; frees VRAM between models).
  - Applies space-insensitive 2+ agreement across (L5_v08, Qwen3-VL-4B, PaddleOCR-VL-1.6).
  - Writes `rebased_auto_accepted.jsonl`, `conflicts_for_vlm.jsonl`, and `rebase_summary.json`.
  - STOPS with zero paid VLM calls for user review & approval.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import Polygon
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.eval_paddleocr_vl_2000 import load_paddleocr_vl, predict_batch as paddle_predict_batch  # noqa: E402
from scripts.data.local_qwen3vl_consensus_labeler import (  # noqa: E402
    canon_text,
    load_qwen3_vl_4bit,
    qwen3_predict_batch,
)
from scripts.data.run_batch8_3model_consensus import run_vlm_cached  # noqa: E402
from scripts.data.run_gold_hw2_3model_consensus import classify_agreement_ws_insensitive, strip_ws  # noqa: E402
from src.data.overlap_mask import warp_pipeline_crop_pair  # noqa: E402
from src.deployment.coreml_export import _canonical_greedy_from_logits, _levenshtein  # noqa: E402
from src.deployment.stage4_v2_export import preprocess_crop_per_crop_std  # noqa: E402
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet  # noqa: E402
from src.recognition.checkpointing import resolve_checkpoint_state  # noqa: E402
from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402
from src.recognition.long_line_inference import owned_tokens, window_ranges  # noqa: E402
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state  # noqa: E402

B8_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
OUT_DIR = ROOT / "data/processed/recognition/batch8_r35_dbnet_rebased_20261211"
DET_CKPT = ROOT / "checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt"
REC_CKPT = ROOT / "checkpoints/l5_v08/epoch_01.pt"
REC_VOCAB = ROOT / "checkpoints/l5_v08/vocab.json"


def norm_ws(s: str) -> str:
    t = normalize_parentheses(normalize_digits(str(s or "").strip())).replace("\uffe5", "\u00a5")
    return re.sub(r"\s+", "", t)


def to_poly(pts: list) -> Polygon | None:
    if not pts or len(pts) < 3:
        return None
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area < 4.0:
            return None
        return p
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--qwen-batch-size", type=int, default=8)
    ap.add_argument("--paddle-batch-size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir.resolve()
    ctc_dir = out_dir / "ctc_crops"
    disp_dir = out_dir / "display_crops"
    ctc_dir.mkdir(parents=True, exist_ok=True)
    disp_dir.mkdir(parents=True, exist_ok=True)

    stage1_done_p = out_dir / "stage1_all_dbnet_crops.jsonl"

    if stage1_done_p.is_file():
        all_rows = [json.loads(ln) for ln in stage1_done_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[STAGE 1] Reusing {len(all_rows)} already-extracted & L5_v08-verified DBNet crops from {stage1_done_p}", flush=True)
    else:
        # 1. Load verified Batch 8 R3-5 TRAIN labels & statuses
        label_by_cid: dict[str, tuple[str, str]] = {}
        train_pages: set[str] = set()
        for ln in (B8_DIR / "final_dataset/batch8_r35_train_ppv6.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            label_by_cid[str(r["crop_id"])] = ("OK", str(r.get("text") or ""))
            train_pages.add(str(r.get("source_menu") or r.get("page_id") or ""))

        vlm_p = B8_DIR / "vlm_r35_pending/labeled_crops.jsonl"
        if vlm_p.is_file():
            for ln in vlm_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                cid = str(r["crop_id"])
                pid = str(r.get("source_menu") or "")
                if pid in train_pages and cid not in label_by_cid:
                    label_by_cid[cid] = (str(r.get("status", "UNKNOWN")), str(r.get("text") or ""))

        pp_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
        img_by_page: dict[str, Path] = {}
        for ln in (B8_DIR / "ppv6_crops/crops_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r["source_menu"])
            if pid not in train_pages:
                continue
            cid = str(r["crop_id"])
            if cid in label_by_cid:
                st, txt = label_by_cid[cid]
                pp_by_page[pid].append(
                    {
                        "crop_id": cid,
                        "status": st,
                        "text": txt,
                        "ori": int(r.get("orientation_flag", 0)),
                        "points": r.get("raw_polygon") or r.get("obb_polygon"),
                    }
                )
            if pid not in img_by_page:
                ip = (ROOT / str(r["source_image"])).resolve()
                if ip.is_file():
                    img_by_page[pid] = ip

        pages = sorted(p for p in train_pages if p in img_by_page)
        print(f"[STAGE 1] Running All-86 DBNet + L5_v08 across {len(pages)} Batch 8 R3-5 TRAIN pages...", flush=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        det = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(device)
        det.load_state_dict(torch.load(str(DET_CKPT), map_location=device, weights_only=False)["model_state_dict"], strict=True)
        det.eval()

        chars = json.loads(REC_VOCAB.read_text(encoding="utf-8"))["characters"]
        c2i = {c: i + 1 for i, c in enumerate(chars)}
        i2c = {v: k for k, v in c2i.items()}
        sd, _, _, _ = resolve_checkpoint_state(REC_CKPT, arm_key="ema")
        rec = MenuRecognizer(len(chars) + 1, use_bilstm=True, **ARCH_SPECS["l5_mnv4m_h4_conformer2"])
        load_recognizer_state(rec, sd)
        rec.to(device).eval()

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        all_rows = []
        tmp_stage1 = out_dir / "stage1_all_dbnet_crops.jsonl.tmp"
        with tmp_stage1.open("w", encoding="utf-8") as fout:
            for pi, pid in enumerate(pages, 1):
                with Image.open(img_by_page[pid]) as raw_im:
                    img_pil = ImageOps.exif_transpose(raw_im).convert("RGB")
                rgb = np.asarray(img_pil)
                H, W = rgb.shape[:2]
                scale = 960.0 / float(max(H, W))
                nw, nh = int(round(W * scale)), int(round(H * scale))
                canvas = np.full((960, 960, 3), 128, dtype=np.uint8)
                canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                x = torch.from_numpy(((canvas.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))[None].to(device)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    prob_2hw = det(x)["prob"][0].float().cpu().numpy()

                db_boxes = decode_2ch_dbnet(
                    prob_2hw, src_w=W, src_h=H, new_w=nw, new_h=nh,
                    thresh=0.3, box_thresh=0.45, unclip_cross=2.1, unclip_along=1.1,
                )
                if not db_boxes:
                    continue

                all_db_polys = [b.get("polygon") or b.get("points") for b in db_boxes]
                win_jobs: list[tuple[int, int, torch.Tensor, int, int]] = []
                item_ranges: list[list[tuple[int, int]]] = []
                crop_meta_list: list[dict[str, Any]] = []

                for di, b in enumerate(db_boxes):
                    pts = all_db_polys[di]
                    ori = int(b.get("orientation_flag", 0))
                    cid = f"{pid}__db{di:03d}"
                    neighbors = [p for j, p in enumerate(all_db_polys) if j != di]
                    ctc_im, ctc_m, meta = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=64, rotate_vertical=True)
                    disp_im, _, _ = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=None, rotate_vertical=False)
                    use_im = ctc_m if meta.get("was_masked") else ctc_im
                    ctc_p = ctc_dir / f"{cid}.png"
                    disp_p = disp_dir / f"{cid}.png"
                    use_im.save(ctc_p)
                    disp_im.save(disp_p)
                    crop_meta_list.append(
                        {
                            "crop_id": cid,
                            "page_id": pid,
                            "source_menu": pid,
                            "image_abs": str(img_by_page[pid]),
                            "orientation_flag": ori,
                            "is_vertical": bool(ori == 1),
                            "polygon": pts,
                            "ctc_crop": f"ctc_crops/{cid}.png",
                            "display_crop": f"display_crops/{cid}.png",
                            "ctc_abs": str(ctc_p.resolve()),
                            "disp_abs": str(disp_p.resolve()),
                            "was_neighbor_masked": bool(meta.get("was_masked")),
                        }
                    )
                    w_c = use_im.width
                    rngs = window_ranges(w_c, max_width=512, overlap=100) if w_c > 512 else [(0, w_c)]
                    item_ranges.append(rngs)
                    for wi, (lf, rt) in enumerate(rngs):
                        crop = use_im if (lf == 0 and rt == w_c and w_c <= 512) else use_im.crop((lf, 0, rt, 64))
                        vw = max(1, min(rt - lf, 512))
                        t_rgb, _ = preprocess_crop_per_crop_std(crop, bucket_width=512, valid_width=vw)
                        win_jobs.append((di, wi, t_rgb[0], ori, max(1, (vw + 3) // 4)))

                item_paths: list[list[list[int]]] = [[[] for _ in r] for r in item_ranges]
                db_preds = [""] * len(db_boxes)
                with torch.inference_mode():
                    for s in range(0, len(win_jobs), 64):
                        ch = win_jobs[s : s + 64]
                        xs = torch.stack([g[2] for g in ch], dim=0).to(device)
                        oris = torch.tensor([g[3] for g in ch], dtype=torch.int64, device=device)
                        vts = torch.tensor([g[4] for g in ch], dtype=torch.int64, device=device)
                        lg = rec(xs, oris, vts).cpu().numpy()
                        for bi, (di, wi, _, _, vt) in enumerate(ch):
                            if len(item_ranges[di]) == 1:
                                db_preds[di] = canon_text(_canonical_greedy_from_logits(lg[:vt, bi : bi + 1, :], c2i, i2c))
                            else:
                                item_paths[di][wi] = lg[:vt, bi, :].argmax(axis=-1).tolist()
                for di in range(len(db_boxes)):
                    if len(item_ranges[di]) > 1:
                        toks = owned_tokens(item_paths[di], item_ranges[di])
                        db_preds[di] = canon_text("".join(i2c[t] for t in toks if t in i2c))

                # Geometric classification against PP-OCRv6 polygons
                pp_boxes = pp_by_page[pid]
                db_shp = [to_poly(p) for p in all_db_polys]
                pp_shp = [to_poly(b["points"]) for b in pp_boxes]

                d_in_p: dict[int, list[int]] = defaultdict(list)
                p_in_d: dict[int, list[int]] = defaultdict(list)
                best_iou_for_d: list[tuple[float, int]] = [(0.0, -1)] * len(db_boxes)

                for di, dp in enumerate(db_shp):
                    if dp is None:
                        continue
                    b_iou, b_pj = 0.0, -1
                    for pj, pp in enumerate(pp_shp):
                        if pp is None or not dp.intersects(pp):
                            continue
                        inter = dp.intersection(pp).area
                        if inter <= 0.0:
                            continue
                        iou = inter / max(1e-6, dp.area + pp.area - inter)
                        c_dp = inter / max(1e-6, dp.area)
                        c_pd = inter / max(1e-6, pp.area)
                        if iou > b_iou:
                            b_iou, b_pj = iou, pj
                        if c_dp >= 0.55:
                            d_in_p[pj].append(di)
                        if c_pd >= 0.55:
                            p_in_d[di].append(pj)
                    best_iou_for_d[di] = (b_iou, b_pj)

                bucket_of_d = [""] * len(db_boxes)
                auto_txt_of_d = [""] * len(db_boxes)

                # Case 2: Splits
                for pj, d_list in d_in_p.items():
                    if len(d_list) < 2:
                        continue
                    pp_rec = pp_boxes[pj]
                    def _center(di_i: int) -> tuple[float, float]:
                        c = db_shp[di_i].centroid
                        return (c.x, c.y) if pp_rec["ori"] == 0 else (c.y, -c.x)
                    d_sorted = sorted(d_list, key=_center)
                    parent_txt = norm_ws(pp_rec["text"])
                    all_nonempty = all(bool(norm_ws(db_preds[i])) for i in d_sorted)
                    concat_fwd = "".join(norm_ws(db_preds[i]) for i in d_sorted)
                    concat_rev = "".join(norm_ws(db_preds[i]) for i in reversed(d_sorted))
                    if pp_rec["status"] == "OK" and parent_txt and all_nonempty and (concat_fwd == parent_txt or concat_rev == parent_txt):
                        for di in d_sorted:
                            bucket_of_d[di] = "2a_split_concat_proof_0vlm"
                            auto_txt_of_d[di] = db_preds[di]
                    else:
                        for di in d_sorted:
                            bucket_of_d[di] = "2b_split_escalate_consensus"

                # Case 3: Merges
                for di, p_list in p_in_d.items():
                    if bucket_of_d[di] or len(p_list) < 2:
                        continue
                    d_ori = int(db_boxes[di].get("orientation_flag", 0))
                    def _pcenter(pj_i: int) -> tuple[float, float]:
                        c = pp_shp[pj_i].centroid
                        return (c.x, c.y) if d_ori == 0 else (c.y, -c.x)
                    p_sorted = sorted(p_list, key=_pcenter)
                    all_ok = all(pp_boxes[j]["status"] == "OK" for j in p_sorted)
                    d_txt = norm_ws(db_preds[di])
                    c_fwd = "".join(norm_ws(pp_boxes[j]["text"]) for j in p_sorted)
                    c_rev = "".join(norm_ws(pp_boxes[j]["text"]) for j in reversed(p_sorted))
                    if all_ok and d_txt and (d_txt == c_fwd or d_txt == c_rev):
                        bucket_of_d[di] = "3a_merge_concat_proof_0vlm"
                        auto_txt_of_d[di] = db_preds[di]
                    else:
                        bucket_of_d[di] = "3b_merge_escalate_consensus"

                # Case 1 (1:1) & Case 4 (Brand-New)
                for di in range(len(db_boxes)):
                    if bucket_of_d[di]:
                        continue
                    b_iou, b_pj = best_iou_for_d[di]
                    if b_pj >= 0 and b_iou >= 0.60:
                        pp_rec = pp_boxes[b_pj]
                        if pp_rec["status"] != "OK":
                            bucket_of_d[di] = "1c_1to1_non_ok_parent_escalate"
                        elif b_iou >= 0.82 and int(pp_rec["ori"]) == int(db_boxes[di].get("orientation_flag", 0)):
                            bucket_of_d[di] = "1a_1to1_high_iou_0vlm"
                            auto_txt_of_d[di] = pp_rec["text"]
                        else:
                            gt_n = norm_ws(pp_rec["text"])
                            pr_n = norm_ws(db_preds[di])
                            ed = _levenshtein(pr_n, gt_n)
                            cer = ed / max(1, len(gt_n))
                            len_r = len(pr_n) / max(1, len(gt_n))
                            if (cer <= 0.25 and 0.75 <= len_r <= 1.25) or ed <= 1:
                                bucket_of_d[di] = "1a_1to1_l5_verified_0vlm"
                                auto_txt_of_d[di] = pp_rec["text"]
                            else:
                                bucket_of_d[di] = "1b_1to1_margin_shift_escalate"
                    else:
                        bucket_of_d[di] = "4_brand_new_dbnet_box"

                for di, meta_r in enumerate(crop_meta_list):
                    row = {
                        **meta_r,
                        "pred_l5_v08": db_preds[di],
                        "geo_bucket": bucket_of_d[di],
                        "auto_text": auto_txt_of_d[di],
                        "needs_3teacher": not bool(auto_txt_of_d[di]),
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    all_rows.append(row)

                if pi % 100 == 0 or pi == len(pages):
                    print(f"[STAGE 1] {pi}/{len(pages)} pages | crops={len(all_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        tmp_stage1.replace(stage1_done_p)
        del det, rec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Run Qwen3-VL-4B + PaddleOCR-VL-1.6 ONLY on `needs_3teacher == True` crops!
    pending = [r for r in all_rows if r["needs_3teacher"]]
    geo_counts = Counter(r["geo_bucket"] for r in all_rows)
    print(f"[STAGE 2] Total DBNet crops={len(all_rows)} | Zero-VLM geometric/concat={len(all_rows)-len(pending)} | Pending 3-teacher={len(pending)}", flush=True)

    qwen_preds = run_vlm_cached(
        pending,
        out_dir / "preds_qwen3vl.jsonl",
        "Qwen3-VL-4B",
        load_qwen3_vl_4bit,
        qwen3_predict_batch,
        batch_size=args.qwen_batch_size,
    )
    paddle_preds = run_vlm_cached(
        pending,
        out_dir / "preds_paddleocr_vl.jsonl",
        "PaddleOCR-VL-1.6",
        load_paddleocr_vl,
        paddle_predict_batch,
        batch_size=args.paddle_batch_size,
    )

    accepted_rows: list[dict[str, Any]] = []
    conflicts_rows: list[dict[str, Any]] = []
    cons_buckets = Counter()

    for r in all_rows:
        if not r["needs_3teacher"]:
            accepted_rows.append({**r, "final_text": r["auto_text"], "label_origin": r["geo_bucket"]})
            continue
        cid = r["crop_id"]
        p_l5 = r["pred_l5_v08"]
        p_qw = qwen_preds.get(cid, "")
        p_pd = paddle_preds.get(cid, "")
        cb, ctxt = classify_agreement_ws_insensitive(p_l5, p_qw, p_pd)
        cons_buckets[cb] += 1
        row_out = {
            **r,
            "pred_qwen3vl": p_qw,
            "pred_paddleocr_vl": p_pd,
            "consensus_bucket": cb,
            "consensus_text": ctxt,
        }
        if cb != "disagree_all" and strip_ws(ctxt):
            accepted_rows.append({**row_out, "final_text": ctxt, "label_origin": f"3teacher_{cb}"})
        else:
            conflicts_rows.append(row_out)

    acc_p = out_dir / "rebased_auto_accepted.jsonl"
    conf_p = out_dir / "conflicts_for_vlm.jsonl"
    acc_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in accepted_rows) + "\n", encoding="utf-8")
    conf_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in conflicts_rows) + "\n", encoding="utf-8")

    n_tot = max(1, len(all_rows))
    n_h = sum(1 for r in conflicts_rows if not r["is_vertical"])
    n_v = sum(1 for r in conflicts_rows if r["is_vertical"])
    est_canvases = (n_h + 24) // 25 + (n_v + 24) // 25

    summary = {
        "batch": "batch8_r35_train_dbnet_rebased",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_dbnet_crops": len(all_rows),
        "geo_buckets": dict(geo_counts),
        "stage1_zero_vlm_count": len(all_rows) - len(pending),
        "stage1_zero_vlm_pct": round(100.0 * (len(all_rows) - len(pending)) / n_tot, 2),
        "stage2_3teacher_sent": len(pending),
        "stage2_3teacher_buckets": dict(cons_buckets),
        "total_auto_accepted_0vlm": len(accepted_rows),
        "total_auto_accepted_0vlm_pct": round(100.0 * len(accepted_rows) / n_tot, 2),
        "conflicts_for_vlm_count": len(conflicts_rows),
        "conflicts_for_vlm_pct": round(100.0 * len(conflicts_rows) / n_tot, 2),
        "conflicts_split": {"horizontal": n_h, "vertical": n_v},
        "estimated_vlm_canvases_25per": est_canvases,
        "rebased_auto_accepted_jsonl": str(acc_p),
        "conflicts_for_vlm_jsonl": str(conf_p),
    }
    (out_dir / "rebase_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[REBASE DONE]\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
