#!/usr/bin/env python3
"""Full DBNet Rebase + 3-Teacher Local Consensus across ALL 6 prior R3-5 TRAIN batches
(phase1_sel, batch3, batch4, batch5, batch6_r35, batch7_r45) using our newly pinned
D_outer=4px All-169 MNv4-Med 2-ch DBNet + L5_v08 + Qwen3-VL-4B + PaddleOCR-VL-1.6.

Strictly excludes all eval_val, eval_test, and clean_heldout_v2/v3 pages.
Fully resumable across Stage 1 and Stage 2. Zero paid VLM calls.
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

OUT_DIR = ROOT / "data/processed/recognition/prior_r35_dbnet_rebased_20261211"
DET_CKPT = ROOT / "checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt"
REC_CKPT = ROOT / "checkpoints/l5_v08/epoch_01.pt"
REC_VOCAB = ROOT / "checkpoints/l5_v08/vocab.json"

PRIOR_BATCHES = [
    ("phase1_sel", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops", True),
    ("batch3", ROOT / "data/processed/recognition/retty_quality_batch3_ppv6_20261125/ppv6_crops", True),
    ("batch4", ROOT / "data/processed/recognition/retty_quality_batch4_ppv6_20261126/ppv6_crops", True),
    ("batch5", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops", True),
    ("batch6_r35", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35", False),
    ("batch7_r45", ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45", False),
]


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
        return None if (p.is_empty or p.area < 4.0) else p
    except Exception:
        return None


def resolve_oriented_image(bdir: Path, pid: str, ori_rel: str) -> Path | None:
    cands = []
    if ori_rel:
        cands.extend([
            ROOT / ori_rel,
            ROOT / ori_rel.replace("outputs/recognition/experiments/", "outputs/recognition/curation/"),
            bdir.parent / ori_rel,
            bdir / ori_rel,
        ])
    cands.extend([
        bdir.parent / "oriented_sources" / f"{pid}.png",
        bdir.parent / "oriented_r35" / f"{pid}.png",
        bdir.parent / "oriented_r45" / f"{pid}.png",
    ])
    for p in cands:
        if p.is_file():
            return p.resolve()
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
        print(f"[STAGE 1] Reusing {len(all_rows)} already-extracted DBNet crops from {stage1_done_p}", flush=True)
    else:
        # 1. Load manual R3-5 set & global held-out exclusion set
        r35_pages: set[str] = set()
        for mf in ("menu_2259_manual_labels.json", "menu_batch6_manual_labels.json", "menu_batch7_manual_labels.json"):
            d = json.loads((ROOT / "reviews" / mf).read_text(encoding="utf-8")).get("labels", {})
            for k, v in d.items():
                if str(v.get("label", "")) in {"3", "4", "5"}:
                    r35_pages.add(str(v.get("page_id") or k.split("__", 1)[-1]))

        heldout_pages: set[str] = set()
        for hp in (
            ROOT / "data/processed/recognition/clean_heldout_v3_20261203",
            ROOT / "data/processed/recognition/clean_heldout_v2_20261201",
        ):
            if hp.is_dir():
                for jf in hp.rglob("*.jsonl"):
                    for ln in jf.read_text(encoding="utf-8").splitlines():
                        if not ln.strip():
                            continue
                        r = json.loads(ln)
                        for k in ("page_id", "source_menu", "source_image"):
                            if r.get(k):
                                heldout_pages.add(Path(str(r[k])).stem)

        # 2. Collect unique R3-5 TRAIN pages + PP-OCRv6 boxes & labels across all 6 prior batches
        page_entries: list[tuple[str, str, Path]] = []  # (batch_name, page_id, img_abs)
        seen_pages: set[str] = set()
        pp_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for bname, bdir, need_r35_filter in PRIOR_BATCHES:
            ev_pages: set[str] = set()
            for evf in ("eval_val.jsonl", "eval_test.jsonl"):
                ep = bdir / evf
                if ep.is_file():
                    for ln in ep.read_text(encoding="utf-8").splitlines():
                        if not ln.strip():
                            continue
                        r = json.loads(ln)
                        pid = str(r.get("page_id") or r.get("source_menu") or Path(str(r.get("source_image", ""))).stem)
                        if pid:
                            ev_pages.add(pid)

            label_by_cid: dict[str, tuple[str, str]] = {}
            valid_pids: set[str] = set()
            for ln in (bdir / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                pid = str(r.get("page_id") or r.get("source_menu") or Path(str(r.get("source_image", ""))).stem)
                if pid in ev_pages or pid in heldout_pages:
                    continue
                if need_r35_filter and pid not in r35_pages:
                    continue
                st = str(r.get("status") or "OK")
                txt = str(r.get("text") or "")
                label_by_cid[str(r["crop_id"])] = (st, txt)
                if st == "OK" and txt:
                    valid_pids.add(pid)

            img_by_pid: dict[str, Path] = {}
            for ln in (bdir / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                pid = str(r.get("source_menu") or r.get("page_id") or "")
                if pid not in valid_pids or pid in seen_pages:
                    continue
                if pid not in img_by_pid:
                    ip = resolve_oriented_image(bdir, pid, str(r.get("oriented_image_rel") or r.get("source_image") or ""))
                    if ip is not None:
                        img_by_pid[pid] = ip
                pts = r.get("obb_polygon") or r.get("raw_polygon") or r.get("source_frame_core_polygon")
                p = to_poly(pts)
                if p is None:
                    continue
                cid = str(r["crop_id"])
                st, txt = label_by_cid.get(cid, ("UNKNOWN", ""))
                pp_by_page[pid].append({
                    "crop_id": cid,
                    "poly": p,
                    "ori": int(r.get("orientation_flag", 1 if r.get("is_vertical") else 0)),
                    "status": st,
                    "text": txt,
                })

            added = 0
            for pid in sorted(img_by_pid):
                if pid not in seen_pages:
                    seen_pages.add(pid)
                    page_entries.append((bname, pid, img_by_pid[pid]))
                    added += 1
            print(f"[LOAD] {bname:12s}: {added:4d} unique R3-5 TRAIN pages ready", flush=True)

        print(f"[STAGE 1] Running D_outer=4px All-169 DBNet + L5_v08 across {len(page_entries)} prior R3-5 TRAIN pages...", flush=True)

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
            for pi, (bname, pid, img_p) in enumerate(page_entries, 1):
                with Image.open(img_p) as raw_im:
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
                    cid = f"{bname}__{pid}__db{di:03d}"
                    neighbors = [p for j, p in enumerate(all_db_polys) if j != di]
                    ctc_im, ctc_m, meta = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=64, rotate_vertical=True)
                    disp_im, _, _ = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=None, rotate_vertical=False)
                    use_im = ctc_m if meta.get("was_masked") else ctc_im
                    ctc_p = ctc_dir / f"{cid}.png"
                    disp_p = disp_dir / f"{cid}.png"
                    use_im.save(ctc_p)
                    disp_im.save(disp_p)
                    crop_meta_list.append({
                        "crop_id": cid,
                        "batch": bname,
                        "split": "train",
                        "page_id": pid,
                        "source_menu": pid,
                        "image_abs": str(img_p),
                        "orientation_flag": ori,
                        "is_vertical": bool(ori == 1),
                        "polygon": pts,
                        "ctc_crop": f"ctc_crops/{cid}.png",
                        "display_crop": f"display_crops/{cid}.png",
                        "ctc_abs": str(ctc_p.resolve()),
                        "disp_abs": str(disp_p.resolve()),
                        "was_neighbor_masked": bool(meta.get("was_masked")),
                    })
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

                pp_boxes = pp_by_page[pid]
                db_polys = [to_poly(p) for p in all_db_polys]
                d_to_p = defaultdict(list)
                p_to_d = defaultdict(list)
                for di, dp in enumerate(db_polys):
                    if dp is None:
                        continue
                    for ppi, pb in enumerate(pp_boxes):
                        inter = dp.intersection(pb["poly"]).area
                        if inter <= 0.0:
                            continue
                        iou = inter / max(1e-6, dp.area + pb["poly"].area - inter)
                        cov_d = inter / max(1e-6, dp.area)
                        cov_p = inter / max(1e-6, pb["poly"].area)
                        if iou >= 0.25 or cov_d >= 0.45 or cov_p >= 0.45:
                            d_to_p[di].append((ppi, iou, cov_d, cov_p))
                            p_to_d[ppi].append((di, iou, cov_d, cov_p))

                bucket_of_d: dict[int, str] = {}
                auto_txt_of_d: dict[int, str] = {}

                # Splits (2+ DB inside 1 PP)
                for ppi, d_list in p_to_d.items():
                    if len(d_list) < 2:
                        continue
                    pb = pp_boxes[ppi]
                    d_idxs = [x[0] for x in d_list if x[2] >= 0.45]
                    if len(d_idxs) < 2:
                        continue
                    if pb["status"] == "OK" and norm_ws(pb["text"]):
                        pts_c = [(di, float(db_polys[di].centroid.x), float(db_polys[di].centroid.y)) for di in d_idxs]
                        if pb["ori"] == 1:
                            pts_c.sort(key=lambda t: (-t[1], t[2]))
                        else:
                            pts_c.sort(key=lambda t: (t[2], t[1]))
                        ordered_d = [t[0] for t in pts_c]
                        concat_l5 = "".join(norm_ws(db_preds[di]) for di in ordered_d)
                        all_non_empty = all(bool(norm_ws(db_preds[di])) for di in ordered_d)
                        tgt = norm_ws(pb["text"])
                        if all_non_empty and (concat_l5 == tgt or _levenshtein(concat_l5, tgt) / max(1, len(tgt)) <= 0.08):
                            for di in ordered_d:
                                bucket_of_d[di] = "2a_split_concat_proof_0vlm"
                                auto_txt_of_d[di] = db_preds[di]
                            continue
                    for di in d_idxs:
                        if di not in bucket_of_d:
                            bucket_of_d[di] = "2b_split_escalate_consensus"
                            auto_txt_of_d[di] = ""

                # Remaining boxes (merges, 1:1, brand-new)
                for di, dp in enumerate(db_polys):
                    if di in bucket_of_d:
                        continue
                    p_list = d_to_p.get(di, [])
                    if not p_list:
                        bucket_of_d[di] = "4_brand_new_dbnet_box"
                        auto_txt_of_d[di] = ""
                        continue
                    p_in_d = [x[0] for x in p_list if x[3] >= 0.45]
                    if len(p_in_d) >= 2:
                        pbs = [pp_boxes[ppi] for ppi in p_in_d]
                        if all(pb["status"] == "OK" and norm_ws(pb["text"]) for pb in pbs):
                            ori_d = crop_meta_list[di]["orientation_flag"]
                            pbs.sort(key=(lambda pb: (-pb["poly"].centroid.x, pb["poly"].centroid.y)) if ori_d == 1 else (lambda pb: (pb["poly"].centroid.y, pb["poly"].centroid.x)))
                            merged_gt = "".join(norm_ws(pb["text"]) for pb in pbs)
                            l5n = norm_ws(db_preds[di])
                            if l5n and (l5n == merged_gt or _levenshtein(l5n, merged_gt) / max(1, len(merged_gt)) <= 0.08):
                                bucket_of_d[di] = "3a_merge_concat_proof_0vlm"
                                auto_txt_of_d[di] = " ".join(pb["text"] for pb in pbs)
                                continue
                        bucket_of_d[di] = "3b_merge_escalate_consensus"
                        auto_txt_of_d[di] = ""
                        continue
                    best_ppi, best_iou, _, _ = max(p_list, key=lambda x: x[1])
                    pb = pp_boxes[best_ppi]
                    if pb["status"] != "OK" or not norm_ws(pb["text"]):
                        bucket_of_d[di] = "1c_1to1_non_ok_parent_escalate"
                        auto_txt_of_d[di] = ""
                    elif best_iou >= 0.82 and pb["ori"] == crop_meta_list[di]["orientation_flag"]:
                        bucket_of_d[di] = "1a_1to1_high_iou_0vlm"
                        auto_txt_of_d[di] = pb["text"]
                    elif best_iou >= 0.60 and pb["ori"] == crop_meta_list[di]["orientation_flag"]:
                        tgt = norm_ws(pb["text"])
                        l5n = norm_ws(db_preds[di])
                        if l5n and (l5n == tgt or _levenshtein(l5n, tgt) / max(1, len(tgt)) <= 0.12):
                            bucket_of_d[di] = "1a_1to1_l5_verified_0vlm"
                            auto_txt_of_d[di] = pb["text"]
                        else:
                            bucket_of_d[di] = "1b_1to1_margin_shift_escalate"
                            auto_txt_of_d[di] = ""
                    else:
                        bucket_of_d[di] = "1b_1to1_margin_shift_escalate"
                        auto_txt_of_d[di] = ""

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

                if pi % 100 == 0 or pi == len(page_entries):
                    print(f"[STAGE 1] {pi}/{len(page_entries)} pages | crops={len(all_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        tmp_stage1.replace(stage1_done_p)
        del det, rec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
        cb, ctxt = classify_agreement_ws_insensitive(r["pred_l5_v08"], qwen_preds.get(cid, ""), paddle_preds.get(cid, ""))
        cons_buckets[cb] += 1
        row_out = {**r, "pred_qwen3vl": qwen_preds.get(cid, ""), "pred_paddleocr_vl": paddle_preds.get(cid, ""), "consensus_bucket": cb, "consensus_text": ctxt}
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
    summary = {
        "batch": "prior_r35_all6_dbnet_rebased_20261211",
        "detector": str(DET_CKPT),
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
        "estimated_vlm_canvases_25per": (n_h + 24) // 25 + (n_v + 24) // 25,
        "rebased_auto_accepted_jsonl": str(acc_p),
        "conflicts_for_vlm_jsonl": str(conf_p),
    }
    (out_dir / "rebase_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[PRIOR R3-5 REBASE DONE]\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
