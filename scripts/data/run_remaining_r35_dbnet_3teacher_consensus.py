#!/usr/bin/env python3
"""All-86 MNv4-Med DBNet extraction + 3-teacher local consensus on the 83 newly-ranked
remaining real menus (Rank 3-5, excluding 55 retty_selected pages already in hw2_gold86).

Steps:
  1. Load `reviews/menu_remaining_unranked_manual_labels.json` (Rank 3-5) +
     `reviews/menu_remaining_unranked_rotation_angles.json`.
  2. Exclude any page already in `reviews/det_gold_hw2_retty_selected.json`.
  3. Apply EXIF transpose + saved clockwise rotation non-destructively into `oriented_pages/`.
  4. Run pinned All-86 MNv4-Med 2-ch DBNet (`>= 8` crops prefilter), extract neighbor-masked
     H64 CTC crops + native display crops, and run pinned `L5_v08` (>512px stitched).
  5. Run `Qwen3-VL-4B` (4-bit) + `PaddleOCR-VL-1.6` sequentially with JSONL resume.
  6. Reconcile via space-insensitive 2+ agreement and write `consensus_accepted.jsonl`,
     `conflicts_for_vlm.jsonl`, and `consensus_summary.json` (zero paid VLM calls).
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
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
from src.deployment.coreml_export import _canonical_greedy_from_logits  # noqa: E402
from src.deployment.stage4_v2_export import preprocess_crop_per_crop_std  # noqa: E402
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet  # noqa: E402
from src.recognition.checkpointing import resolve_checkpoint_state  # noqa: E402
from src.recognition.long_line_inference import owned_tokens, window_ranges  # noqa: E402
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state  # noqa: E402

LABELS_JSON = ROOT / "reviews/menu_remaining_unranked_manual_labels.json"
ROTATIONS_JSON = ROOT / "reviews/menu_remaining_unranked_rotation_angles.json"
HW2_GOLD_JSON = ROOT / "reviews/det_gold_hw2_retty_selected.json"
GOLD_REMAINING_JSON = ROOT / "reviews/det_gold_remaining_r35.json"
OUT_DIR = ROOT / "data/processed/recognition/remaining_real_r35_dbnet_20261211"
DET_CKPT = ROOT / "checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt"
REC_CKPT = ROOT / "checkpoints/l5_v08/epoch_01.pt"
REC_VOCAB = ROOT / "checkpoints/l5_v08/vocab.json"


def apply_cw_rotation(img: Image.Image, deg: int) -> Image.Image:
    deg = int(deg) % 360
    if deg == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if deg == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--min-crops", type=int, default=8)
    ap.add_argument("--qwen-batch-size", type=int, default=8)
    ap.add_argument("--paddle-batch-size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir.resolve()
    ori_dir = out_dir / "oriented_pages"
    ctc_dir = out_dir / "ctc_crops"
    disp_dir = out_dir / "display_crops"
    for d in (ori_dir, ctc_dir, disp_dir):
        d.mkdir(parents=True, exist_ok=True)

    stage1_p = out_dir / "stage1_dbnet_crops.jsonl"
    dropped_p = out_dir / "dropped_lt8.jsonl"

    if stage1_p.is_file():
        all_rows = [json.loads(ln) for ln in stage1_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        dropped_pages = (
            [json.loads(ln) for ln in dropped_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if dropped_p.is_file()
            else []
        )
        print(f"[STAGE 1] Reusing {len(all_rows)} crops from {stage1_p}", flush=True)
    else:
        hw2_data = json.loads(HW2_GOLD_JSON.read_text(encoding="utf-8"))
        hw2_stems = {Path(k).stem for k in hw2_data.get("pages", {}).keys()}

        lbl_data = json.loads(LABELS_JSON.read_text(encoding="utf-8")).get("labels", {})
        rot_data = (
            json.loads(ROTATIONS_JSON.read_text(encoding="utf-8")).get("rotations", {})
            if ROTATIONS_JSON.is_file()
            else {}
        )

        selected: list[dict[str, Any]] = []
        skipped_hw2 = 0
        for uid, rec in sorted(lbl_data.items()):
            rank_s = str(rec.get("label", "")).strip()
            if rank_s not in {"3", "4", "5"}:
                continue
            cohort = str(rec.get("cohort", ""))
            pid = str(rec.get("page_id", ""))
            if cohort == "retty_selected" and pid in hw2_stems:
                skipped_hw2 += 1
                continue
            rel = rec.get("image_rel") or rec.get("upright_png_rel") or ""
            abs_p = (ROOT / rel).resolve()
            if not abs_p.is_file():
                continue
            rot_deg = int(rot_data.get(uid, {}).get("fix_rotate_cw_deg", 0))
            selected.append(
                {
                    "uid": uid,
                    "cohort": cohort,
                    "page_id": pid,
                    "rank": int(rank_s),
                    "heavily_handwritten": bool(rec.get("heavily_handwritten", False)),
                    "fix_rotate_cw_deg": rot_deg,
                    "src_abs": str(abs_p),
                }
            )

        print(
            f"[STAGE 1] Selected {len(selected)} new Rank 3-5 menus "
            f"(skipped {skipped_hw2} retty_selected already in hw2_gold86)",
            flush=True,
        )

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
        dropped_pages = []
        gold_pages = {}
        if GOLD_REMAINING_JSON.is_file():
            try:
                gold_pages = json.loads(GOLD_REMAINING_JSON.read_text(encoding="utf-8")).get("pages", {})
            except Exception:
                gold_pages = {}
        tmp_s1 = out_dir / "stage1_dbnet_crops.jsonl.tmp"
        with tmp_s1.open("w", encoding="utf-8") as fout:
            for pi, item in enumerate(selected, 1):
                uid = item["uid"]
                ori_p = ori_dir / f"{uid}.png"
                if ori_p.is_file():
                    with Image.open(ori_p) as raw_im:
                        img_pil = raw_im.convert("RGB")
                else:
                    with Image.open(item["src_abs"]) as raw_im:
                        img_pil = ImageOps.exif_transpose(raw_im).convert("RGB")
                    if item["fix_rotate_cw_deg"] % 360 != 0:
                        img_pil = apply_cw_rotation(img_pil, item["fix_rotate_cw_deg"])
                    img_pil.save(ori_p)

                g_entry = gold_pages.get(uid)
                if isinstance(g_entry, dict) and g_entry.get("status") == "verified":
                    db_boxes = [
                        {"polygon": b["points"], "orientation_flag": int(b.get("orientation_flag", 0))}
                        for b in g_entry.get("boxes", [])
                        if not b.get("ignore") and len(b.get("points") or []) >= 3
                    ]
                else:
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
                if len(db_boxes) < args.min_crops:
                    dropped_pages.append({**item, "dbnet_crop_count": len(db_boxes)})
                    continue

                all_db_polys = [b.get("polygon") or b.get("points") for b in db_boxes]
                win_jobs: list[tuple[int, int, torch.Tensor, int, int]] = []
                item_ranges: list[list[tuple[int, int]]] = []
                crop_metas: list[dict[str, Any]] = []

                for di, b in enumerate(db_boxes):
                    pts = all_db_polys[di]
                    ori = int(b.get("orientation_flag", 0))
                    cid = f"{uid}__db{di:03d}"
                    neighbors = [p for j, p in enumerate(all_db_polys) if j != di]
                    ctc_im, ctc_m, meta = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=64, rotate_vertical=True)
                    disp_im, _, _ = warp_pipeline_crop_pair(img_pil, pts, neighbors, ori, target_height=None, rotate_vertical=False)
                    use_im = ctc_m if meta.get("was_masked") else ctc_im
                    ctc_p = ctc_dir / f"{cid}.png"
                    disp_p = disp_dir / f"{cid}.png"
                    use_im.save(ctc_p)
                    disp_im.save(disp_p)
                    crop_metas.append(
                        {
                            "crop_id": cid,
                            "uid": uid,
                            "cohort": item["cohort"],
                            "page_id": item["page_id"],
                            "source_menu": uid,
                            "rank": item["rank"],
                            "heavily_handwritten": item["heavily_handwritten"],
                            "image_abs": str(ori_p.resolve()),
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
                    row = {**crop_metas[di], "pred_l5_v08": db_preds[di]}
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    all_rows.append(row)

                if pi % 20 == 0 or pi == len(selected):
                    print(f"[STAGE 1] {pi}/{len(selected)} pages | crops={len(all_rows)} | dropped_lt8={len(dropped_pages)}", flush=True)

        tmp_s1.replace(stage1_p)
        dropped_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dropped_pages) + ("\n" if dropped_pages else ""), encoding="utf-8")
        del det, rec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[STAGE 2] Running Qwen3-VL-4B + PaddleOCR-VL-1.6 on {len(all_rows)} crops...", flush=True)
    qwen_preds = run_vlm_cached(
        all_rows,
        out_dir / "preds_qwen3vl.jsonl",
        "Qwen3-VL-4B",
        load_qwen3_vl_4bit,
        qwen3_predict_batch,
        batch_size=args.qwen_batch_size,
    )
    paddle_preds = run_vlm_cached(
        all_rows,
        out_dir / "preds_paddleocr_vl.jsonl",
        "PaddleOCR-VL-1.6",
        load_paddleocr_vl,
        paddle_predict_batch,
        batch_size=args.paddle_batch_size,
    )

    accepted: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    cons_buckets = Counter()
    for r in all_rows:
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
            accepted.append({**row_out, "final_text": ctxt, "label_origin": f"3teacher_{cb}"})
        else:
            conflicts.append(row_out)

    acc_p = out_dir / "consensus_accepted.jsonl"
    conf_p = out_dir / "conflicts_for_vlm.jsonl"
    acc_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in accepted) + ("\n" if accepted else ""), encoding="utf-8")
    conf_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in conflicts) + ("\n" if conflicts else ""), encoding="utf-8")

    n_tot = max(1, len(all_rows))
    n_h = sum(1 for r in conflicts if not r["is_vertical"])
    n_v = sum(1 for r in conflicts if r["is_vertical"])
    est_canvases = (n_h + 24) // 25 + (n_v + 24) // 25

    summary = {
        "batch": "remaining_real_r35_dbnet_20261211",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "kept_pages": len({r["uid"] for r in all_rows}),
        "dropped_lt8_pages": len(dropped_pages),
        "total_dbnet_crops": len(all_rows),
        "consensus_buckets": dict(cons_buckets),
        "consensus_accepted_count": len(accepted),
        "consensus_accepted_pct": round(100.0 * len(accepted) / n_tot, 2),
        "conflicts_for_vlm_count": len(conflicts),
        "conflicts_for_vlm_pct": round(100.0 * len(conflicts) / n_tot, 2),
        "conflicts_split": {"horizontal": n_h, "vertical": n_v},
        "estimated_vlm_canvases_25per": est_canvases,
        "consensus_accepted_jsonl": str(acc_p),
        "conflicts_for_vlm_jsonl": str(conf_p),
    }
    (out_dir / "consensus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[REMAINING R3-5 DONE]\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
