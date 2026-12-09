#!/usr/bin/env python3
"""End-to-End (Detection -> 1.06x Neighbor-Masked Warp -> L5_v02 + CharLM v5 + Lexicon v6)
comparison of 3-Teacher DBMobileNetV4ConvMedium @960 vs PP-OCRv6_small_det
on untouched Batch 8 eval_test menus (exact GT text per crop!).
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.train_db_mobilenetv3_r5 import aabb, iou_aabb, preprocess_letterbox_rgb
from scripts.recognition.eval_l4_v19_full_winning_decoder import WINNING_CFG, decode_three_modes, infer_logps_for_records
from scripts.recognition.optimize_decoder_gp_bo import CHARLM_V5, LEXICON_V6, V19_VOCAB, build_lexicon_index, canon, edit_distance
from src.data.overlap_mask import warp_pipeline_crop_pair
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet
from src.recognition.char_lm_beam import ImmutableCharNGramLM
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state

DET_CKPT = ROOT / "outputs/detection/db_mnv4_medium_960_3teacher_15ep_20261208/best_val_f1.pt"
REC_CKPT = ROOT / "outputs/recognition/training_runs/l5_v02_polish_4ep_20261208/checkpoints/polish_4ep/epoch_04.pt"
B8_MANIFEST = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_manifest.jsonl"
B8_LABELS = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/vlm_r35_pending/labeled_crops.jsonl"
B8_TEST_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/final_dataset/eval_test.jsonl"
OUT_JSON = ROOT / "outputs/detection/db_mnv4_medium_960_3teacher_15ep_20261208/e2e_mnv4_vs_ppv6_l5v02_b8test.json"


def load_b8_test_pages() -> list[dict[str, Any]]:
    gt_by_cid: dict[str, str] = {}
    for ln in B8_TEST_JSONL.open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        gt = canon(str(r.get("canonical_text") or r.get("text") or ""))
        if gt:
            gt_by_cid[str(r["crop_id"])] = gt

    by_pid: dict[str, dict[str, Any]] = {}
    for ln in B8_MANIFEST.open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        cid = str(r.get("crop_id") or "")
        gt = gt_by_cid.get(cid)
        if not gt:
            continue
        pid = str(r.get("source_menu") or r.get("source_page_id") or "")
        img_p = (ROOT / str(r.get("source_image") or "")).resolve()
        if not img_p.is_file():
            continue
        pts = r.get("raw_polygon") or r.get("obb_polygon")
        if not pts or len(pts) < 3:
            continue
        ent = by_pid.setdefault(pid, {"page_id": pid, "image_abs": str(img_p), "gt_boxes": []})
        ent["gt_boxes"].append({
            "crop_id": cid,
            "points": pts,
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "gt": gt,
        })
    return [by_pid[k] for k in sorted(by_pid.keys())]


def run_e2e_for_detector(
    det_name: str,
    pages: list[dict[str, Any]],
    det_boxes_by_pid: dict[str, list[dict[str, Any]]],
    rec_model: MenuRecognizer,
    c2i: dict[str, int],
    i2c: dict[int, str],
    lm: ImmutableCharNGramLM,
    terms_set: set[str],
    by_len_char: dict,
    device: torch.device,
) -> dict[str, Any]:
    tmp_dir = ROOT / "outputs/detection/db_mnv4_medium_960_3teacher_15ep_20261208/_e2e_tmp" / det_name
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Match each GT box to best predicted box (IoU >= 0.40); unmatched GT counts as 100% deletion in E2E CER!
    matched_rows = []
    unmatched_gt_chars = 0
    unmatched_gt_count = 0
    total_gt_count = 0

    for pg in pages:
        pid = pg["page_id"]
        bgr = cv2.imdecode(np.fromfile(pg["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        preds = det_boxes_by_pid.get(pid, [])
        all_polys = [np.asarray(p["polygon"], dtype=np.float32) for p in preds]
        pred_bbs = [aabb(p["polygon"]) for p in preds]

        used = set()
        for gi, g in enumerate(pg["gt_boxes"]):
            total_gt_count += 1
            gb = aabb(g["points"])
            bi, bv = -1, 0.0
            for pi, pb in enumerate(pred_bbs):
                if pi in used:
                    continue
                v = iou_aabb(gb, pb)
                if v > bv:
                    bv, bi = v, pi
            if bi >= 0 and bv >= 0.40:
                used.add(bi)
                pr = preds[bi]
                ori = int(pr["orientation_flag"])
                neighbors = [all_polys[k] for k in range(len(all_polys)) if k != bi]
                _, masked_pil, _ = warp_pipeline_crop_pair(img_pil, all_polys[bi], neighbors, ori)
                out_p = tmp_dir / f"{pid}_{gi:03d}.png"
                masked_pil.save(out_p)
                matched_rows.append({
                    "img_path": str(out_p),
                    "orientation_flag": ori,
                    "gt": g["gt"],
                })
            else:
                unmatched_gt_count += 1
                unmatched_gt_chars += len(g["gt"])

    lps = infer_logps_for_records(rec_model, c2i, matched_rows, device)
    g_preds, lm_preds, lex_preds = decode_three_modes(lps, c2i, i2c, lm, terms_set, by_len_char, apply_lex=True)

    def _score(preds_list: list[str]) -> dict[str, Any]:
        ed_m = sum(edit_distance(p, r["gt"]) for p, r in zip(preds_list, matched_rows))
        ch_m = sum(len(r["gt"]) for r in matched_rows)
        ex_m = sum(1 for p, r in zip(preds_list, matched_rows) if p == r["gt"])
        tot_ed = ed_m + unmatched_gt_chars
        tot_ch = ch_m + unmatched_gt_chars
        return {
            "det_recall_pct": round(100.0 * len(matched_rows) / max(1, total_gt_count), 2),
            "matched_cer_pct": round(100.0 * ed_m / max(1, ch_m), 2),
            "matched_exact_pct": round(100.0 * ex_m / max(1, len(matched_rows)), 2),
            "e2e_cer_pct": round(100.0 * tot_ed / max(1, tot_ch), 2),
            "e2e_exact_pct": round(100.0 * ex_m / max(1, total_gt_count), 2),
            "matched_crops": len(matched_rows),
            "missed_crops": unmatched_gt_count,
            "total_gt_crops": total_gt_count,
        }

    return {
        "detector": det_name,
        "greedy": _score(g_preds),
        "lm_lex": _score(lex_preds),
    }


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    pages = load_b8_test_pages()
    print(f"[DATA] Batch 8 eval_test pages={len(pages)} | total labeled GT crops={sum(len(p['gt_boxes']) for p in pages)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det_m = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(dev).eval()
    det_m.load_state_dict(torch.load(DET_CKPT, map_location=dev, weights_only=False)["model_state_dict"])

    mnv4_by_pid: dict[str, list[dict[str, Any]]] = {}
    ppv6_by_pid: dict[str, list[dict[str, Any]]] = {}
    lats = []
    for pg in pages:
        pid = pg["page_id"]
        ppv6_by_pid[pid] = [{"polygon": g["points"], "orientation_flag": g["orientation_flag"]} for g in pg["gt_boxes"]]
        bgr = cv2.imdecode(np.fromfile(pg["image_abs"], dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x_np, new_w, new_h, _ = preprocess_letterbox_rgb(rgb, 960)
        x = torch.from_numpy(x_np[None]).to(dev)
        ts = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            prob = det_m(x)["prob"][0].float().cpu().numpy()
        preds = decode_2ch_dbnet(prob, w, h, new_w, new_h, thresh=0.22, box_thresh=0.45, unclip_cross=2.10, unclip_along=1.10)
        lats.append((time.perf_counter() - ts) * 1000.0)
        mnv4_by_pid[pid] = preds

    vchars = list(json.loads(V19_VOCAB.read_text(encoding="utf-8"))["characters"])
    c2i = {ch: i + 1 for i, ch in enumerate(vchars)}
    i2c = {i + 1: ch for i, ch in enumerate(vchars)}
    spec = {"temporal": True, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]}
    rec_m = MenuRecognizer(classes=len(vchars) + 1, pretrained=False, use_bilstm=True, **spec).to(dev).eval()
    state, _, _, _ = resolve_checkpoint_state(REC_CKPT, arm_key="ema")
    load_recognizer_state(rec_m, state)
    lm = ImmutableCharNGramLM.load_gz(CHARLM_V5)
    terms_set, _, by_len_char = build_lexicon_index(LEXICON_V6, c2i)

    res_mnv4 = run_e2e_for_detector("mnv4_med_960_3teacher", pages, mnv4_by_pid, rec_m, c2i, i2c, lm, terms_set, by_len_char, dev)
    res_ppv6 = run_e2e_for_detector("ppocrv6_gt_boxes", pages, ppv6_by_pid, rec_m, c2i, i2c, lm, terms_set, by_len_char, dev)

    out = {
        "pages": len(pages),
        "mnv4_mean_det_ms": round(float(np.mean(lats)), 2),
        "mnv4_med_960_3teacher_plus_l5v02": res_mnv4,
        "ppocrv6_oracle_boxes_plus_l5v02": res_ppv6,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== E2E EVALUATION (Batch 8 eval_test + L5_v02 + CharLM v5 + Lexicon v6) ===", flush=True)
    print(f"  MNv4-Med @960 3-Teacher ({out['mnv4_mean_det_ms']}ms): {res_mnv4['lm_lex']}", flush=True)
    print(f"  PP-OCRv6 Oracle Boxes   (~152ms):                {res_ppv6['lm_lex']}", flush=True)


if __name__ == "__main__":
    main()
