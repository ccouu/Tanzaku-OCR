"""Apply manual 44-page rotation fixes to active manifests/crops and evaluate L2_v09 EMA across
all 45,144 real menu crops stratified by manual rating (1-5) and Heavily Handwritten vs Standard.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.long_line_inference import owned_tokens, window_ranges
from src.deployment.coreml_export import _canonical_greedy_from_logits, _levenshtein
from src.deployment.stage4_v2_export import (
    V2_RECOGNIZER_BUCKETS,
    load_pinned_v2_recognizer,
    preprocess_crop_per_crop_std,
)

OUT_DIR = ROOT / "outputs/recognition/evaluation/ad_hoc/eval_2259_categories_20261130"
LABELS_2259 = ROOT / "reviews/menu_2259_manual_labels.json"
ROTATIONS_44 = ROOT / "reviews/menu_44_rotation_angles.json"

MANIFESTS: list[tuple[str, str, str, Path]] = [
    ("phase1", "train", "packed", ROOT / "outputs/recognition/training_runs/l2_phase1_8232_5ep_20261127/manifests/phase1_train_ppv6.jsonl"),
    ("phase2", "train", "packed", ROOT / "outputs/recognition/training_runs/l2_v08_fixed_real30_2ep_20261128/manifests/phase2_train_ppv6_fixed.jsonl"),
    ("batch5", "train", "packed", ROOT / "outputs/recognition/training_runs/l2_retty_batch5_200x7_20261128/manifests/batch5_train_ppv6.jsonl"),
    ("phase1", "val", "eval", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_val.jsonl"),
    ("phase1", "test", "eval", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_test.jsonl"),
    ("phase2", "val", "eval", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_val.jsonl"),
    ("phase2", "test", "eval", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl"),
    ("batch5", "val", "eval", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_val.jsonl"),
    ("batch5", "test", "eval", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def get_page_id(rec: dict[str, Any]) -> str:
    for k in ("parent_id", "page_id", "source_page_id", "source_menu"):
        v = rec.get(k)
        if v:
            return str(v)
    cid = str(rec.get("crop_id") or rec.get("record_id") or "")
    return cid.split("__")[0]


def resolve_img(rec: dict[str, Any], base_dir: Path) -> Path | None:
    for k in ("image_abs", "image_rel", "ctc_crop"):
        v = rec.get(k)
        if not v:
            continue
        p = Path(str(v))
        if p.is_file():
            return p
        for cand in (base_dir / p, ROOT / p):
            if cand.is_file():
                return cand
    return None


def get_truth(rec: dict[str, Any]) -> str:
    return str(rec.get("canonical_text") or rec.get("text") or rec.get("original_text") or "").strip()


def transform_rule(deg: int, old_ori: int) -> tuple[int, bool]:
    if deg == 180:
        return old_ori, True
    if deg == 90:
        return (1, False) if old_ori == 0 else (0, True)
    if deg == 270:
        return (1, True) if old_ori == 0 else (0, False)
    return old_ori, False


def flip_crop_180_preserve_padding(img_p: Path, valid_w: int | None) -> None:
    """Flip only the valid content [0:valid_w] by 180 degrees, then replicate-pad right edge back to full width."""
    with Image.open(img_p) as im:
        rgb = im.convert("RGB")
        full_w, full_h = rgb.size
        vw = min(int(valid_w), full_w) if valid_w else full_w
        vw = max(1, vw)
        valid_part = rgb.crop((0, 0, vw, full_h)).transpose(Image.Transpose.ROTATE_180)
        if vw < full_w:
            arr_v = np.asarray(valid_part, dtype=np.uint8)
            pad = np.repeat(arr_v[:, vw - 1 : vw, :], full_w - vw, axis=1)
            out_im = Image.fromarray(np.concatenate([arr_v, pad], axis=1))
        else:
            out_im = valid_part
        out_im.save(img_p, format="PNG")


def batched_predict_with_widths(
    model: torch.nn.Module,
    items: list[tuple[Path, int, int | None]],
    c2i: dict[str, int],
    i2c: dict[int, str],
    device: torch.device,
    batch_size: int = 64,
    overlap: int = 100,
) -> tuple[list[str], list[int]]:
    """Width-bucketed FP32 canonical greedy inference with true overlap512 multi-window for >512px strips."""
    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []
    valid_widths: list[int] = []

    for idx, (img_p, ori, vw_opt) in enumerate(items):
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(1, int(round(rgb.width * 64.0 / rgb.height)))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            vw_full = min(int(vw_opt), rgb.width) if vw_opt else rgb.width
            vw_full = max(1, vw_full)
            valid_widths.append(vw_full)
            strip = rgb.crop((0, 0, vw_full, 64)) if vw_full < rgb.width else rgb
            ranges = window_ranges(vw_full, max_width=512, overlap=overlap) if vw_full > 512 else [(0, vw_full)]
            item_ranges.append(ranges)
            for win_i, (left, right) in enumerate(ranges):
                crop = strip if (left == 0 and right == vw_full and vw_full <= 512) else strip.crop((left, 0, right, 64))
                vw = max(1, min(right - left, 512))
                bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
                t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
                vt = max(1, (vw + 3) // 4)
                by_bucket[bucket].append((idx, win_i, t_in[0], ori, vt))

    item_paths: list[list[list[int]]] = [[[] for _ in r] for r in item_ranges]
    single_preds: dict[int, str] = {}
    with torch.inference_mode():
        for bucket, group in by_bucket.items():
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().numpy()  # [T, B, C]
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    if len(item_ranges[orig_idx]) == 1:
                        single_preds[orig_idx] = _canonical_greedy_from_logits(logits[:vt, b_i : b_i + 1, :], c2i, i2c)
                    else:
                        item_paths[orig_idx][win_i] = logits[:vt, b_i, :].argmax(axis=-1).tolist()

    preds = [""] * len(items)
    for idx in range(len(items)):
        if idx in single_preds:
            preds[idx] = single_preds[idx]
        else:
            toks = owned_tokens(item_paths[idx], item_ranges[idx])
            preds[idx] = "".join(i2c[t] for t in toks if t in i2c)
    return preds, valid_widths


def batched_predict(
    model: torch.nn.Module,
    items: list[tuple[Path, int, int | None]],
    c2i: dict[str, int],
    i2c: dict[int, str],
    device: torch.device,
    batch_size: int = 64,
) -> list[str]:
    preds, _ = batched_predict_with_widths(model, items, c2i, i2c, device, batch_size=batch_size)
    return preds


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    labels_doc = json.loads(LABELS_2259.read_text(encoding="utf-8"))["labels"]
    label_by_pid = {rec["page_id"]: rec for rec in labels_doc.values()}
    rots_doc = json.loads(ROTATIONS_44.read_text(encoding="utf-8"))["rotations"]
    rot_by_pid = {r["page_id"]: r for r in rots_doc.values() if int(r["fix_rotate_cw_deg"]) != 0}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bundle, _ = load_pinned_v2_recognizer(root=ROOT, device=str(device))
    vocab = json.loads(Path(bundle["assets"]["vocab_2250"]["path"]).read_text(encoding="utf-8"))
    c2i = {c: i + 1 for i, c in enumerate(vocab["characters"])}
    i2c = {v: k for k, v in c2i.items()}

    # 1. Rotate the 44 upright page PNGs on disk so source pages are upright too (idempotent via marker file)
    marker_file = OUT_DIR / "rotation_fix_audit.json"
    if not marker_file.is_file():
        print("[STEP 1] Applying rotation fixes to 44 upright page PNGs and affected crop manifests...", flush=True)
        pages_rotated = 0
        for pid, r in sorted(rot_by_pid.items()):
            p_abs = ROOT / r["upright_png_rel"]
            deg = int(r["fix_rotate_cw_deg"])
            if p_abs.is_file() and deg in (90, 180, 270):
                with Image.open(p_abs) as im:
                    if deg == 90:
                        im_r = im.transpose(Image.Transpose.ROTATE_270)
                    elif deg == 180:
                        im_r = im.transpose(Image.Transpose.ROTATE_180)
                    else:
                        im_r = im.transpose(Image.Transpose.ROTATE_90)
                    im_r.save(p_abs, format="PNG")
                pages_rotated += 1

        manifest_audit: dict[str, Any] = {}
        flipped_img_paths: set[Path] = set()

        for cohort, split, kind, mp in MANIFESTS:
            if not mp.is_file():
                continue
            rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
            base_dir = mp.parent.parent if kind == "packed" else mp.parent

            # For deg==180 pages in phase2_train_fixed, check per-page whether already flipped earlier
            skip_180_pids: set[str] = set()
            if cohort == "phase2" and split == "train":
                by_p180: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in rows:
                    pid = get_page_id(r)
                    if pid in rot_by_pid and int(rot_by_pid[pid]["fix_rotate_cw_deg"]) == 180:
                        by_p180[pid].append(r)
                for pid, plist in by_p180.items():
                    eb = ea = 0
                    for r in plist:
                        ip = resolve_img(r, base_dir)
                        tr = get_truth(r)
                        if not ip or not tr:
                            continue
                        ori = int(r.get("orientation_flag", 0))
                        vw = r.get("valid_width")
                        p0 = batched_predict(model, [(ip, ori, vw)], c2i, i2c, device, batch_size=1)[0]
                        # Evaluate flipped in-memory
                        with Image.open(ip) as im:
                            rgb = im.convert("RGB")
                            vw_i = min(int(vw), rgb.width) if vw else rgb.width
                            st_f = rgb.crop((0, 0, vw_i, rgb.height)).transpose(Image.Transpose.ROTATE_180)
                            bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw_i <= b), 512)
                            t_in, _ = preprocess_crop_per_crop_std(st_f, bucket_width=bucket, valid_width=vw_i)
                            vt = max(1, (vw_i + 3) // 4)
                            with torch.inference_mode():
                                lg = model(t_in.to(device), torch.tensor([ori], device=device), torch.tensor([vt], device=device))[:vt].cpu().numpy()
                            p1 = _canonical_greedy_from_logits(lg, c2i, i2c)
                        eb += _levenshtein(p0, tr)
                        ea += _levenshtein(p1, tr)
                    if eb < ea:
                        skip_180_pids.add(pid)
                        print(f"  [GUARD] Skipping already-flipped 180-deg page {pid} in phase2_train (edits cur={eb} < flip={ea})", flush=True)

            ori_changed = 0
            img_flipped = 0
            touched = 0
            for r in rows:
                pid = get_page_id(r)
                if pid not in rot_by_pid:
                    continue
                deg = int(rot_by_pid[pid]["fix_rotate_cw_deg"])
                if deg == 180 and pid in skip_180_pids:
                    continue
                old_ori = int(r.get("orientation_flag", 0))
                new_ori, needs_flip = transform_rule(deg, old_ori)
                if new_ori != old_ori:
                    r["orientation_flag"] = new_ori
                    if "is_vertical" in r:
                        r["is_vertical"] = bool(new_ori == 1)
                    ori_changed += 1
                if needs_flip:
                    ip = resolve_img(r, base_dir)
                    if ip is not None and ip not in flipped_img_paths:
                        flip_crop_180_preserve_padding(ip, r.get("valid_width"))
                        flipped_img_paths.add(ip)
                    if ip is not None and "image_sha256" in r:
                        r["image_sha256"] = sha256_file(ip)
                    img_flipped += 1
                touched += 1

            if touched > 0:
                tmp_mp = mp.with_suffix(".jsonl.tmp")
                with tmp_mp.open("w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tmp_mp.replace(mp)

            manifest_audit[f"{cohort}_{split}"] = {
                "manifest": str(mp.relative_to(ROOT).as_posix()),
                "total_rows": len(rows),
                "touched_crops": touched,
                "orientation_flag_flipped": ori_changed,
                "crop_images_180_flipped": img_flipped,
                "skipped_already_flipped_180_pages": sorted(skip_180_pids),
            }
            print(f"  [{cohort}_{split}] touched={touched}, ori_flipped={ori_changed}, img_180_flipped={img_flipped}", flush=True)

        audit_doc = {
            "pages_rotated_pngs": pages_rotated,
            "total_rotated_pages": len(rot_by_pid),
            "manifests": manifest_audit,
        }
        marker_file.write_text(json.dumps(audit_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print("[STEP 1] Rotation fixes already applied (found rotation_fix_audit.json); skipping re-apply.", flush=True)

    # 2. Evaluate L2_v09 EMA across ALL 45,144 crops stratified by Rating (1-5) and Handwritten vs Standard!
    print("\n[STEP 2] Evaluating L2_v09 EMA across all 45,144 real menu crops by Rating (1-5) & Handwritten vs Standard...", flush=True)

    def new_stat() -> dict[str, int]:
        return {"crops": 0, "exact": 0, "edits": 0, "chars": 0}

    def add_stat(st: dict[str, int], ed: int, nc: int, is_ex: bool) -> None:
        st["crops"] += 1
        st["exact"] += 1 if is_ex else 0
        st["edits"] += ed
        st["chars"] += nc

    def fmt_stat(st: dict[str, int]) -> dict[str, Any]:
        return {
            "crops": st["crops"],
            "cer_pct": round(100.0 * st["edits"] / max(1, st["chars"]), 2),
            "exact_pct": round(100.0 * st["exact"] / max(1, st["crops"]), 2),
        }

    stats_split: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_rating_all: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_rating_heldout: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_rating_train: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_hw_all: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_hw_heldout: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_hw_train: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_cross_heldout: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_cohort_split: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_width_all: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_width_heldout: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_width_train: dict[str, dict[str, int]] = defaultdict(new_stat)
    stats_cross_width_heldout: dict[str, dict[str, int]] = defaultdict(new_stat)

    total_evaluated = 0
    for cohort, split, kind, mp in MANIFESTS:
        if not mp.is_file():
            continue
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        base_dir = mp.parent.parent if kind == "packed" else mp.parent
        infer_items: list[tuple[Path, int, int | None]] = []
        meta_rows: list[tuple[str, str, bool]] = []  # (truth, rating, is_hw)
        for r in rows:
            ip = resolve_img(r, base_dir)
            tr = get_truth(r)
            if not ip or not tr:
                continue
            pid = get_page_id(r)
            lrec = label_by_pid.get(pid, {})
            rating = str(lrec.get("label") or "unlabeled")
            is_hw = bool(lrec.get("heavily_handwritten", False))
            infer_items.append((ip, int(r.get("orientation_flag", 0)), r.get("valid_width")))
            meta_rows.append((tr, rating, is_hw))

        preds, widths = batched_predict_with_widths(model, infer_items, c2i, i2c, device, batch_size=64)
        for pred, vw_full, (tr, rating, is_hw) in zip(preds, widths, meta_rows):
            ed = _levenshtein(pred, tr)
            nc = len(tr)
            is_ex = pred == tr
            hw_key = "heavily_handwritten" if is_hw else "standard"
            w_key = "gt_512" if vw_full > 512 else "le_512"
            add_stat(stats_split[split], ed, nc, is_ex)
            add_stat(stats_cohort_split[f"{cohort}_{split}"], ed, nc, is_ex)
            add_stat(stats_rating_all[rating], ed, nc, is_ex)
            add_stat(stats_hw_all[hw_key], ed, nc, is_ex)
            add_stat(stats_width_all[w_key], ed, nc, is_ex)
            if split == "train":
                add_stat(stats_rating_train[rating], ed, nc, is_ex)
                add_stat(stats_hw_train[hw_key], ed, nc, is_ex)
                add_stat(stats_width_train[w_key], ed, nc, is_ex)
            else:
                add_stat(stats_split["heldout_val_test"], ed, nc, is_ex)
                add_stat(stats_rating_heldout[rating], ed, nc, is_ex)
                add_stat(stats_hw_heldout[hw_key], ed, nc, is_ex)
                add_stat(stats_width_heldout[w_key], ed, nc, is_ex)
                add_stat(stats_cross_heldout[f"rating_{rating}__{hw_key}"], ed, nc, is_ex)
                add_stat(stats_cross_width_heldout[f"rating_{rating}__{hw_key}__{w_key}"], ed, nc, is_ex)
            total_evaluated += 1
        st_cs = fmt_stat(stats_cohort_split[f"{cohort}_{split}"])
        print(f"  Evaluated {cohort}_{split}: n={st_cs['crops']}, CER={st_cs['cer_pct']:.2f}%, exact={st_cs['exact_pct']:.2f}%", flush=True)

    report = {
        "model": "L2_v09 EMA (batch5_4ep epoch_04)",
        "long_line_routing": "overlap512 (max_width=512, overlap=100)",
        "total_crops_evaluated": total_evaluated,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_split": {k: fmt_stat(v) for k, v in sorted(stats_split.items())},
        "by_cohort_split": {k: fmt_stat(v) for k, v in sorted(stats_cohort_split.items())},
        "heldout_val_test_by_width": {k: fmt_stat(stats_width_heldout[k]) for k in ("le_512", "gt_512") if k in stats_width_heldout},
        "train_by_width": {k: fmt_stat(stats_width_train[k]) for k in ("le_512", "gt_512") if k in stats_width_train},
        "all_by_width": {k: fmt_stat(stats_width_all[k]) for k in ("le_512", "gt_512") if k in stats_width_all},
        "heldout_val_test_by_rating_1_5": {k: fmt_stat(stats_rating_heldout[k]) for k in ("1", "2", "3", "4", "5") if k in stats_rating_heldout},
        "train_by_rating_1_5": {k: fmt_stat(stats_rating_train[k]) for k in ("1", "2", "3", "4", "5") if k in stats_rating_train},
        "all_by_rating_1_5": {k: fmt_stat(stats_rating_all[k]) for k in ("1", "2", "3", "4", "5") if k in stats_rating_all},
        "heldout_val_test_handwritten_vs_standard": {k: fmt_stat(v) for k, v in sorted(stats_hw_heldout.items())},
        "train_handwritten_vs_standard": {k: fmt_stat(v) for k, v in sorted(stats_hw_train.items())},
        "all_handwritten_vs_standard": {k: fmt_stat(v) for k, v in sorted(stats_hw_all.items())},
        "heldout_val_test_rating_x_handwritten": {k: fmt_stat(v) for k, v in sorted(stats_cross_heldout.items())},
        "heldout_val_test_rating_x_handwritten_x_width": {k: fmt_stat(v) for k, v in sorted(stats_cross_width_heldout.items())},
    }
    out_json = OUT_DIR / "category_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== SUMMARY REPORT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
