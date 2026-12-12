#!/usr/bin/env python3
"""Prepare 100%-DBNet / Gold manifests and unified pipeline recipes for L5_v09_dbnet_all165k:
  - Prior 6 R3-5 DBNet-Rebased (Rank 3-5 strictly filtered, in-vocab)
  - Batch 8 R3-5 DBNet-Rebased (in-vocab)
  - Remaining 83 Gold-Polygon R3-5 (in-vocab, 2x)
  - HW2 Gold 86 (real_pixel_gold_aux2d x3 + hw2_other_3ch x2, reused from L5_v08)
  - Cluttered Aux2D Synth 6K (reused from L5_v08)
  - Standing 5.0% verified blank negatives (procedural + real blanks incl. Batch 8 DBNet VLM NOISE)

Outputs:
  outputs/recognition/training_runs/l5_v09_dbnet_all165k_20261212/
    payload/vocab.json
    payload/recipe_l5_v09_smoke.json
    payload/recipe_l5_v09.json
    manifests/{prior6_r35_dbnet,batch8_r35_dbnet,rem83_gold_r35,batch8_dbnet_real_blanks}.jsonl
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402

RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v09_dbnet_all165k_20261212"
V08_DIR = ROOT / "outputs/recognition/training_runs/l5_v08_aux2d_synth6k_20261211"
V04_DIR = ROOT / "outputs/recognition/training_runs/l5_v04_blank_polish_2ep_20261209"
VOCAB_SRC = ROOT / "checkpoints/l5_v08/vocab.json"
INIT_CKPT = ROOT / "checkpoints/l5_v08/epoch_01_with_aux2d_gate.pt"
INIT_SHA = "cccd7b1134471e5f636d74111fe810c2f0daacabd39498abaa09c0c0e7759503"

BUCKETS = (128, 256, 384, 512)


def norm_label(s: str) -> str:
    t = normalize_parentheses(normalize_digits(str(s or "").strip()))
    return t.replace("\uffe5", "\u00a5").replace("\u00b7", "\u30fb").replace("\u5355", "\u5358")


def ctc_min_frames(text: str) -> int:
    if not text:
        return 0
    reps = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return len(text) + reps


def choose_bucket(w: int) -> int:
    for b in BUCKETS:
        if w <= b:
            return b
    return 512


def bucket_one(task: dict[str, Any]) -> dict[str, Any] | None:
    src_p = Path(task["src_abs"])
    dst_p = Path(task["dst_abs"])
    if not src_p.is_file():
        return None
    try:
        with Image.open(src_p) as im:
            rgb = im.convert("RGB")
            w0, h0 = rgb.size
            if w0 < 4 or h0 < 4:
                return None
            if h0 != 64:
                nw = max(1, int(round(w0 * 64.0 / h0)))
                rgb = rgb.resize((nw, 64), Image.Resampling.BILINEAR)
            else:
                nw = w0
            if nw > 512:
                rgb = rgb.resize((512, 64), Image.Resampling.BILINEAR)
                vw = 512
                bkt = 512
            else:
                vw = nw
                bkt = choose_bucket(nw)

            text = task["text"]
            if not task["is_negative"]:
                # Strict CTC feasibility check (stride 4)
                if ctc_min_frames(text) > max(1, vw // 4):
                    return None

            if not dst_p.is_file():
                arr = np.asarray(rgb, dtype=np.uint8)
                if arr.shape[1] < bkt:
                    pad = np.repeat(arr[:, -1:, :], bkt - arr.shape[1], axis=1)
                    arr = np.concatenate([arr, pad], axis=1)
                Image.fromarray(arr).save(dst_p, format="PNG", compress_level=1)

            return {
                "schema_version": "recognition_manifest_v1",
                "record_id": task["record_id"],
                "original_text": text,
                "canonical_text": text,
                "image_rel": str(dst_p.resolve()),
                "image_sha256": "",
                "native_width": vw,
                "native_height": 64,
                "physical_width": bkt,
                "physical_height": 64,
                "valid_width": vw,
                "bucket": bkt,
                "orientation_flag": int(task["orientation_flag"]),
                "split": "train",
                "source": task["source"],
                "parent_id": task["parent_id"],
                "provider": task["provider"],
                "stream": task["stream"],
                "aug_mode": "none" if task["is_negative"] else "very_mild",
                "kl_mask": False,
                "is_negative": bool(task["is_negative"]),
                "negative_verified": bool(task["is_negative"]),
                "negative_verification_source": task.get("neg_src"),
            }
    except Exception:
        return None


def main() -> int:
    t0 = time.perf_counter()
    (RUN_DIR / "payload").mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "manifests").mkdir(parents=True, exist_ok=True)
    img_root = RUN_DIR / "images/bucketed"
    img_root.mkdir(parents=True, exist_ok=True)

    shutil.copy2(VOCAB_SRC, RUN_DIR / "payload/vocab.json")
    vocab_set = set(json.loads(VOCAB_SRC.read_text(encoding="utf-8"))["characters"])

    # Build strict Rank 3-5 map to filter out any Rank 1-2 rows in prior_r35
    rank_by_pid: dict[str, str] = {}
    for mf in (
        "menu_2259_manual_labels.json",
        "menu_batch6_manual_labels.json",
        "menu_batch7_manual_labels.json",
        "menu_batch8_hi10_manual_labels.json",
        "menu_remaining_unranked_manual_labels.json",
    ):
        d = json.loads((ROOT / "reviews" / mf).read_text(encoding="utf-8")).get("labels", {})
        for k, v in d.items():
            lbl = str(v.get("label", "")).strip()
            if lbl in {"1", "2", "3", "4", "5"}:
                for cand in (k, k.split("__", 1)[-1], str(v.get("page_id", ""))):
                    if cand:
                        rank_by_pid[cand] = lbl

    def is_in_vocab(t: str) -> bool:
        return bool(t) and all((ch in vocab_set or ch.isspace()) for ch in t)

    def build_stream(
        stream_name: str,
        raw_rows: list[dict[str, Any]],
        out_jsonl: Path,
        *,
        is_negative: bool = False,
        neg_src: str | None = None,
        require_r35: bool = False,
    ) -> int:
        sub_dir = img_root / stream_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        seen = set()
        for r in raw_rows:
            cid = str(r["crop_id"])
            if cid in seen:
                continue
            if require_r35:
                rk = rank_by_pid.get(str(r.get("page_id") or ""), rank_by_pid.get(str(r.get("source_menu") or ""), ""))
                if rk not in {"3", "4", "5"}:
                    continue
            txt = "" if is_negative else norm_label(r.get("text") or r.get("final_text") or "")
            if not is_negative and (not is_in_vocab(txt) or "\n" in txt or "\\n" in txt):
                continue
            src_abs = r.get("image_path") or r.get("ctc_abs") or ""
            if not src_abs:
                continue
            seen.add(cid)
            h_name = hashlib.sha1(cid.encode("utf-8")).hexdigest()[:16]
            tasks.append({
                "record_id": f"{stream_name}__{cid}",
                "src_abs": str(src_abs),
                "dst_abs": str((sub_dir / f"{h_name}.png").resolve()),
                "text": txt,
                "orientation_flag": int(r.get("orientation_flag", 1 if r.get("is_vertical") else 0)),
                "source": stream_name,
                "parent_id": str(r.get("page_id") or r.get("source_menu") or cid),
                "provider": stream_name,
                "stream": stream_name,
                "is_negative": is_negative,
                "neg_src": neg_src,
            })

        with ThreadPoolExecutor(max_workers=12) as pool:
            recs = [x for x in pool.map(bucket_one, tasks) if x is not None]
        out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n", encoding="utf-8")
        print(f"[STREAM] {stream_name:24s}: raw={len(raw_rows):6d} -> kept_bucketed={len(recs):6d} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return len(recs)

    # 1. Prior 6 R3-5 DBNet-Rebased (zero-VLM auto-accepted)
    pr_rows = [json.loads(ln) for ln in (ROOT / "data/processed/recognition/prior_r35_dbnet_rebased_20261211/rebased_auto_accepted.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_pr = build_stream("prior6_r35_dbnet", pr_rows, RUN_DIR / "manifests/prior6_r35_dbnet.jsonl", require_r35=True)

    # 2. Batch 8 R3-5 DBNet-Rebased (merged zero-VLM + VLM OK)
    b8_rows = [json.loads(ln) for ln in (ROOT / "data/processed/recognition/batch8_r35_dbnet_rebased_20261211/batch8_r35_dbnet_merged_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_b8 = build_stream("batch8_r35_dbnet", b8_rows, RUN_DIR / "manifests/batch8_r35_dbnet.jsonl")

    # 3. Remaining 83 Gold-Polygon R3-5 (merged 3-teacher + VLM OK)
    rem_rows = [json.loads(ln) for ln in (ROOT / "data/processed/recognition/remaining_real_r35_dbnet_20261211/remaining_83_gold_merged_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_rem = build_stream("rem83_gold_r35", rem_rows, RUN_DIR / "manifests/rem83_gold_r35.jsonl")

    # 4. Batch 8 DBNet VLM-verified NOISE crops as real blank negatives
    b8_vlm_dir = ROOT / "data/processed/recognition/batch8_r35_dbnet_rebased_20261211"
    b8_noise_rows = []
    for ln in (b8_vlm_dir / "vlm_conflicts/labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("status") == "NOISE":
            ctc_rel = str(r["ctc_crop"]).replace("../", "")
            r["ctc_abs"] = str((b8_vlm_dir / ctc_rel).resolve())
            b8_noise_rows.append(r)
    n_b8_noise = build_stream(
        "b8_dbnet_noise_blank",
        b8_noise_rows,
        RUN_DIR / "manifests/b8_dbnet_noise_blank.jsonl",
        is_negative=True,
        neg_src="batch8_dbnet_vlm_noise",
    )

    # Compute exact 5.0% blank negative counts for full recipe
    pos_total = n_pr + n_b8 + (n_rem * 2) + 3369 + 3506 + 6000
    neg_total = int(round(pos_total * 0.05 / 0.95))
    neg_proc = neg_total // 2
    neg_real_b8 = min(n_b8_noise * 2, neg_total // 4)
    neg_real_prev = neg_total - neg_proc - neg_real_b8

    full_recipe = {
        "name": "l5_v09_dbnet_all165k",
        "schema_version": "recognition_manifest_v1",
        "render_jobs": [],
        "assemble_jobs": [
            {
                "name": "l5_v09_dbnet_mix",
                "seed": 202612129,
                "out_manifest": "manifests/train_combined.jsonl",
                "out_audit": "manifests/train_assemble_audit.json",
                "inputs": [
                    {"manifest": "manifests/prior6_r35_dbnet.jsonl", "target_count": n_pr, "stream": "prior6_r35_dbnet"},
                    {"manifest": "manifests/batch8_r35_dbnet.jsonl", "target_count": n_b8, "stream": "batch8_r35_dbnet"},
                    {"manifest": "manifests/rem83_gold_r35.jsonl", "target_count": n_rem * 2, "stream": "rem83_gold_r35"},
                    {"manifest": str(V08_DIR / "manifests/real_pixel_gold_aux2d_rebased.jsonl"), "target_count": 3369, "stream": "real_pixel_gold_aux2d"},
                    {"manifest": str(V08_DIR / "manifests/hw2_other_3ch_rebased.jsonl"), "target_count": 3506, "stream": "hw2_other_3ch"},
                    {"manifest": str(V08_DIR / "manifests/aux2d_synth_6k.jsonl"), "target_count": 6000, "stream": "aux2d_cluttered_synth"},
                    {"manifest": str(V04_DIR / "manifests/proc_blanks_reuse.jsonl"), "target_count": neg_proc, "stream": "proc_blank_negative", "kl_mask": False},
                    {"manifest": "manifests/b8_dbnet_noise_blank.jsonl", "target_count": neg_real_b8, "stream": "b8_dbnet_noise_blank", "kl_mask": False},
                    {"manifest": str(V04_DIR / "manifests/real_blanks_enriched.jsonl"), "target_count": neg_real_prev, "stream": "real_blank_negative", "kl_mask": False},
                ],
            }
        ],
        "stages": [
            {
                "stage_name": "l5_v09_dbnet_all165k",
                "arch_name": "l5_mnv4m_h4_conformer2_aux2d_gate",
                "source_ckpt": str(INIT_CKPT),
                "source_key": "ema",
                "expected_source_sha": INIT_SHA,
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/train_combined.jsonl",
                "val_manifest": str(V08_DIR / "manifests/val_3ch.jsonl"),
                "early_stop_patience": 2,
                "out_dir": "checkpoints/l5_v09_dbnet",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 3,
                "batch_size": 32,
                "warmup_steps": 300,
                "module_lrs": {
                    "encoder": 3.0e-05,
                    "projection": 3.0e-05,
                    "condition": 3.0e-05,
                    "temporal": 3.0e-05,
                    "recurrent": 3.0e-05,
                    "classifier": 3.0e-05,
                    "aux_spatial": 5.0e-04,
                },
                "default_lr": 5.0e-04,
                "min_lr_ratio": 0.1,
                "weight_decay": 1.0e-04,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "aux_spatial_loss_weight": 0.5,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.01,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "mask_dropout_prob": 0.0,
                "num_workers": 4,
                "seed": 202612129,
                "preflight_strict": True,
                "audit_scope": "full",
            }
        ],
    }

    smoke_recipe = json.loads(json.dumps(full_recipe))
    smoke_recipe["name"] = "l5_v09_dbnet_smoke"
    smoke_recipe["assemble_jobs"][0]["name"] = "l5_v09_smoke_mix"
    smoke_recipe["assemble_jobs"][0]["out_manifest"] = "manifests/smoke_combined.jsonl"
    smoke_recipe["assemble_jobs"][0]["out_audit"] = "manifests/smoke_assemble_audit.json"
    smoke_recipe["assemble_jobs"][0]["inputs"] = [
        {"manifest": "manifests/prior6_r35_dbnet.jsonl", "target_count": 100, "stream": "prior6_r35_dbnet"},
        {"manifest": "manifests/batch8_r35_dbnet.jsonl", "target_count": 100, "stream": "batch8_r35_dbnet"},
        {"manifest": "manifests/rem83_gold_r35.jsonl", "target_count": 40, "stream": "rem83_gold_r35"},
        {"manifest": str(V08_DIR / "manifests/real_pixel_gold_aux2d_rebased.jsonl"), "target_count": 32, "stream": "real_pixel_gold_aux2d"},
        {"manifest": str(V08_DIR / "manifests/aux2d_synth_6k.jsonl"), "target_count": 32, "stream": "aux2d_cluttered_synth"},
        {"manifest": str(V04_DIR / "manifests/proc_blanks_reuse.jsonl"), "target_count": 8, "stream": "proc_blank_negative", "kl_mask": False},
        {"manifest": "manifests/b8_dbnet_noise_blank.jsonl", "target_count": 8, "stream": "b8_dbnet_noise_blank", "kl_mask": False},
    ]
    smoke_recipe["stages"][0]["stage_name"] = "l5_v09_smoke"
    smoke_recipe["stages"][0]["rendered_manifest"] = "manifests/smoke_combined.jsonl"
    smoke_recipe["stages"][0]["out_dir"] = "checkpoints/smoke"
    smoke_recipe["stages"][0]["epochs"] = 1
    smoke_recipe["stages"][0]["warmup_steps"] = 2

    (RUN_DIR / "payload/recipe_l5_v09.json").write_text(json.dumps(full_recipe, indent=2), encoding="utf-8")
    (RUN_DIR / "payload/recipe_l5_v09_smoke.json").write_text(json.dumps(smoke_recipe, indent=2), encoding="utf-8")
    print(f"[DONE] Prepared L5_v09 recipes: pos={pos_total}, neg={neg_total} ({100.0*neg_total/(pos_total+neg_total):.2f}%), total={pos_total+neg_total} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
