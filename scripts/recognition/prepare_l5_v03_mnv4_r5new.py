#!/usr/bin/env python3
"""Prepare L5_v03 training run: merge newly VLM-labeled Rank-5 MNv4 train OK crops
into the L5_v02 clean training mix and write the 5-epoch recipe (1e-5 backbone, 3e-4 head).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import bucket_image

L5_V02_RUN = ROOT / "outputs/recognition/training_runs/l5_v02_polish_4ep_20261208"
NEW_VLM_ROOT = ROOT / "data/processed/recognition/r5_mnv4_new_and_conflicted_20261209"
OUT_RUN = ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209"
L5_V02_CKPT = ROOT / "checkpoints/l5_v02/epoch_04.pt"
L5_V02_CKPT_SHA = "90b9c9af6332c6d4852a53df0590553de742b1dcb8eef297412c5e63f1254838"


def min_ctc_frames(text: str) -> int:
    if not text:
        return 0
    repeats = sum(1 for a, b in zip(text, text[1:]) if a == b)
    return len(text) + repeats


def main() -> None:
    t0 = time.perf_counter()
    manifests_dir = OUT_RUN / "manifests"
    payload_dir = OUT_RUN / "payload"
    bucketed_dir = OUT_RUN / "images/r5_mnv4_bucketed"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)
    bucketed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy reusable manifests & vocab from L5_v02
    for fname in (
        "b8_1x_clean.jsonl",
        "prior_1x_clean.jsonl",
        "synth_pos_reuse.jsonl",
        "proc_blanks_reuse.jsonl",
        "real_blanks_reuse.jsonl",
        "val_eval.jsonl",
    ):
        shutil.copyfile(L5_V02_RUN / "manifests" / fname, manifests_dir / fname)
    shutil.copyfile(L5_V02_RUN / "payload/vocab.json", payload_dir / "vocab.json")

    vocab_obj = json.loads((payload_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_chars = set(vocab_obj["characters"])

    # 2. Load new Rank-5 MNv4 VLM train OK rows
    crop_meta: dict[str, dict[str, Any]] = {}
    for line in (NEW_VLM_ROOT / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            crop_meta[r["crop_id"]] = r

    candidates: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    dropped = {"non_train": 0, "non_ok": 0, "empty": 0, "oov": 0, "missing_file": 0, "infeasible_ctc": 0}
    for line in (NEW_VLM_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        m = crop_meta.get(r["crop_id"], {})
        sp = r.get("split") or m.get("split", "")
        if sp != "train":
            dropped["non_train"] += 1
            continue
        if r.get("status") != "OK":
            dropped["non_ok"] += 1
            continue
        orig_txt = str(r.get("text") or "").strip()
        canon_txt = normalize_digits(normalize_parentheses(orig_txt)).strip()
        if not canon_txt:
            dropped["empty"] += 1
            continue
        if any(ch not in vocab_chars for ch in canon_txt):
            dropped["oov"] += 1
            continue
        ctc_rel = r.get("ctc_crop") or m.get("ctc_crop", "")
        ctc_path = NEW_VLM_ROOT / ctc_rel
        if not ctc_path.is_file():
            dropped["missing_file"] += 1
            continue
        candidates.append((r, m, canon_txt))

    print(f"[FILTER] Eligible new train OK candidates: {len(candidates)} | dropped={dropped}", flush=True)

    def bucket_one(item: tuple[dict[str, Any], dict[str, Any], str]) -> dict[str, Any] | None:
        r, m, canon_txt = item
        cid = r["crop_id"]
        ctc_path = NEW_VLM_ROOT / (r.get("ctc_crop") or m["ctc_crop"])
        with Image.open(ctc_path) as im:
            rgb = im.convert("RGB")
            native_w, native_h = rgb.size
            if native_h != 64:
                new_w = max(8, int(round(native_w * (64.0 / max(1, native_h)))))
                rgb = rgb.resize((new_w, 64), Image.Resampling.BICUBIC)
                native_w, native_h = rgb.size
            if native_w > 512:
                rgb = rgb.resize((512, 64), Image.Resampling.BICUBIC)
                native_w = 512
            fitted, bmeta = bucket_image(rgb, max_width=512)
        in_len = int(bmeta["input_length"])
        if in_len < min_ctc_frames(canon_txt):
            return None
        bkt = int(bmeta["canvas"])
        out_png = bucketed_dir / f"{cid}_{bkt}.png"
        fitted.save(out_png, compress_level=1)
        is_hw = bool(m.get("hw", False))
        stream = "r5_mnv4_new_hw" if is_hw else "r5_mnv4_new_std"
        return {
            "schema_version": "recognition_manifest_v1",
            "record_id": f"{cid}__c0",
            "original_text": str(r.get("text") or "").strip(),
            "canonical_text": canon_txt,
            "image_rel": str(out_png),
            "image_sha256": "",
            "native_width": native_w,
            "native_height": 64,
            "physical_width": bkt,
            "physical_height": 64,
            "valid_width": int(bmeta["valid_width"]),
            "bucket": bkt,
            "orientation_flag": int(r.get("orientation_flag", m.get("orientation_flag", 0))),
            "split": "train",
            "source": stream,
            "parent_id": str(r.get("source_menu") or m.get("source_menu") or cid),
            "provider": "r5_mnv4_vlm_20261209",
            "stream": stream,
            "aug_mode": "none",
            "kl_mask": False,
            "is_negative": False,
            "negative_verified": False,
            "negative_verification_source": "",
        }

    new_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(bucket_one, c) for c in candidates]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                dropped["infeasible_ctc"] += 1
            else:
                new_rows.append(res)
            done += 1
            if done % 8000 == 0 or done == len(candidates):
                print(f"[BUCKET] {done}/{len(candidates)} | kept={len(new_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    new_rows.sort(key=lambda x: x["record_id"])
    new_manifest = manifests_dir / "r5_mnv4_new_train_ok.jsonl"
    with new_manifest.open("w", encoding="utf-8") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_new = len(new_rows)
    n_pos = 47781 + 63164 + 60000 + n_new
    # Standing 5.0% verified blank negatives: n_neg / (n_pos + n_neg) = 0.05
    n_neg_total = int(round(n_pos * 0.05 / 0.95))
    n_real_blanks = 2024
    n_proc_blanks = n_neg_total - n_real_blanks

    recipe = {
        "name": "l5_v03_mnv4_r5new_5ep",
        "schema_version": "recognition_manifest_v1",
        "assemble_jobs": [
            {
                "name": "l5_v03_epoch_mix",
                "out_manifest": "manifests/l5_v03_combined.jsonl",
                "out_audit": "manifests/l5_v03_assemble_audit.json",
                "seed": 202612091,
                "inputs": [
                    {"manifest": "manifests/b8_1x_clean.jsonl", "target_count": 47781},
                    {"manifest": "manifests/prior_1x_clean.jsonl", "target_count": 63164},
                    {"manifest": "manifests/r5_mnv4_new_train_ok.jsonl", "target_count": n_new},
                    {"manifest": "manifests/synth_pos_reuse.jsonl", "target_count": 60000},
                    {
                        "manifest": "manifests/proc_blanks_reuse.jsonl",
                        "target_count": n_proc_blanks,
                        "stream": "proc_blank_negative",
                        "kl_mask": False,
                    },
                    {
                        "manifest": "manifests/real_blanks_reuse.jsonl",
                        "target_count": n_real_blanks,
                        "stream": "real_blank_negative",
                        "kl_mask": False,
                    },
                ],
            }
        ],
        "stages": [
            {
                "stage_name": "l5_v03_mnv4_r5new_5ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": str(L5_V02_CKPT),
                "source_key": "ema",
                "expected_source_sha": L5_V02_CKPT_SHA,
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/l5_v03_combined.jsonl",
                "val_manifest": "manifests/val_eval.jsonl",
                "early_stop_patience": 3,
                "out_dir": "checkpoints/r5new_5ep",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 5,
                "batch_size": 32,
                "warmup_steps": 200,
                "module_lrs": {
                    "encoder": 1e-05,
                    "projection": 3e-04,
                    "condition": 3e-04,
                    "temporal": 3e-04,
                    "recurrent": 3e-04,
                    "classifier": 3e-04,
                },
                "default_lr": 3e-04,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.0001,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612091,
                "preflight_strict": True,
                "audit_scope": "full",
            }
        ],
    }
    recipe_path = manifests_dir / "l5_v03_mnv4_r5new_5ep_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] n_new={n_new} | n_pos={n_pos} | n_neg={n_neg_total} ({100*n_neg_total/(n_pos+n_neg_total):.2f}%) | "
        f"dropped={dropped} | recipe={recipe_path} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
