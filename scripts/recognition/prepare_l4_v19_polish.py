#!/usr/bin/env python3
"""Prepare the L4_v19 2-epoch low-LR polish run starting from promoted champion checkpoints/l4_v18/epoch_05.pt.

Removes every multiline crop quarantined by `audit_multiline_all_real_crops.py` from both
Batch 8 and Prior Real Replay (Batches 1-7), reuses already-rendered L4_v16 bucketed real
images and synthetic replay strips (zero re-rendering), preserves 5.0% verified blanks,
and writes `l4_v19_polish_recipe.json` (2 epochs, encoder=1e-5, head=3e-5).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.checkpointing import sha256_file
from src.recognition.manifest_schema import SCHEMA_VERSION

V16_DIR = ROOT / "outputs/recognition/training_runs/l4_v16_batch8_20261206"
V18_CKPT = ROOT / "checkpoints/l4_v18/epoch_05.pt"
V18_VOCAB = ROOT / "checkpoints/l4_v18/vocab.json"
QUAR_JSONL = ROOT / "data/processed/recognition/multiline_cleaning_all_real_20261206/quarantined_multiline_all_real.jsonl"
RUN_DIR = ROOT / "outputs/recognition/training_runs/l4_v19_polish_20261206"


def main() -> int:
    if not QUAR_JSONL.is_file():
        raise FileNotFoundError(f"Missing multiline quarantine file: {QUAR_JSONL}")

    quar_cids: set[str] = set()
    for ln in QUAR_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            quar_cids.add(str(json.loads(ln)["crop_id"]))

    payload_dir = RUN_DIR / "payload"
    manifests_dir = RUN_DIR / "manifests"
    for d in (payload_dir, manifests_dir, RUN_DIR / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(V18_VOCAB, payload_dir / "vocab.json")
    src_sha = sha256_file(V18_CKPT)

    # 1. Deduplicate Batch 8 to 1x clean single-line replay (using c0 original/masked copy, mild/very_mild aug preserved on copies if desired -> 1x clean replay)
    b8_all = [json.loads(l) for l in (V16_DIR / "manifests/b8_weighted_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b8_1x: list[dict[str, Any]] = []
    seen_b8: set[str] = set()
    dropped = Counter()
    for r in b8_all:
        base_cid = str(r["record_id"]).rsplit("__c", 1)[0]
        if base_cid in seen_b8:
            continue
        seen_b8.add(base_cid)
        if base_cid in quar_cids:
            dropped["batch8_multiline"] += 1
            continue
        b8_1x.append(r)

    # 2. Filter Prior Real Replay (1x) removing any quarantined multiline crops
    prior_all = [json.loads(l) for l in (V16_DIR / "manifests/prior_real_replay.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prior_clean: list[dict[str, Any]] = []
    for r in prior_all:
        rid = str(r["record_id"])
        cid = rid.split("__", 1)[-1] if "__" in rid else rid
        if cid in quar_cids:
            dropped["prior_multiline"] += 1
            continue
        prior_clean.append(r)

    # 3. Reuse already-rendered Stage B synthetic strips & real blanks from L4_v16 (rewrite relative image_rel -> absolute paths!)
    def absolutize_images(src_manifest: Path, v16_images_root: Path) -> list[dict[str, Any]]:
        out = []
        for ln in src_manifest.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = Path(r["image_rel"])
            if not p.is_absolute():
                p = (v16_images_root / p).resolve()
            r["image_rel"] = str(p)
            out.append(r)
        return out

    sb_synth = absolutize_images(V16_DIR / "manifests/stage_b_rendered.jsonl", V16_DIR / "images")
    real_blanks = absolutize_images(V16_DIR / "manifests/real_blanks_train.jsonl", V16_DIR / "images")
    val_eval = absolutize_images(V16_DIR / "manifests/val_eval.jsonl", V16_DIR / "images")

    synth_pos = [r for r in sb_synth if not bool(r.get("is_negative", False))]
    proc_blanks = [r for r in sb_synth if bool(r.get("is_negative", False))]

    # Exact 5.0% standing verified blanks
    total_pos = len(b8_1x) + len(prior_clean) + len(synth_pos)
    neg_target = int(round(total_pos * 0.05 / 0.95))
    real_neg_n = min(len(real_blanks) * 4, neg_target // 2)
    proc_neg_n = neg_target - real_neg_n

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(manifests_dir / "b8_1x_clean.jsonl", b8_1x)
    write_jsonl(manifests_dir / "prior_1x_clean.jsonl", prior_clean)
    write_jsonl(manifests_dir / "synth_pos_reuse.jsonl", synth_pos)
    write_jsonl(manifests_dir / "proc_blanks_reuse.jsonl", proc_blanks)
    write_jsonl(manifests_dir / "real_blanks_reuse.jsonl", real_blanks)
    write_jsonl(manifests_dir / "val_eval.jsonl", val_eval)

    recipe = {
        "name": "l4_v19_polish_2ep",
        "schema_version": SCHEMA_VERSION,
        "assemble_jobs": [
            {
                "name": "polish_epoch_mix",
                "out_manifest": "manifests/polish_combined.jsonl",
                "out_audit": "manifests/polish_assemble_audit.json",
                "seed": 202612069,
                "inputs": [
                    {"manifest": "manifests/b8_1x_clean.jsonl", "target_count": len(b8_1x)},
                    {"manifest": "manifests/prior_1x_clean.jsonl", "target_count": len(prior_clean)},
                    {"manifest": "manifests/synth_pos_reuse.jsonl", "target_count": len(synth_pos)},
                    {"manifest": "manifests/proc_blanks_reuse.jsonl", "target_count": proc_neg_n},
                    {"manifest": "manifests/real_blanks_reuse.jsonl", "target_count": real_neg_n, "stream": "real_blank_negative", "kl_mask": False},
                ],
            }
        ],
        "stages": [
            {
                "stage_name": "polish_2ep",
                "arch_name": "l4_h4_conformer2",
                "source_ckpt": str(V18_CKPT.resolve()),
                "source_key": "ema",
                "expected_source_sha": src_sha,
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/polish_combined.jsonl",
                "val_manifest": "manifests/val_eval.jsonl",
                "early_stop_patience": 3,
                "out_dir": "checkpoints/polish_2ep",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 2,
                "batch_size": 32,
                "warmup_steps": 150,
                "module_lrs": {
                    "encoder": 1e-5,
                    "projection": 3e-5,
                    "condition": 3e-5,
                    "temporal": 3e-5,
                    "recurrent": 3e-5,
                    "classifier": 3e-5,
                },
                "default_lr": 3e-5,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612069,
                "preflight_strict": True,
                "audit_scope": "full",
            }
        ],
    }
    (manifests_dir / "l4_v19_polish_recipe.json").write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "run_dir": str(RUN_DIR),
        "source_ckpt": str(V18_CKPT),
        "quarantined_multiline_ids_loaded": len(quar_cids),
        "dropped_from_training": dict(dropped),
        "b8_1x_clean": len(b8_1x),
        "prior_1x_clean": len(prior_clean),
        "synth_pos_reuse": len(synth_pos),
        "verified_blanks_5pct": neg_target,
        "polish_epoch_total": total_pos + neg_target,
        "lrs": {"encoder": 1e-5, "head": 3e-5},
        "epochs": 2,
    }
    (manifests_dir / "l4_v19_prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
