#!/usr/bin/env python3
"""Apply manual >80% CER keep/quarantine + rotation fixes to Clean Held-Out v2 -> Clean Held-Out v3,
and re-evaluate L4_v15 (epoch_02 EMA + Adaptive CharLM v4) on Clean Held-Out v3.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_lineage_checkpoint import DEFAULT_VOCAB, _levenshtein, load_arm_arch  # noqa: E402
from scripts.recognition.serve_high_cer_crop_selector import resolve_moved_path  # noqa: E402
from src.deployment.stage4_v2_export import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std  # noqa: E402
from src.recognition.canonical_ctc import fold_parenthesis_logits  # noqa: E402
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config  # noqa: E402
from src.recognition.label_normalization import normalize_digits, normalize_parentheses  # noqa: E402
from src.recognition.long_line_inference import stitch_window_logps, window_ranges  # noqa: E402

CLEAN_V2 = ROOT / "data/processed/recognition/clean_heldout_v2_20261201/clean_heldout_v2.jsonl"
CANDS_PATH = ROOT / "outputs/recognition/curation/high_cer_gt80_l4v15_20261203/candidates.json"
KEPT_PATH = ROOT / "reviews/high_cer_gt80_l4v15_kept_20261203.json"
ROT_PATH = ROOT / "reviews/high_cer_gt80_l4v15_rotations_20261203.json"
OUT_V3_DIR = ROOT / "data/processed/recognition/clean_heldout_v3_20261203"
CKPT = ROOT / "checkpoints/l4_v15/epoch_02.pt"
CHAR_LM_V4 = ROOT / "data/processed/lexicon/char_lm_4g_v4_2326.json.gz"


def build_clean_v3() -> tuple[Path, dict[str, Any]]:
    cands = json.loads(CANDS_PATH.read_text(encoding="utf-8"))["candidates"]
    cand_ids = {c["crop_id"] for c in cands}
    kept_ids = set(json.loads(KEPT_PATH.read_text(encoding="utf-8"))["kept_crop_ids"])
    rot_map: dict[str, int] = {
        k: int(v)
        for k, v in (json.loads(ROT_PATH.read_text(encoding="utf-8")).get("rotations_cw_deg") or {}).items()
        if int(v) in (90, 180, 270)
    }
    quarantine_ids = cand_ids - kept_ids

    OUT_V3_DIR.mkdir(parents=True, exist_ok=True)
    rot_img_dir = OUT_V3_DIR / "rotated_crops"
    rot_img_dir.mkdir(parents=True, exist_ok=True)

    v3_rows: list[dict[str, Any]] = []
    quarantined_rows: list[dict[str, Any]] = []
    rotated_count = 0

    for line in CLEAN_V2.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cid = str(r.get("crop_id") or "")
        if cid in quarantine_ids:
            quarantined_rows.append({**r, "quarantine_reason": "manual_gt80_cer_unselected_20261203"})
            continue

        new_r = dict(r)
        if cid in rot_map:
            cw_deg = rot_map[cid]
            src_img = resolve_moved_path(str(r.get("image_abs") or ""))
            dst_img = rot_img_dir / f"{cid}_rot{cw_deg}.png"
            with Image.open(src_img) as im:
                rgb = im.convert("RGB")
                # PIL.Image.rotate uses CCW degrees -> -cw_deg for CW rotation
                rot_im = rgb.rotate(-cw_deg, expand=True)
                if rot_im.height != 64:
                    nw = max(8, int(round(rot_im.width * 64.0 / max(1, rot_im.height))))
                    rot_im = rot_im.resize((nw, 64), Image.Resampling.BICUBIC)
                rot_im.save(dst_img)
            new_r["image_abs"] = str(dst_img)
            new_r["width"] = rot_im.width
            new_r["manual_rotation_cw_deg"] = cw_deg
            rotated_count += 1
        v3_rows.append(new_r)

    v3_jsonl = OUT_V3_DIR / "clean_heldout_v3.jsonl"
    q_jsonl = OUT_V3_DIR / "quarantined_gt80_cer.jsonl"
    v3_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v3_rows) + "\n", encoding="utf-8")
    q_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in quarantined_rows) + "\n", encoding="utf-8")

    summary = {
        "source_v2_rows": len(v3_rows) + len(quarantined_rows),
        "clean_v3_rows": len(v3_rows),
        "quarantined_rows": len(quarantined_rows),
        "quarantined_by_rank": dict(Counter(f"R{r.get('rating')}" for r in quarantined_rows)),
        "rotated_crops": rotated_count,
        "v3_manifest": str(v3_jsonl),
        "quarantine_manifest": str(q_jsonl),
    }
    (OUT_V3_DIR / "cleanup_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return v3_jsonl, summary


@torch.no_grad()
def eval_on_v3(v3_jsonl: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, c2i, i2c = load_arm_arch(CKPT, "ema", DEFAULT_VOCAB, "l4_h4_conformer2", dev)
    lm_v4 = ImmutableCharNGramLM.load_gz(CHAR_LM_V4)
    cfg = DecodeConfig(
        mode="beam4g_dn",
        alpha_lm=0.30,
        beam_width=5,
        topk_t=6,
        digit_neutral=True,
        routing="r1_short_greedy",
        short_greedy_max_chars=2,
        adaptive_confidence=True,
    )

    rows = [json.loads(l) for l in v3_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = {b: [] for b in V2_RECOGNIZER_BUCKETS}
    item_ranges: list[list[tuple[int, int]]] = []
    for idx, r in enumerate(rows):
        with Image.open(resolve_moved_path(r["image_abs"])) as im:
            rgb = im.convert("RGB")
            if rgb.height != 64:
                nw = max(8, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
        w = rgb.width
        ori = int(r.get("orientation_flag", 0))
        ranges = window_ranges(w, max_width=512, overlap=100) if w > 512 else [(0, w)]
        item_ranges.append(ranges)
        for win_i, (left, right) in enumerate(ranges):
            crop = rgb if (left == 0 and right == w and w <= 512) else rgb.crop((left, 0, right, 64))
            vw = max(1, min(right - left, 512))
            bucket = next((b for b in V2_RECOGNIZER_BUCKETS if vw <= b), 512)
            t_in, _ = preprocess_crop_per_crop_std(crop, bucket_width=bucket, valid_width=vw)
            vt = max(1, (vw + 3) // 4)
            by_bucket[bucket].append((idx, win_i, t_in[0], ori, vt))

    item_logps: list[list[torch.Tensor | None]] = [[None for _ in r] for r in item_ranges]
    with torch.inference_mode():
        for bucket in V2_RECOGNIZER_BUCKETS:
            group = by_bucket[bucket]
            for s in range(0, len(group), 64):
                chunk = group[s : s + 64]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(dev)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=dev)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=dev)
                logits = model(xs, oris, vts).detach().cpu().float()
                folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    item_logps[orig_idx][win_i] = F.log_softmax(folded[:vt, b_i, :], dim=-1)

    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"crops": 0, "exact": 0, "edits": 0, "chars": 0})
    rot_exact = 0
    rot_total = 0
    rot_edits = 0
    rot_chars = 0
    for i, r in enumerate(rows):
        stitched = stitch_window_logps([x for x in item_logps[i] if x is not None], item_ranges[i])
        pred = normalize_digits(normalize_parentheses(str(decode_with_config(stitched, i2c, cfg, lm=lm_v4)["text"]))).strip()
        gt = normalize_digits(normalize_parentheses(str(r["text"]))).strip()
        ed = _levenshtein(gt, pred)
        ex = int(pred == gt)
        rat = str(r.get("rating", ""))
        hw = "hw" if r.get("is_hw") else "std"
        keys = ["overall"]
        if rat in ("3", "4", "5"):
            keys.append(f"R{rat}_{hw}")
            keys.append(f"R{rat}_all")
        for k in keys:
            b = buckets[k]
            b["crops"] += 1
            b["exact"] += ex
            b["edits"] += ed
            b["chars"] += len(gt)
        if r.get("manual_rotation_cw_deg"):
            rot_total += 1
            rot_exact += ex
            rot_edits += ed
            rot_chars += len(gt)

    metrics = {
        k: {
            "crops": b["crops"],
            "cer_pct": round(100.0 * b["edits"] / max(1, b["chars"]), 3),
            "exact_pct": round(100.0 * b["exact"] / max(1, b["crops"]), 3),
        }
        for k, b in sorted(buckets.items())
    }
    metrics["rotated_47_after_fix"] = {
        "crops": rot_total,
        "cer_pct": round(100.0 * rot_edits / max(1, rot_chars), 3),
        "exact_pct": round(100.0 * rot_exact / max(1, rot_total), 3),
    }
    res = {"elapsed_sec": round(time.perf_counter() - t0, 2), "metrics": metrics}
    (OUT_V3_DIR / "l4_v15_eval_v3.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> int:
    v3_jsonl, summary = build_clean_v3()
    print("CLEANUP_SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
    ev = eval_on_v3(v3_jsonl)
    print("EVAL_V3:", json.dumps(ev, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
