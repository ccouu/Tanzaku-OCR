"""Local RTX 3070 FP32 canonical greedy PRIMARY evaluator & HTML review generator for `l2_magazine_ppv6_real40_2x_full4`.

Evaluates source Step1000 RAW (2105) vs prerequisites (Stage A/B) vs all 4 Main epochs (RAW + EMA),
explicitly comparing Frozen-BN Epoch 2 vs Live-BN Epoch 4 + 147-buffer BN deltas across:
- New heldout Magazine VAL (71 lines, 4 pages) & report-only Magazine TEST (132 lines, 4 pages), plus TRAIN fit probe
- Standing Heldout-Font Synthetic Resizing (short 1/2, medium 3-7, long 8+ x clean/resize_only/resize_mild)
- Standing GenAI Menus 101-130 (all lines, H/V, and known_train_exposed vs historical_heldout exposure breakdown)
- Old Real Menu retention (Retty300 heldout val/test) + verified blank-negative false-positive rate
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.bn_calibration import audit_live_bn_buffers, snapshot_bn_buffers
from src.recognition.checkpointing import resolve_checkpoint_state, sha256_file
from src.recognition.data import IMAGENET_MEAN, IMAGENET_STD, preprocess
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import bucket_image, ctc_tokens, native_strip, owned_tokens, window_ranges
from src.recognition.model import ARCH_SPECS, MenuRecognizer


EXP_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_ppv6_real40_2x_full4"
STEP1000_CKPT = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt"
SRC_VOCAB_2105 = EXP_DIR / "payload/source_vocab_2105.json"
TGT_VOCAB_EXP = EXP_DIR / "payload/target_vocab_expanded.json"
LEDGER_PATH = EXP_DIR / "payload/new_char_ledger.json"
MAG_CROPS_ROOT = ROOT / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops"
V56_HFR_DIR = ROOT / "outputs/recognition/training_runs/v56_v55_continue5_colab/evaluation/heldout_font_resize"
GENAI_PREDS_REF = ROOT / "outputs/recognition/evaluation/selected2105_genai_menus101_130/paired_predictions.jsonl"
GENAI_CROP_ROOT = ROOT / "data/processed/gemini_banana_mobile_menus_50_crops"
RETTY_VAL_JSONL = ROOT / "data/processed/recognition/retty_quality300_vlm_20261121/manifests/new_val_all_ok.jsonl"
RETTY_TEST_JSONL = ROOT / "data/processed/recognition/retty_quality300_vlm_20261121/manifests/new_test_all_ok.jsonl"


def _canon(s: str) -> str:
    return normalize_parentheses(normalize_digits(str(s or "").strip()))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _load_arm(ckpt_path: Path, arm_key: str, vocab_path: Path, device: torch.device) -> tuple[MenuRecognizer, dict[str, int], dict[int, str], str]:
    state, resolved_key, sha, _ = resolve_checkpoint_state(ckpt_path, arm_key=arm_key)
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    c2i: dict[str, int] = vocab["char_to_id"]
    i2c: dict[int, str] = {int(v): str(k) for k, v in c2i.items()}
    model = MenuRecognizer(classes=len(c2i) + 1, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, c2i, i2c, sha


@torch.inference_mode()
def _predict_fp32_canonical_greedy(
    model: MenuRecognizer,
    i2c: dict[int, str],
    image: Image.Image,
    device: torch.device,
    *,
    orientation: int = 0,
    already_h64_strip: bool = False,
    input_norm_mode: str = "imagenet",
    input_norm_std_floor: float = 1e-3,
    input_norm_valid_only: bool = False,
    valid_width_override: int | None = None,
) -> str:
    """Strict FP32 canonical greedy inference (native H=64, single-window <=512 or overlap-100 >512)."""
    strip = image.convert("RGB") if (already_h64_strip and image.height == 64) else native_strip(image)
    ranges = window_ranges(strip.width, max_width=512, overlap=100) if strip.width > 512 else [(0, strip.width)]
    paths: list[list[int]] = []
    for left, right in ranges:
        sub = strip.crop((left, 0, right, 64))
        fitted, meta = bucket_image(sub, max_width=512)
        if input_norm_mode == "per_crop_std":
            import numpy as np
            from src.recognition.preprocessing import normalize_crop_tensor
            arr = np.asarray(fitted.convert("RGB"), dtype=np.float32) / 255.0
            vw = None
            if input_norm_valid_only:
                vw = int(valid_width_override) if (valid_width_override is not None and len(ranges) == 1) else int(sub.width)
            tensor = normalize_crop_tensor(
                torch.from_numpy(arr).permute(2, 0, 1),
                "per_crop_std",
                std_floor=float(input_norm_std_floor),
                valid_width=vw,
            )
        else:
            tensor, _, _ = preprocess(fitted, IMAGENET_MEAN, IMAGENET_STD, "batch", max_width=meta["canvas"])
        lengths = torch.tensor([meta["input_length"]], dtype=torch.long)
        logits = model(
            tensor[None].to(device=device, dtype=torch.float32),
            torch.tensor([int(orientation)], dtype=torch.long, device=device),
            lengths,
        )
        paths.append(logits[: meta["input_length"], 0].argmax(-1).cpu().tolist())
    tokens = owned_tokens(paths, ranges) if len(ranges) > 1 else [c for c, _, _ in ctc_tokens(paths[0])]
    return _canon("".join(i2c.get(c, "") for c in tokens))


def _score_rows(preds: list[tuple[str, str]]) -> dict[str, Any]:
    edits = sum(_levenshtein(p, g) for p, g in preds)
    chars = sum(len(g) for _, g in preds)
    exact = sum(1 for p, g in preds if p == g)
    return {
        "n": len(preds),
        "cer_pct": round(100.0 * edits / max(1, chars), 3),
        "exact_pct": round(100.0 * exact / max(1, len(preds)), 2),
        "exact_count": exact,
    }


def _eval_magazine_split(
    model: MenuRecognizer,
    i2c: dict[int, str],
    rows: list[dict[str, Any]],
    device: torch.device,
    added_chars: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_pairs: list[tuple[str, str]] = []
    hv_pairs: dict[str, list[tuple[str, str]]] = {"horiz": [], "vert": []}
    len_pairs: dict[str, list[tuple[str, str]]] = {"le512": [], "gt512": []}
    newchar_gt = 0
    newchar_hit = 0
    pred_rows: list[dict[str, Any]] = []

    for r in rows:
        im_p = MAG_CROPS_ROOT / r["ctc_crop"]
        with Image.open(im_p) as im:
            im_rgb = im.convert("RGB")
            w = im_rgb.width
        ori = int(r.get("orientation_flag", 0))
        gt = _canon(r["text"])
        pr = _predict_fp32_canonical_greedy(model, i2c, im_rgb, device, orientation=ori, already_h64_strip=True)
        all_pairs.append((pr, gt))
        hv_pairs["vert" if ori == 1 else "horiz"].append((pr, gt))
        len_pairs["gt512" if w > 512 else "le512"].append((pr, gt))
        for ch in gt:
            if ch in added_chars:
                newchar_gt += 1
                if ch in pr:
                    newchar_hit += 1
        pred_rows.append({"crop_id": r["crop_id"], "source_menu": r["source_menu"], "split": r["split"], "ori": ori, "width": w, "gt": gt, "pred": pr, "exact": pr == gt})

    return {
        "overall": _score_rows(all_pairs),
        "horiz": _score_rows(hv_pairs["horiz"]),
        "vert": _score_rows(hv_pairs["vert"]),
        "le512": _score_rows(len_pairs["le512"]),
        "gt512": _score_rows(len_pairs["gt512"]),
        "new_char_recall_pct": round(100.0 * newchar_hit / max(1, newchar_gt), 2) if newchar_gt else None,
        "new_char_occurrences": newchar_gt,
    }, pred_rows


def _eval_hfr_cohort(model: MenuRecognizer, i2c: dict[int, str], device: torch.device) -> dict[str, Any]:
    """Standing default cohort: heldout-font synthetic resizing (short 1/2, medium 3-7, long 8+ x views)."""
    manifest_p = V56_HFR_DIR / "rendered_manifest.jsonl"
    if not manifest_p.is_file():
        return {"available": False}
    rows = [json.loads(l) for l in manifest_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in rows:
        rel = r.get("image_rel") or r.get("image_path") or r.get("image")
        if not rel:
            continue
        p = Path(rel) if Path(rel).is_absolute() else (V56_HFR_DIR / "images" / rel)
        if not p.is_file():
            p = V56_HFR_DIR / rel
        if not p.is_file():
            continue
        gt = _canon(r.get("canonical_text") or r.get("canonical_truth") or r.get("text") or "")
        if not gt:
            continue
        with Image.open(p) as im:
            pr = _predict_fp32_canonical_greedy(model, i2c, im.convert("RGB"), device, orientation=int(r.get("orientation_flag", 0)))
        buckets["overall"].append((pr, gt))
        view = str(r.get("view") or r.get("variant") or "all")
        buckets[f"view_{view}"].append((pr, gt))
        L = len(gt)
        if L == 1:
            buckets["len_1"].append((pr, gt))
            buckets["short_1_2"].append((pr, gt))
        elif L == 2:
            buckets["len_2"].append((pr, gt))
            buckets["short_1_2"].append((pr, gt))
        elif 3 <= L <= 7:
            buckets["medium_3_7"].append((pr, gt))
        else:
            buckets["long_8plus"].append((pr, gt))
    return {"available": True, "metrics": {k: _score_rows(v) for k, v in sorted(buckets.items())}}


def _eval_genai_101_130(model: MenuRecognizer, i2c: dict[int, str], device: torch.device) -> dict[str, Any]:
    """Standing default cohort: GenAI menus 101-130 (all lines, H/V, and exposure breakdown)."""
    if not GENAI_PREDS_REF.is_file():
        return {"available": False}
    rows = [json.loads(l) for l in GENAI_PREDS_REF.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in rows:
        if r.get("eligible") is False:
            continue
        rel = r.get("display_crop") or r.get("ctc_crop") or r.get("image_rel")
        if not rel:
            continue
        p = Path(rel) if Path(rel).is_absolute() else (GENAI_CROP_ROOT / rel)
        if not p.is_file():
            continue
        gt = _canon(r.get("canonical_truth") or r.get("gt") or r.get("text") or "")
        if not gt:
            continue
        ori = int(r.get("orientation_flag", 0))
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            if ori == 1 and im_rgb.height > im_rgb.width:
                im_rgb = im_rgb.transpose(Image.Transpose.ROTATE_90)
            pr = _predict_fp32_canonical_greedy(model, i2c, im_rgb, device, orientation=ori, already_h64_strip=False)
        buckets["overall"].append((pr, gt))
        buckets["vert" if ori == 1 else "horiz"].append((pr, gt))
        exp_lbl = str(r.get("exposure_status") or r.get("exposure_group") or "unknown")
        buckets[f"exposure_{exp_lbl}"].append((pr, gt))
    return {"available": True, "metrics": {k: _score_rows(v) for k, v in sorted(buckets.items())}}


def _eval_retty_jsonl(model: MenuRecognizer, i2c: dict[int, str], path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs: list[tuple[str, str]] = []
    for r in rows:
        rel = r.get("display_crop_abs") or r.get("display_crop_rel") or r.get("ctc_crop")
        if not rel:
            continue
        p = Path(rel) if Path(rel).is_absolute() else (path.parents[1] / rel)
        if not p.is_file():
            continue
        gt = _canon(r.get("text") or r.get("canonical_text") or "")
        if not gt:
            continue
        ori = int(r.get("orientation_flag", 0))
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            if ori == 1 and im_rgb.height > im_rgb.width:
                im_rgb = im_rgb.transpose(Image.Transpose.ROTATE_90)
            pr = _predict_fp32_canonical_greedy(model, i2c, im_rgb, device, orientation=ori, already_h64_strip=False)
        pairs.append((pr, gt))
    return {"available": True, **_score_rows(pairs)}


def _eval_verified_blanks(model: MenuRecognizer, i2c: dict[int, str], device: torch.device) -> dict[str, Any]:
    neg_dir = EXP_DIR / "images/negatives"
    pngs = sorted(neg_dir.glob("*.png"))
    fp_cnt = 0
    for p in pngs:
        with Image.open(p) as im:
            pr = _predict_fp32_canonical_greedy(model, i2c, im.convert("RGB"), device, orientation=0, already_h64_strip=True)
        if pr != "":
            fp_cnt += 1
    return {"n": len(pngs), "false_positives": fp_cnt, "false_positive_rate_pct": round(100.0 * fp_cnt / max(1, len(pngs)), 2)}


def _write_review_html(
    eval_dir: Path,
    val_preds_by_arm: dict[str, list[dict[str, Any]]],
    test_preds_by_arm: dict[str, list[dict[str, Any]]],
    summary: dict[str, Any],
) -> Path:
    rev_dir = eval_dir / "review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    # Build side-by-side cards for Magazine VAL & TEST (source vs Frozen-BN E2 vs Live-BN E4)
    rows_html = []
    for sp_name, pred_map in (("VAL", val_preds_by_arm), ("TEST", test_preds_by_arm)):
        src_list = pred_map.get("source_step1000_raw", [])
        e2_list = pred_map.get("main_ep02_ema", pred_map.get("main_ep02_raw", []))
        e4_list = pred_map.get("main_ep04_ema", pred_map.get("main_ep04_raw", []))
        for s_r, e2_r, e4_r in zip(src_list, e2_list, e4_list):
            crop_abs = MAG_CROPS_ROOT / "crops_display" / f"{s_r['crop_id']}.png"
            rel_crop = os.path.relpath(crop_abs, rev_dir).replace("\\", "/") if crop_abs.is_file() else ""
            rows_html.append(
                f"<tr>"
                f"<td><strong>[{sp_name}]</strong><br>{html.escape(s_r['crop_id'])}<br>ori={s_r['ori']} w={s_r['width']}</td>"
                f"<td><img src='{html.escape(rel_crop)}' style='max-height:54px;max-width:320px;border:1px solid #333;'></td>"
                f"<td><code>{html.escape(s_r['gt'])}</code></td>"
                f"<td style='color:{'#7ee787' if s_r['exact'] else '#ffa657'}'><code>{html.escape(s_r['pred'])}</code></td>"
                f"<td style='color:{'#7ee787' if e2_r['exact'] else '#ffa657'}'><code>{html.escape(e2_r['pred'])}</code></td>"
                f"<td style='color:{'#7ee787' if e4_r['exact'] else '#ffa657'}'><code>{html.escape(e4_r['pred'])}</code></td>"
                f"</tr>"
            )
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>l2_magazine_ppv6_real40_2x_full4 Review</title>"
        "<style>body{font-family:sans-serif;background:#0f1116;color:#e6edf3;margin:18px;}"
        "table{border-collapse:collapse;width:100%;font-size:12px;}"
        "th,td{border:1px solid #2a3140;padding:6px;text-align:left;vertical-align:middle;}"
        "th{background:#161b22;position:sticky;top:0;}</style></head><body>"
        "<h1>Magazine PP-OCRv6 Real40 2x Full4 — FP32 Canonical Greedy Evaluation Review</h1>"
        "<p>Comparing Source Step1000 RAW (2105) vs Main Epoch 2 (Frozen-BN 147) vs Main Epoch 4 (Live-BN Unfrozen) on identical PP-OCRv6 poly960 crops.</p>"
        "<table><thead><tr><th>Split / Crop</th><th>Native Upright Crop</th><th>VLM GT</th><th>Source Step1000 RAW</th><th>Frozen-BN E2 (EMA)</th><th>Live-BN E4 (EMA)</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )
    out_p = rev_dir / "index.html"
    out_p.write_text(doc, encoding="utf-8")
    return out_p


def run_full_fp32_eval() -> dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eval_dir = EXP_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = EXP_DIR / "downloads"

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    added_chars = set(ledger.get("added_chars", []))

    labeled = [json.loads(l) for l in (MAG_CROPS_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mag_val = [r for r in labeled if r["split"] == "val" and str(r.get("status", "")).upper() == "OK" and str(r.get("text", "")).strip()]
    mag_test = [r for r in labeled if r["split"] == "test" and str(r.get("status", "")).upper() == "OK" and str(r.get("text", "")).strip()]
    mag_train_probe = [r for r in labeled if r["split"] == "train" and str(r.get("status", "")).upper() == "OK" and str(r.get("text", "")).strip()][:200]

    arm_specs = [
        ("source_step1000_raw", STEP1000_CKPT, "raw", SRC_VOCAB_2105),
        ("stage_a_ep04_raw", dl_dir / "stage_a/epoch_04.pt", "raw", TGT_VOCAB_EXP),
        ("stage_b_ep02_raw", dl_dir / "stage_b/epoch_02.pt", "raw", TGT_VOCAB_EXP),
        ("stage_b_ep02_ema", dl_dir / "stage_b/epoch_02.pt", "ema", TGT_VOCAB_EXP),
        ("main_ep01_raw", dl_dir / "main_full4/epoch_01.pt", "raw", TGT_VOCAB_EXP),
        ("main_ep01_ema", dl_dir / "main_full4/epoch_01.pt", "ema", TGT_VOCAB_EXP),
        ("main_ep02_raw", dl_dir / "main_full4/epoch_02.pt", "raw", TGT_VOCAB_EXP),
        ("main_ep02_ema", dl_dir / "main_full4/epoch_02.pt", "ema", TGT_VOCAB_EXP),
        ("main_ep03_raw", dl_dir / "main_full4/epoch_03.pt", "raw", TGT_VOCAB_EXP),
        ("main_ep03_ema", dl_dir / "main_full4/epoch_03.pt", "ema", TGT_VOCAB_EXP),
        ("main_ep04_raw", dl_dir / "main_full4/epoch_04.pt", "raw", TGT_VOCAB_EXP),
        ("main_ep04_ema", dl_dir / "main_full4/epoch_04.pt", "ema", TGT_VOCAB_EXP),
    ]

    results: dict[str, Any] = {}
    val_preds_by_arm: dict[str, list[dict[str, Any]]] = {}
    test_preds_by_arm: dict[str, list[dict[str, Any]]] = {}
    bn_baseline: dict[str, torch.Tensor] | None = None

    for arm_name, ckpt_p, arm_key, vpath in arm_specs:
        if not ckpt_p.is_file():
            continue
        print(f"[mag_eval] Evaluating {arm_name} ({ckpt_p.name}, FP32)...", flush=True)
        model, _, i2c, sha = _load_arm(ckpt_p, arm_key, vpath, device)
        if arm_name == "source_step1000_raw":
            bn_baseline = snapshot_bn_buffers(model)
        bn_audit = audit_live_bn_buffers(model, bn_baseline, strict_finite=False) if bn_baseline is not None else {}

        m_val, v_rows = _eval_magazine_split(model, i2c, mag_val, device, added_chars)
        m_test, t_rows = _eval_magazine_split(model, i2c, mag_test, device, added_chars)
        m_train, _ = _eval_magazine_split(model, i2c, mag_train_probe, device, added_chars)
        blanks = _eval_verified_blanks(model, i2c, device)

        # Run full standing retention cohorts on key arms (source, stage_b_ep02, main_ep02 frozen-BN, main_ep04 live-BN)
        run_heavy = arm_name in ("source_step1000_raw", "stage_b_ep02_ema", "main_ep02_raw", "main_ep02_ema", "main_ep04_raw", "main_ep04_ema")
        hfr = _eval_hfr_cohort(model, i2c, device) if run_heavy else {"skipped_intermediate": True}
        genai = _eval_genai_101_130(model, i2c, device) if run_heavy else {"skipped_intermediate": True}
        retty_val = _eval_retty_jsonl(model, i2c, RETTY_VAL_JSONL, device) if run_heavy else {"skipped_intermediate": True}
        retty_test = _eval_retty_jsonl(model, i2c, RETTY_TEST_JSONL, device) if run_heavy else {"skipped_intermediate": True}

        val_preds_by_arm[arm_name] = v_rows
        test_preds_by_arm[arm_name] = t_rows
        results[arm_name] = {
            "ckpt": str(ckpt_p.relative_to(ROOT).as_posix()),
            "sha256": sha,
            "arm_key": arm_key,
            "bn_audit_vs_source": bn_audit,
            "magazine_val": m_val,
            "magazine_test": m_test,
            "magazine_train_probe_200": m_train,
            "verified_blanks": blanks,
            "heldout_font_resize": hfr,
            "genai_menus_101_130": genai,
            "retty300_val": retty_val,
            "retty300_test": retty_test,
        }
        print(
            f"  {arm_name:20s} | MagVAL CER={m_val['overall']['cer_pct']:.2f}% (Ex={m_val['overall']['exact_pct']:.1f}%) "
            f"| MagTEST CER={m_test['overall']['cer_pct']:.2f}% | BN_chg={bn_audit.get('bn_buffers_changed', 0)}",
            flush=True,
        )

    # Select best candidate strictly on VAL (never on TEST!)
    cand_arms = [k for k in results if k.startswith("main_")]
    best_val_arm = min(cand_arms, key=lambda k: results[k]["magazine_val"]["overall"]["cer_pct"]) if cand_arms else None

    rev_html = _write_review_html(eval_dir, val_preds_by_arm, test_preds_by_arm, results)
    report = {
        "experiment": "l2_magazine_ppv6_real40_2x_full4",
        "precision": "FP32_canonical_greedy",
        "device": str(device),
        "selected_on_val_only": best_val_arm,
        "arms": results,
        "review_html": str(rev_html.relative_to(ROOT).as_posix()),
    }
    (eval_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_full_fp32_eval()
    print(json.dumps({
        "selected_on_val_only": rep["selected_on_val_only"],
        "review_html": rep["review_html"],
        "summary": {
            k: {
                "mag_val_cer": v["magazine_val"]["overall"]["cer_pct"],
                "mag_test_cer": v["magazine_test"]["overall"]["cer_pct"],
                "bn_changed": v["bn_audit_vs_source"].get("bn_buffers_changed"),
            }
            for k, v in rep["arms"].items()
        },
    }, indent=2))
