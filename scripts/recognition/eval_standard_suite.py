#!/usr/bin/env python3
"""Standard Future Recognition Evaluation Suite (`eval_standard_suite.py`).

Evaluates any MenuRecognizer checkpoint(s) (pure 3-ch deployment mode, EMA weights, Aux2D head dropped) across:
  1. Unseen 1-2 Char Synthetic (`bench_12char_800`: Clean, Clean+Aug, Heavy-HW, Heavy-HW+Aug — Rand & Real, 1ch vs 2ch)
  2. Unseen Synthetic Heavy-HW + Distractors (`heavy_hw_dist_900`, 900 crops)
  3. Golden HW (`hw2_gold86`, 3,140 crops — overall + separated by width bucket W<=64..W>512)
  4. Held-Out Real `val_3ch` (1,010 crops — overall, R5_HW, R5_Std, R5 combined separated by width bucket W<=64..W>512, Len 1ch & 2ch)
  5. Synthetic/Verified Blanks (1,000 crops: 500 H + 500 V)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_heavy_hw_synth_sets import edit_distance, norm_cer  # noqa: E402
from scripts.recognition.eval_l6_v02_final import decode_greedy, vocab, device  # noqa: E402
from src.recognition.checkpointing import resolve_checkpoint_state  # noqa: E402
from src.recognition.model import ARCH_SPECS, MenuRecognizer  # noqa: E402

BUCKETS = ("W<=64", "W<=128", "W<=256", "W<=384", "W<=512", "W>512")


def width_bucket(w: int) -> str:
    for b in (64, 128, 256, 384, 512):
        if w <= b:
            return f"W<={b}"
    return "W>512"


def load_manual_labels() -> dict[str, tuple[str, bool]]:
    lbl: dict[str, tuple[str, bool]] = {}
    for lp in sorted((ROOT / "reviews").glob("*manual*label*.json")):
        d = json.loads(lp.read_text(encoding="utf-8"))
        for k, v in d.get("labels", {}).items():
            pid = v.get("page_id") or k
            lbl[pid] = (str(v.get("label", "?")), bool(v.get("heavily_handwritten", False)))
    return lbl


def infer_rows(m: MenuRecognizer, rows: list[dict], base_dir: Path, bs: int = 32) -> list[dict]:
    out = []
    for i in range(0, len(rows), bs):
        chunk = rows[i : i + bs]
        tensors, oris, vws, metas = [], [], [], []
        for r in chunk:
            gt = r.get("text") or r.get("canonical_text") or r.get("original_text") or ""
            is_neg = bool(r.get("is_negative") or r.get("is_negative_blank"))
            raw_p = r.get("ctc_abs") or r.get("image_rel") or ""
            p = Path(raw_p)
            if not p.is_absolute():
                p = base_dir / p
                if not p.is_file():
                    p = ROOT / raw_p
            if not p.is_file():
                continue
            with Image.open(p) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.height != 64:
                    nw = max(8, int(round(im_rgb.width * 64.0 / im_rgb.height)))
                    im_rgb = im_rgb.resize((nw, 64), Image.BILINEAR)
                arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
            vw = min(int(r.get("valid_width") or arr.shape[1]), arr.shape[1])
            vs = arr[:, :vw, :]
            arr = (arr - vs.mean(axis=(0, 1), keepdims=True)) / np.maximum(vs.std(axis=(0, 1), keepdims=True), 0.05)
            if vw < arr.shape[1]:
                arr[:, vw:, :] = arr[:, vw - 1 : vw, :]
            tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))
            ori = int(r.get("orientation_flag", 1 if (r.get("orientation") == "vertical" or r.get("is_vertical")) else 0))
            oris.append(ori)
            vws.append(vw)
            metas.append((r, gt, is_neg, vw))
        if not tensors:
            continue
        max_w = ((max(t.shape[2] for t in tensors) + 15) // 16) * 16
        x = torch.zeros((len(tensors), 3, 64, max_w), dtype=torch.float32)
        for j, t in enumerate(tensors):
            x[j, :, :, : t.shape[2]] = t
        ori_t = torch.tensor(oris, dtype=torch.long, device=device)
        fl = torch.tensor([max(1, (w + 3) // 4) for w in vws], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = m(x.to(device), ori_t, fl).transpose(0, 1).float()
        preds = decode_greedy(lg, fl.cpu().tolist())
        for (r, gt, is_neg, vw), pt in zip(metas, preds):
            gt_n, pt_n = norm_cer(gt), norm_cer(pt)
            ed = edit_distance(gt_n, pt_n) if not is_neg else (0 if pt_n == "" else 1)
            out.append({
                "r": r,
                "gt": gt_n,
                "pt": pt_n,
                "ed": ed,
                "ch": len(gt_n),
                "ex": int(gt_n == pt_n) if not is_neg else int(pt_n == ""),
                "wb": width_bucket(vw),
                "vw": vw,
                "is_neg": is_neg,
            })
    return out


def agg(items: list[dict]) -> dict:
    if not items:
        return {"cer": None, "exact": None, "n": 0}
    ed = sum(x["ed"] for x in items)
    ch = sum(x["ch"] for x in items)
    ex = sum(x["ex"] for x in items)
    return {"cer": round(100.0 * ed / max(1, ch), 2), "exact": round(100.0 * ex / len(items), 1), "n": len(items)}


def fmt(d: dict) -> str:
    if not d or d["n"] == 0:
        return "   —   "
    return f"{d['cer']:5.2f}% ({d['exact']:4.1f}%)"


def evaluate_model(label: str, ckpt: Path, arch: str, datasets: dict, lbl_map: dict) -> dict:
    m = MenuRecognizer(len(vocab) + 1, pretrained=False, **ARCH_SPECS[arch]).to(device).eval()
    sd, _, _, _ = resolve_checkpoint_state(ckpt, arm_key="ema")
    m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("aux_spatial.") and k != "spatial_gate_alpha"}, strict=True)

    rep: dict = {"label": label, "ckpt": str(ckpt), "arch": arch}

    # 1. 1-2 char synth (800)
    s12 = infer_rows(m, datasets["b12_rows"], datasets["b12_dir"], bs=32)
    rep["synth_12"] = {
        "rand_clean": agg([x for x in s12 if x["r"]["stream"] == "clean_noaug__rand12"]),
        "rand_clean_aug": agg([x for x in s12 if x["r"]["stream"] == "clean_aug__rand12"]),
        "rand_heavy_hw": agg([x for x in s12 if x["r"]["stream"] == "heavy_hw_noaug__rand12"]),
        "rand_heavy_hw_aug": agg([x for x in s12 if x["r"]["stream"] == "heavy_hw_aug__rand12"]),
        "real_clean_aug": agg([x for x in s12 if x["r"]["stream"] == "clean_aug__real12"]),
        "real_heavy_hw": agg([x for x in s12 if x["r"]["stream"] == "heavy_hw_noaug__real12"]),
        "real_heavy_hw_aug": agg([x for x in s12 if x["r"]["stream"] == "heavy_hw_aug__real12"]),
        "all_rand_400": agg([x for x in s12 if x["r"]["stream"].endswith("__rand12")]),
        "all_real_400": agg([x for x in s12 if x["r"]["stream"].endswith("__real12")]),
        "all_800": agg(s12),
    }

    # 1b. 1-2 char Menu-Freq Non-Vocab Rand (400 crops: freq>=20 real menu chars, non-vocab 2ch pairs)
    if datasets.get("mf_rows"):
        mf = infer_rows(m, datasets["mf_rows"], datasets["b12_dir"], bs=32)
        rep["synth_12_menufreq"] = {
            "mf_clean": agg([x for x in mf if x["r"]["stream"] == "mf_clean_noaug"]),
            "mf_clean_aug": agg([x for x in mf if x["r"]["stream"] == "mf_clean_aug"]),
            "mf_heavy_hw": agg([x for x in mf if x["r"]["stream"] == "mf_heavy_hw_noaug"]),
            "mf_heavy_hw_aug": agg([x for x in mf if x["r"]["stream"] == "mf_heavy_hw_aug"]),
            "mf_all_400": agg(mf),
        }

    # 2. Synthetic Heavy-HW + Distractors (900)
    dhw = infer_rows(m, datasets["dist_rows"], datasets["dist_dir"], bs=32)
    rep["heavy_hw_900"] = agg(dhw)
    if datasets.get("fms_rows"):
        fms = infer_rows(m, datasets["fms_rows"], datasets["fms_dir"], bs=32)
        rep["heavy_hw_fms_900"] = {
            "overall": agg(fms),
            "dish_fish": agg([x for x in fms if x["r"].get("stream") == "freq_dish_fish"]),
            "nonvocab": agg([x for x in fms if x["r"].get("stream") == "freq_nonvocab_3_6ch"]),
        }

    # 3. Golden HW Train (3,140) + Held-Out Gold12 HW (629) + bucket breakdowns
    g = infer_rows(m, datasets["gold_rows"], ROOT, bs=32)
    rep["gold86"] = {"overall": agg(g), "by_bucket": {b: agg([x for x in g if x["wb"] == b]) for b in BUCKETS}}
    if datasets.get("gold12_rows"):
        g12 = infer_rows(m, datasets["gold12_rows"], ROOT, bs=32)
        rep["gold12_heldout"] = {"overall": agg(g12), "by_bucket": {b: agg([x for x in g12 if x["wb"] == b]) for b in BUCKETS}}

    # 4. Held-Out Real val_3ch (1,010) + R5_HW / R5_Std / R5 by bucket / Len 1 & 2
    v = infer_rows(m, datasets["val_rows"], datasets["val_base"], bs=32)
    def _pid(r): return r.get("parent_id") or str(r.get("record_id", "")).split("__")[0]
    r5_all = [x for x in v if lbl_map.get(_pid(x["r"]), ("?", False))[0] == "5"]
    r5_hw = [x for x in r5_all if lbl_map.get(_pid(x["r"]), ("?", False))[1]]
    r5_std = [x for x in r5_all if not lbl_map.get(_pid(x["r"]), ("?", False))[1]]
    rep["val_3ch"] = {
        "overall": agg(v),
        "r5_all": agg(r5_all),
        "r5_hw": agg(r5_hw),
        "r5_std": agg(r5_std),
        "len_1ch": agg([x for x in v if x["ch"] == 1]),
        "len_2ch": agg([x for x in v if x["ch"] == 2]),
        "r5_by_bucket": {b: agg([x for x in r5_all if x["wb"] == b]) for b in BUCKETS},
        "r5_hw_by_bucket": {b: agg([x for x in r5_hw if x["wb"] == b]) for b in BUCKETS},
        "r5_std_by_bucket": {b: agg([x for x in r5_std if x["wb"] == b]) for b in BUCKETS},
    }
    rep["overfit_gap_pp"] = round(rep["val_3ch"]["overall"]["cer"] - rep["gold86"]["overall"]["cer"], 2)

    # 5. Blanks (1,000)
    bl = infer_rows(m, datasets["blank_rows"], datasets["val_base"], bs=32)
    n_ok = sum(x["ex"] for x in bl)
    rep["blanks_1000"] = {"reject_pct": round(100.0 * n_ok / max(1, len(bl)), 2), "fp": len(bl) - n_ok, "n": len(bl)}

    print(f"[DONE] {label}", flush=True)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True, help="Format: LABEL|ARCH|CKPT_PATH")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    val_base = ROOT / "outputs/recognition/training_runs/l6_v02_2d_conformer_scratch_4stage_20261214/local_job"
    val_rows = [json.loads(l) for l in (val_base / "manifests/val_3ch.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_rows = [json.loads(l) for l in (ROOT / "data/processed/recognition/hw2_gold86_20261210/hw2_gold86_merged_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in gold_rows:
        r["image_rel"] = r["ctc_abs"]
    g12_p = ROOT / "data/processed/recognition/hw100_gold12_heldout_20261216/hw100_gold12_heldout.jsonl"
    gold12_rows = [json.loads(l) for l in g12_p.read_text(encoding="utf-8").splitlines() if l.strip()] if g12_p.is_file() else []
    for r in gold12_rows:
        r["image_rel"] = r["ctc_abs"]
    dist_dir = ROOT / "outputs/recognition/evaluation/ad_hoc/heavy_hw_synth_distractors_20261213"
    dist_rows = [{"image_rel": r["ctc_abs"], "text": r["gt"], "is_vertical": r.get("is_vertical", False)} for r in (json.loads(l) for l in (dist_dir / "eval_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())]
    b12_dir = ROOT / "outputs/recognition/evaluation/ad_hoc/eval_12char_synth_l6v08_20261215"
    b12_rows = [json.loads(l) for l in (b12_dir / "bench_12char_800.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mf_p = b12_dir / "bench_menufreq_12char_400.jsonl"
    mf_rows = [json.loads(l) for l in mf_p.read_text(encoding="utf-8").splitlines() if l.strip()] if mf_p.is_file() else []
    fms_dir = ROOT / "outputs/recognition/evaluation/heavy_hw_freq_multistyle_900_20261217"
    fms_p = fms_dir / "heavy_hw_freq_multistyle_900.jsonl"
    fms_rows = [json.loads(l) for l in fms_p.read_text(encoding="utf-8").splitlines() if l.strip()] if fms_p.is_file() else []
    blanks = [json.loads(l) for l in (val_base / "manifests/blanks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    blank_rows = [r for r in blanks if int(r.get("orientation_flag", 0)) == 0][:500] + [r for r in blanks if int(r.get("orientation_flag", 0)) == 1][:500]

    datasets = {
        "val_base": val_base, "val_rows": val_rows,
        "gold_rows": gold_rows, "gold12_rows": gold12_rows,
        "dist_dir": dist_dir, "dist_rows": dist_rows,
        "fms_dir": fms_dir, "fms_rows": fms_rows,
        "b12_dir": b12_dir, "b12_rows": b12_rows, "mf_rows": mf_rows,
        "blank_rows": blank_rows,
    }
    lbl_map = load_manual_labels()

    reports = []
    for sp in args.spec:
        label, arch, ck = sp.split("|", 2)
        reports.append(evaluate_model(label, Path(ck), arch, datasets, lbl_map))

    # Print clean summary tables
    labels = [r["label"] for r in reports]
    print("\n=== 1. OVERALL & SYNTHETIC 1-2 CHAR / HEAVY-HW SUMMARY ===")
    hdr = f"{'Metric':26s} | " + " | ".join(f"{l:>15s}" for l in labels)
    print(hdr); print("-" * len(hdr))
    rows_top = [
        ("val_3ch Real (1,010)", lambda r: fmt(r["val_3ch"]["overall"])),
        ("  R5_HW (576)", lambda r: fmt(r["val_3ch"]["r5_hw"])),
        ("  R5_Std (247)", lambda r: fmt(r["val_3ch"]["r5_std"])),
        ("  Real 1-char (26)", lambda r: fmt(r["val_3ch"]["len_1ch"])),
        ("  Real 2-char (53)", lambda r: fmt(r["val_3ch"]["len_2ch"])),
        ("Gold12 Held-Out HW (629)", lambda r: fmt(r.get("gold12_heldout", {}).get("overall"))),
        ("Gold86 Train (3,140)", lambda r: fmt(r["gold86"]["overall"])),
        ("Overfit Gap (val-Gold)", lambda r: f"{r['overfit_gap_pp']:+6.2f} pp      "),
        ("Heavy-HW+Dist (900)", lambda r: fmt(r["heavy_hw_900"])),
        ("HW Freq-MultiStyle (900)", lambda r: fmt(r.get("heavy_hw_fms_900", {}).get("overall"))),
        ("  FMS Dish/Fish (450)", lambda r: fmt(r.get("heavy_hw_fms_900", {}).get("dish_fish"))),
        ("  FMS NonVocab (450)", lambda r: fmt(r.get("heavy_hw_fms_900", {}).get("nonvocab"))),
        ("1-2ch Rand Clean (100)", lambda r: fmt(r["synth_12"]["rand_clean"])),
        ("1-2ch Rand Clean+Aug", lambda r: fmt(r["synth_12"]["rand_clean_aug"])),
        ("1-2ch Rand HeavyHW", lambda r: fmt(r["synth_12"]["rand_heavy_hw"])),
        ("1-2ch Rand HeavyHW+Aug", lambda r: fmt(r["synth_12"]["rand_heavy_hw_aug"])),
        ("1-2ch MenuFreq Clean", lambda r: fmt(r.get("synth_12_menufreq", {}).get("mf_clean"))),
        ("1-2ch MenuFreq Clean+Aug", lambda r: fmt(r.get("synth_12_menufreq", {}).get("mf_clean_aug"))),
        ("1-2ch MenuFreq HeavyHW", lambda r: fmt(r.get("synth_12_menufreq", {}).get("mf_heavy_hw"))),
        ("1-2ch MenuFreq HW+Aug", lambda r: fmt(r.get("synth_12_menufreq", {}).get("mf_heavy_hw_aug"))),
        ("1-2ch Real HeavyHW+Aug", lambda r: fmt(r["synth_12"]["real_heavy_hw_aug"])),
        ("Blanks Reject (1,000)", lambda r: f"{r['blanks_1000']['reject_pct']:5.2f}% ({r['blanks_1000']['fp']:3d}FP)"),
    ]
    for name, fn in rows_top:
        print(f"{name:26s} | " + " | ".join(f"{fn(r):>15s}" for r in reports))

    print("\n=== 2. GOLDEN HW (3,140) BY WIDTH BUCKET ===")
    hdr2 = f"{'Bucket':10s} | {'N':>4s} | " + " | ".join(f"{l:>15s}" for l in labels)
    print(hdr2); print("-" * len(hdr2))
    for b in BUCKETS:
        n = reports[0]["gold86"]["by_bucket"][b]["n"]
        print(f"{b:10s} | {n:4d} | " + " | ".join(f"{fmt(r['gold86']['by_bucket'][b]):>15s}" for r in reports))

    print("\n=== 3. HELD-OUT RANK 5 REAL (val_3ch R5, 823 crops) BY WIDTH BUCKET ===")
    print(hdr2); print("-" * len(hdr2))
    for b in BUCKETS:
        n = reports[0]["val_3ch"]["r5_by_bucket"][b]["n"]
        print(f"{b:10s} | {n:4d} | " + " | ".join(f"{fmt(r['val_3ch']['r5_by_bucket'][b]):>15s}" for r in reports))

    if reports[0].get("gold12_heldout"):
        print("\n=== 4. GOLD12 HELD-OUT HW (629 crops, 12 unseen pages) BY WIDTH BUCKET ===")
        print(hdr2); print("-" * len(hdr2))
        for b in BUCKETS:
            n = reports[0]["gold12_heldout"]["by_bucket"][b]["n"]
            print(f"{b:10s} | {n:4d} | " + " | ".join(f"{fmt(r['gold12_heldout']['by_bucket'][b]):>15s}" for r in reports))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
