#!/usr/bin/env python3
"""Head-to-head evaluation: L4_v19 (2-ep polish EMA) vs promoted champion L4_v18 (EMA)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.eval_l4_v16_vs_l4_v15 import (
    B8_BLANKS, B8_MASKED_DIR, B8_TEST, CLEAN_HELDOUT_FILES, LABELS_2259, LABELS_B7,
    load_model, predict_items, score_blanks, score_preds,
)
from collections import defaultdict

V18_CKPT = ROOT / "checkpoints/l4_v18/epoch_05.pt"
V18_VOCAB = ROOT / "checkpoints/l4_v18/vocab.json"
V19_DIR = ROOT / "outputs/recognition/training_runs/l4_v19_polish_20261206"
V19_EP1 = V19_DIR / "checkpoints/polish_2ep/epoch_01.pt"
V19_EP2 = V19_DIR / "checkpoints/polish_2ep/epoch_02.pt"


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vchars = list(json.loads(V18_VOCAB.read_text(encoding="utf-8"))["characters"])

    b8_unmasked, b8_masked, b8_masked_only_idx = [], [], []
    for ln in B8_TEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        p_orig = Path(r["image_abs"])
        if not p_orig.is_file(): continue
        cid = str(r["crop_id"])
        p_mask = B8_MASKED_DIR / f"{cid}.png"
        meta = {"crop_id": cid, "gt": str(r["text"]).strip(), "orientation_flag": int(r.get("orientation_flag", 0)),
                "rating": str(r.get("manual_rating", "5")), "hw": bool(r.get("heavily_handwritten", False))}
        b8_unmasked.append({**meta, "img_path": str(p_orig)})
        if p_mask.is_file():
            b8_masked_only_idx.append(len(b8_masked))
            b8_masked.append({**meta, "img_path": str(p_mask)})
        else:
            b8_masked.append({**meta, "img_path": str(p_orig)})

    b8_test_blanks = []
    for ln in B8_BLANKS.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        if str(r.get("split")) == "test" and Path(r["image_abs"]).is_file():
            b8_test_blanks.append({"img_path": str(r["image_abs"]), "orientation_flag": int(r.get("orientation_flag", 0)), "gt": ""})

    menu_meta = {}
    for lf in (LABELS_2259, LABELS_B7):
        if lf.is_file():
            for v in json.loads(lf.read_text(encoding="utf-8")).get("labels", {}).values():
                menu_meta[str(v.get("page_id", ""))] = v

    clean_v3, seen_cids = [], set()
    for mf in CLEAN_HELDOUT_FILES:
        if not mf.is_file(): continue
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            r = json.loads(ln)
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            if cid in seen_cids: continue
            txt = str(r.get("text") or r.get("canonical_text") or "").strip().replace("（", "(").replace("）", ")")
            if not txt: continue
            p = Path(r["image_abs"]) if r.get("image_abs") else (mf.parent / str(r.get("ctc_crop") or r.get("image_rel") or ""))
            if not p.is_file(): continue
            seen_cids.add(cid)
            pid = str(r.get("page_id") or r.get("source_menu") or cid.split("__")[0])
            mm = menu_meta.get(pid, {})
            clean_v3.append({
                "crop_id": cid, "img_path": str(p), "gt": txt,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "rating": str(r.get("manual_rating") or mm.get("label") or "?"),
                "hw": bool(r.get("heavily_handwritten", mm.get("heavily_handwritten", False))),
            })

    report: dict[str, Any] = {}
    for name, ckpt in [("L4_v19_ep1_ema", V19_EP1), ("L4_v19_ep2_ema", V19_EP2)]:
        model, c2i, i2c = load_model(ckpt, vchars, device)
        p_b8_u = predict_items(model, c2i, i2c, b8_unmasked, device)
        p_b8_m = predict_items(model, c2i, i2c, b8_masked, device)
        p_b8_bl = predict_items(model, c2i, i2c, b8_test_blanks, device)
        p_v3 = predict_items(model, c2i, i2c, clean_v3, device)

        def split_by_hw(items, preds):
            std_i, std_p, hw_i, hw_p = [], [], [], []
            for it, pr in zip(items, preds):
                (hw_i if it["hw"] else std_i).append(it)
                (hw_p if it["hw"] else std_p).append(pr)
            return {"overall": score_preds(items, preds), "printed": score_preds(std_i, std_p), "handwritten": score_preds(hw_i, hw_p)}

        def r5_r4_hw(items, preds):
            buckets = defaultdict(lambda: ([], []))
            for it, pr in zip(items, preds):
                k = f"R{it['rating']}_{'hw' if it['hw'] else 'std'}"
                buckets[k][0].append(it); buckets[k][1].append(pr)
            return {k: score_preds(v[0], v[1]) for k, v in sorted(buckets.items())}

        report[name] = {
            "batch8_eval_test_unmasked": split_by_hw(b8_unmasked, p_b8_u),
            "batch8_eval_test_masked": split_by_hw(b8_masked, p_b8_m),
            "batch8_test_blanks": score_blanks(p_b8_bl),
            "clean_heldout_v3": {**split_by_hw(clean_v3, p_v3), "by_rating_hw": r5_r4_hw(clean_v3, p_v3)},
        }
        del model
        torch.cuda.empty_cache()

    out_path = V19_DIR / "evaluation/l4_v19_vs_l4_v18_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
