"""Frozen menu cohort definitions, loading and group metrics."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
from typing import Any
from PIL import Image
import torch
from .label_normalization import normalize_digits, normalize_parentheses
from .data import edit_distance as _levenshtein
from .model import MenuRecognizer, ARCH_SPECS, load_recognizer_state
from .checkpointing import resolve_checkpoint_state

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "outputs/recognition/experiments/l2_v13_oov76_a4b2_20261130"
LEDGER_P = EXP_DIR / "manifests/new_char_ledger.json"
LABELS_2259 = ROOT / "reviews/menu_2259_manual_labels.json"
LABELS_BATCH6 = ROOT / "reviews/menu_batch6_manual_labels.json"

PRIOR_MANIFESTS = [
    ("Phase1_VAL", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_val.jsonl"),
    ("Phase1_TEST", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/eval_test.jsonl"),
    ("Phase2_VAL", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_val.jsonl"),
    ("Phase2_TEST", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/eval_test.jsonl"),
    ("Batch5_VAL", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_val.jsonl"),
    ("Batch5_TEST", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/eval_test.jsonl"),
]

BATCH6_MANIFESTS = [
    ("Batch6_VAL", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/eval_val.jsonl"),
    ("Batch6_TEST", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/eval_test.jsonl"),
]


def load_arm_with_vocab(ckpt: Path, arm: str, vocab_path: Path, device: torch.device):
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    chars = vocab["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    sd, _, _, _ = resolve_checkpoint_state(ckpt, arm_key=arm)
    model = MenuRecognizer(len(chars) + 1, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    load_recognizer_state(model, sd)
    model.to(device).eval()
    return model, c2i, i2c

def preload(manifests: list[tuple[str, Path]], label_by_pid: dict[str, dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    loaded = []
    for sname, mp in manifests:
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        entries = []
        for r in rows:
            ip = Path(r.get("image_abs") or (mp.parent / r.get("ctc_crop", "")))
            tr = str(r.get("text") or r.get("canonical_text") or "").strip().replace("（", "(").replace("）", ")")
            if not ip.is_file() or not tr:
                continue
            pid = str(r.get("page_id") or r.get("source_menu") or r.get("crop_id", "").split("__")[0])
            lrec = label_by_pid.get(pid, {})
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                if rgb.height != 64:
                    nw = max(1, int(round(rgb.width * 64.0 / rgb.height)))
                    rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
                else:
                    rgb = rgb.copy()
            entries.append({
                "rgb": rgb,
                "ori": int(r.get("orientation_flag", 0)),
                "text": tr,
                "rating": str(lrec.get("label") or r.get("manual_rating") or "?"),
                "is_hw": bool(lrec.get("heavily_handwritten", r.get("heavily_handwritten", False))),
            })
        loaded.append((sname, entries))
    return loaded

def score_group(loaded, preds_by_split: dict[str, list[str]], new_chars_set: set[str]) -> dict[str, Any]:
    def new_st(): return {"crops": 0, "exact": 0, "edits": 0, "chars": 0}
    def add_st(st, ed, nc, ex):
        st["crops"] += 1; st["exact"] += 1 if ex else 0; st["edits"] += ed; st["chars"] += nc
    def fmt_st(st):
        return {
            "crops": st["crops"],
            "cer_pct": round(100.0 * st["edits"] / max(1, st["chars"]), 2),
            "exact_pct": round(100.0 * st["exact"] / max(1, st["crops"]), 2),
        }

    overall = new_st()
    by_width = defaultdict(new_st)
    by_hw = defaultdict(new_st)
    by_cross = defaultdict(new_st)
    oov_st = new_st()
    for sname, entries in loaded:
        for pr, e in zip(preds_by_split[sname], entries):
            tr = e["text"]
            ed = _levenshtein(pr, tr); nc = len(tr); ex = (pr == tr)
            hw_k = "heavily_handwritten" if e["is_hw"] else "standard"
            w_k = "gt_512" if e["rgb"].width > 512 else "le_512"
            add_st(overall, ed, nc, ex)
            add_st(by_width[w_k], ed, nc, ex)
            add_st(by_hw[hw_k], ed, nc, ex)
            add_st(by_cross[f"rating_{e['rating']}__{hw_k}"], ed, nc, ex)
            if any(ch in new_chars_set for ch in tr):
                add_st(oov_st, ed, nc, ex)
    return {
        "overall": fmt_st(overall),
        "by_width": {k: fmt_st(by_width[k]) for k in ("le_512", "gt_512") if k in by_width},
        "by_hw": {k: fmt_st(v) for k, v in sorted(by_hw.items())},
        "rating_x_hw": {k: fmt_st(v) for k, v in sorted(by_cross.items())},
        "oov76_heldout": fmt_st(oov_st),
    }

CLEAN_V2_MANIFEST = ROOT / "data/processed/recognition/clean_heldout_v2_20261201/clean_heldout_v2.jsonl"

def load_clean_v2(manifest_p: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with manifest_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            with Image.open(r["image_abs"]) as im:
                rgb = im.convert("RGB")
                if rgb.height != 64:
                    nw = max(8, int(round(rgb.width * 64.0 / max(1, rgb.height))))
                    rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            txt = normalize_digits(normalize_parentheses(str(r["text"]))).strip()
            by_split[r["split"]].append({
                "rgb": rgb,
                "ori": int(r["orientation_flag"]),
                "text": txt,
                "rating": str(r.get("rating") or ""),
                "is_hw": bool(r.get("is_hw", False)),
            })
    return [(k, by_split[k]) for k in sorted(by_split.keys())]


