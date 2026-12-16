"""CTC Exact-Match Slicing (`src/recognition/ctc_slicer.py`).

Generates high-confidence 1-2 character real-camera crops directly from longer (>4 char)
real training strips where a teacher CTC recognizer (e.g. L5A/L5B) achieves Exact Match
against ground truth.

Key design principles:
1. Zero extra PNG bloat: emits virtual manifest rows (`crop_x0`, `crop_x1`, `valid_width`)
   consumed natively by `src/recognition/trainer_v2.py` (`_load_crop_rgb_f32`).
2. Runs directly on Colab GPU against already-staged training manifests (no local dummy
   images, no extra uploads).
3. Three quality safeguards:
   - Exact-match + per-character peak confidence (`>= 0.85`) + CTC blank-valley gate (`>= 0.60`).
   - Ink-valley snap (`+-8 px` around the CTC midpoint) so cuts never slice through a stroke.
   - Randomized outward bleed bias (`+2..+6 px`) so target characters stay 100% visible
     while exposing realistic cross-over neighbor bleed at the crop boundaries.
4. Strict train-only split hygiene: never slice held-out validation/test manifests into train.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time
from typing import Any
import unicodedata

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer

PUNCT_EDGE_RE = re.compile(r"^[、。,.・!！?？()（）「」【】≪≫\[\]{}〜~ー\-_/／:：;；+＋*＊◎●○★☆◆◇■□▲△▼▽♪￥¥$]+")
PUNCT_TAIL_RE = re.compile(r"[、。,.・!！?？()（）「」【】≪≫\[\]{}〜~:：;；+＋*＊◎●○★☆◆◇■□▲△▼▽♪￥¥$]+$")


def norm_text_exact(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"\s+", "", s).strip()


def greedy_spans_from_logp(logp_tv: torch.Tensor, id_to_char: dict[int, str]) -> tuple[str, list[dict[str, Any]], list[float]]:
    """Decode (T, V) log-probabilities into greedy text, per-char frame spans, and blank probs."""
    probs = logp_tv.exp()
    ids = probs.argmax(dim=-1).tolist()
    p_max = probs.max(dim=-1).values.tolist()
    p_blk = probs[:, 0].tolist()

    spans: list[dict[str, Any]] = []
    prev = 0
    cur_frames: list[tuple[int, float]] = []
    for t, idx in enumerate(ids):
        if idx != 0 and idx == prev:
            cur_frames.append((t, p_max[t]))
        else:
            if cur_frames:
                best_t, best_p = max(cur_frames, key=lambda x: x[1])
                ch = id_to_char.get(prev, "")
                if ch:
                    spans.append({
                        "ch": ch,
                        "t_start": cur_frames[0][0],
                        "t_end": cur_frames[-1][0],
                        "t_peak": best_t,
                        "prob": best_p,
                    })
                cur_frames = []
            if idx != 0:
                cur_frames = [(t, p_max[t])]
        prev = idx
    if cur_frames:
        best_t, best_p = max(cur_frames, key=lambda x: x[1])
        ch = id_to_char.get(prev, "")
        if ch:
            spans.append({
                "ch": ch,
                "t_start": cur_frames[0][0],
                "t_end": cur_frames[-1][0],
                "t_peak": best_t,
                "prob": best_p,
            })
    return "".join(s["ch"] for s in spans), spans, p_blk


def snap_ink_valley(img_u8: np.ndarray, x_center: float, search_rad: int = 8) -> int:
    """Snap x_center to the lowest ink-energy column within +-search_rad pixels."""
    _, W, _ = img_u8.shape
    gray = img_u8.mean(axis=2)
    bg = float(np.median(gray))
    ink = np.abs(gray - bg).mean(axis=0)
    lo = max(1, int(round(x_center)) - search_rad)
    hi = min(W - 2, int(round(x_center)) + search_rad)
    if lo >= hi:
        return int(np.clip(round(x_center), 0, W - 1))
    return lo + int(np.argmin(ink[lo : hi + 1]))


def slice_exact_match_record(
    rec: dict[str, Any],
    img_u8: np.ndarray,
    spans: list[dict[str, Any]],
    p_blk: list[float],
    rng: random.Random,
    *,
    lengths: tuple[int, ...] = (1, 2),
    max_slices_per_crop: int = 2,
    skip_first_k: int = 0,
    min_char_prob: float = 0.85,
    min_blank_prob: float = 0.60,
    ink_search_rad: int = 8,
    bleed_min_px: int = 2,
    bleed_max_px: int = 6,
    min_px_per_char: int = 16,
    stride_px: float = 4.0,
    aug_mode: str = "heavy_real",
) -> list[dict[str, Any]]:
    """Extract up to `max_slices_per_crop` virtual 1-2 char slice records from one exact-matched parent."""
    _, W, _ = img_u8.shape
    n_ch = len(spans)
    candidates: list[tuple[int, int, bool]] = []

    for slen in lengths:
        if n_ch <= slen:
            continue
        for s_idx in range(0, n_ch - slen + 1):
            e_idx = s_idx + slen - 1
            sub_text = "".join(spans[k]["ch"] for k in range(s_idx, e_idx + 1))
            if not sub_text or PUNCT_EDGE_RE.search(sub_text) or PUNCT_TAIL_RE.search(sub_text):
                continue
            if min(spans[k]["prob"] for k in range(s_idx, e_idx + 1)) < min_char_prob:
                continue
            ok = True
            if s_idx > 0:
                t_lo, t_hi = spans[s_idx - 1]["t_end"], spans[s_idx]["t_start"]
                if t_hi - t_lo > 1 and max(p_blk[t_lo + 1 : t_hi]) < min_blank_prob:
                    ok = False
            if ok and e_idx < n_ch - 1:
                t_lo, t_hi = spans[e_idx]["t_end"], spans[e_idx + 1]["t_start"]
                if t_hi - t_lo > 1 and max(p_blk[t_lo + 1 : t_hi]) < min_blank_prob:
                    ok = False
            if ok:
                is_interior = (s_idx > 0) and (e_idx < n_ch - 1)
                candidates.append((s_idx, e_idx, is_interior))

    if not candidates:
        return []

    # Prefer interior slices (stronger de-lexicalization + dual-sided bleed exposure)
    rng.shuffle(candidates)
    candidates.sort(key=lambda c: (0 if c[2] else 1))
    if skip_first_k > 0:
        candidates = candidates[skip_first_k:]

    out: list[dict[str, Any]] = []
    used_spans: set[tuple[int, int]] = set()
    parent_id = str(rec.get("record_id") or rec.get("crop_id") or Path(str(rec.get("image_rel", ""))).stem)

    for s_idx, e_idx, _ in candidates:
        if len(out) >= max_slices_per_crop:
            break
        if (s_idx, e_idx) in used_spans:
            continue

        bleed_l = rng.randint(bleed_min_px, bleed_max_px)
        bleed_r = rng.randint(bleed_min_px, bleed_max_px)

        if s_idx == 0:
            x_left = 0
        else:
            t_mid = 0.5 * (spans[s_idx - 1]["t_peak"] + spans[s_idx]["t_peak"])
            x_val = snap_ink_valley(img_u8, stride_px * t_mid + 0.5 * stride_px, search_rad=ink_search_rad)
            x_left = max(0, x_val - bleed_l)

        if e_idx == n_ch - 1:
            x_right = W
        else:
            t_mid = 0.5 * (spans[e_idx]["t_peak"] + spans[e_idx + 1]["t_peak"])
            x_val = snap_ink_valley(img_u8, stride_px * t_mid + 0.5 * stride_px, search_rad=ink_search_rad)
            x_right = min(W, x_val + bleed_r)

        slen = e_idx - s_idx + 1
        crop_w = x_right - x_left
        if crop_w < min_px_per_char * slen:
            continue

        sub_text = "".join(spans[k]["ch"] for k in range(s_idx, e_idx + 1))
        used_spans.add((s_idx, e_idx))
        out.append({
            "record_id": f"{parent_id}__ctcslice_{s_idx}_{e_idx}",
            "parent_id": rec.get("parent_id") or parent_id,
            "image_rel": rec["image_rel"],
            "crop_x0": int(x_left),
            "crop_x1": int(x_right),
            "valid_width": int(crop_w),
            "canonical_text": sub_text,
            "text": sub_text,
            "orientation_flag": int(rec.get("orientation_flag", 1 if rec.get("is_vertical") else 0)),
            "is_negative": False,
            "aug_mode": aug_mode,
            "source": f"ctc_slice_{slen}ch",
            "slice_len": slen,
            "slice_min_prob": round(min(spans[k]["prob"] for k in range(s_idx, e_idx + 1)), 4),
        })
    return out


def generate_ctc_slices_manifest(
    manifest_paths: list[Path],
    base_dir: Path,
    teacher_ckpt: Path,
    teacher_arch: str,
    vocab_path: Path,
    out_jsonl: Path,
    *,
    min_parent_chars: int = 5,
    max_slices_per_crop: int = 2,
    skip_first_k: int = 0,
    lengths: tuple[int, ...] = (1, 2),
    min_char_prob: float = 0.85,
    min_blank_prob: float = 0.60,
    bleed_min_px: int = 2,
    bleed_max_px: int = 6,
    batch_size: int = 64,
    seed: int = 20261216,
    aug_mode: str = "heavy_real",
) -> dict[str, Any]:
    """Run batched teacher CTC inference over training manifests and write virtual 1-2 char slice JSONL."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vobj = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab_chars = (vobj.get("characters") or vobj.get("chars")) if isinstance(vobj, dict) else vobj
    if not vocab_chars:
        raise ValueError(f"Could not find character list in vocab file: {vocab_path}")
    id_to_char = {i + 1: ch for i, ch in enumerate(vocab_chars)}
    vocab_set = set(vocab_chars)

    model = MenuRecognizer(len(vocab_chars) + 1, pretrained=False, **ARCH_SPECS[teacher_arch]).to(device).eval()
    sd, _, _, _ = resolve_checkpoint_state(teacher_ckpt, arm_key="ema")
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("aux_spatial.") and k != "spatial_gate_alpha"}, strict=True)

    # Deduplicate eligible >4-char real training parents by image_rel
    seen_imgs: set[str] = set()
    parents: list[dict[str, Any]] = []
    for mp in manifest_paths:
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("is_negative") or r.get("is_negative_blank") or r.get("crop_x1") is not None:
                continue
            img_rel = str(r.get("image_rel") or r.get("ctc_abs") or "")
            if not img_rel or img_rel in seen_imgs:
                continue
            gt = norm_text_exact(str(r.get("canonical_text") or r.get("text") or ""))
            if len(gt) < min_parent_chars or any(c not in vocab_set for c in gt):
                continue
            seen_imgs.add(img_rel)
            r["image_rel"] = img_rel
            r["_gt_norm"] = gt
            parents.append(r)

    n_exact = 0
    n_slices_1 = 0
    n_slices_2 = 0
    all_slices: list[dict[str, Any]] = []

    for i in range(0, len(parents), batch_size):
        chunk = parents[i : i + batch_size]
        tensors, oris, vws, metas = [], [], [], []
        for r in chunk:
            p = Path(r["image_rel"])
            if not p.is_absolute():
                p = base_dir / p
            if not p.is_file():
                continue
            with Image.open(p) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.height != 64:
                    nw = max(8, int(round(im_rgb.width * 64.0 / im_rgb.height)))
                    im_rgb = im_rgb.resize((nw, 64), Image.BILINEAR)
                arr_u8 = np.asarray(im_rgb, dtype=np.uint8)
            W = arr_u8.shape[1]
            if W < 64:
                continue
            vw = min(int(r.get("valid_width") or W), W)
            arr_u8 = arr_u8[:, :vw, :]
            arr = arr_u8.astype(np.float32) / 255.0
            arr = (arr - arr.mean(axis=(0, 1), keepdims=True)) / np.maximum(arr.std(axis=(0, 1), keepdims=True), 0.05)
            tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))
            oris.append(int(r.get("orientation_flag", 1 if r.get("is_vertical") else 0)))
            vws.append(vw)
            metas.append((r, arr_u8))

        if not tensors:
            continue
        max_w = ((max(t.shape[2] for t in tensors) + 15) // 16) * 16
        x = torch.zeros((len(tensors), 3, 64, max_w), dtype=torch.float32)
        for j, t in enumerate(tensors):
            x[j, :, :, : t.shape[2]] = t
        ori_t = torch.tensor(oris, dtype=torch.long, device=device)
        fl = torch.tensor([max(1, (w + 3) // 4) for w in vws], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            lg = model(x.to(device), ori_t, fl).transpose(0, 1).float()
            logp = F.log_softmax(lg, dim=-1).cpu()
        fl_list = fl.cpu().tolist()

        for idx, (r, arr_u8) in enumerate(metas):
            lp_tv = logp[idx, : fl_list[idx], :]
            pred, spans, p_blk = greedy_spans_from_logp(lp_tv, id_to_char)
            gt = r["_gt_norm"]
            if norm_text_exact(pred) != gt or len(spans) != len(gt):
                continue
            n_exact += 1
            sl_list = slice_exact_match_record(
                r, arr_u8, spans, p_blk, rng,
                lengths=lengths,
                max_slices_per_crop=max_slices_per_crop,
                skip_first_k=skip_first_k,
                min_char_prob=min_char_prob,
                min_blank_prob=min_blank_prob,
                bleed_min_px=bleed_min_px,
                bleed_max_px=bleed_max_px,
                aug_mode=aug_mode,
            )
            for sl in sl_list:
                all_slices.append(sl)
                if sl["slice_len"] == 1:
                    n_slices_1 += 1
                elif sl["slice_len"] == 2:
                    n_slices_2 += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for sl in all_slices:
            f.write(json.dumps(sl, ensure_ascii=False) + "\n")

    summary = {
        "parents_eligible": len(parents),
        "exact_match_parents": n_exact,
        "total_slices": len(all_slices),
        "slices_1ch": n_slices_1,
        "slices_2ch": n_slices_2,
        "out_jsonl": str(out_jsonl),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[CTC-SLICER] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab-ready CTC Exact-Match Slicer (virtual crop_x0/crop_x1 JSONL)")
    ap.add_argument("--manifest", action="append", required=True, help="One or more TRAIN JSONL manifests")
    ap.add_argument("--base-dir", type=str, required=True, help="Base directory for relative image_rel paths")
    ap.add_argument("--teacher-ckpt", type=str, required=True, help="Teacher checkpoint (e.g. L5A/L5B EMA)")
    ap.add_argument("--teacher-arch", type=str, default="l5_mnv4m_h4_conformer2")
    ap.add_argument("--vocab", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--min-parent-chars", type=int, default=5)
    ap.add_argument("--max-slices-per-crop", type=int, default=2)
    ap.add_argument("--skip-first-k", type=int, default=0, help="Skip first K spans per parent (with same seed) to emit strictly disjoint new slices")
    ap.add_argument("--min-char-prob", type=float, default=0.85)
    ap.add_argument("--min-blank-prob", type=float, default=0.60)
    ap.add_argument("--bleed-min-px", type=int, default=2)
    ap.add_argument("--bleed-max-px", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--aug-mode", type=str, default="heavy_real")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    generate_ctc_slices_manifest(
        manifest_paths=[Path(m) for m in args.manifest],
        base_dir=Path(args.base_dir),
        teacher_ckpt=Path(args.teacher_ckpt),
        teacher_arch=args.teacher_arch,
        vocab_path=Path(args.vocab),
        out_jsonl=Path(args.out),
        min_parent_chars=args.min_parent_chars,
        max_slices_per_crop=args.max_slices_per_crop,
        skip_first_k=args.skip_first_k,
        min_char_prob=args.min_char_prob,
        min_blank_prob=args.min_blank_prob,
        bleed_min_px=args.bleed_min_px,
        bleed_max_px=args.bleed_max_px,
        batch_size=args.batch_size,
        seed=args.seed,
        aug_mode=args.aug_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
