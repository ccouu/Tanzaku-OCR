from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

WORKSPACE = pathlib.Path(r"D:\profolio\japanese_translation").resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from src.recognition.eval_magazine_experiment import _load_arm
from src.recognition.manifest_schema import canonicalize_text, ctc_min_frames, model_output_frames

STEP1000_CKPT = WORKSPACE / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt"
STEP1000_VOCAB = WORKSPACE / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/payload/target_vocab_active.json"
CROPS_ROOT = WORKSPACE / "data/processed/recognition/magazine_ppv6_corrected_20261124/ppv6_crops"
EXP_DIR = WORKSPACE / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"
OUT_WIN_DIR = EXP_DIR / "prep/long_aligned_windows"


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def _full_strip_log_probs(model: torch.nn.Module, im_rgb: Image.Image, ori_flag: int, device: torch.device) -> np.ndarray:
    """Compute stitched [T, V] log_softmax over full width W (H=64) using overlapping 512px windows."""
    w, h = im_rgb.size
    assert h == 64
    arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [64, W, 3]
    total_T = max(1, w // 4)
    # Stitch windows with center-weighted blending on overlap
    win_w = 512
    step = 400
    starts = list(range(0, max(1, w - win_w + 1), step))
    if starts[-1] + win_w < w:
        starts.append(max(0, w - win_w))

    acc_lp = None
    acc_wt = np.zeros((total_T, 1), dtype=np.float32)
    with torch.inference_mode():
        for sx in starts:
            ex = min(w, sx + win_w)
            patch = arr[:, sx:ex, :]
            pw = ex - sx
            if pw < win_w:
                pad = np.zeros((64, win_w - pw, 3), dtype=np.float32)
                patch = np.concatenate([patch, pad], axis=1)
            x = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
            ori = torch.tensor([ori_flag], dtype=torch.long, device=device)
            lengths = torch.tensor([max(1, pw // 4)], dtype=torch.long, device=device)
            logits = model(x, orientation=ori, lengths=lengths)  # [1, T_win, V] or [T_win, 1, V]
            if logits.dim() == 3 and logits.shape[0] == 1:
                lp = F.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
            else:
                lp = F.log_softmax(logits[:, 0, :].float(), dim=-1).cpu().numpy()
            t0 = sx // 4
            t_valid = min(lp.shape[0], total_T - t0, max(1, pw // 4))
            if acc_lp is None:
                acc_lp = np.zeros((total_T, lp.shape[1]), dtype=np.float32)
            # Triangular weight favoring window interior
            idx = np.arange(t_valid, dtype=np.float32)
            wt = 1.0 - np.abs(idx - (t_valid - 1) / 2.0) / max(1.0, t_valid / 2.0)
            wt = np.clip(wt, 0.05, 1.0)[:, None]
            acc_lp[t0 : t0 + t_valid] += lp[:t_valid] * wt
            acc_wt[t0 : t0 + t_valid] += wt
    acc_lp = acc_lp / np.maximum(acc_wt, 1e-6)
    return acc_lp


def _viterbi_ctc_align(log_probs: np.ndarray, target_ids: list[int], blank_id: int = 0) -> list[tuple[int, int]] | None:
    """Exact CTC Viterbi forced alignment returning (t_start, t_end) frame interval for each target char."""
    T, V = log_probs.shape
    L = len(target_ids)
    # Extended sequence: [blank, c0, blank, c1, ..., c_{L-1}, blank], length 2L+1
    ext = [blank_id]
    for cid in target_ids:
        ext.append(cid)
        ext.append(blank_id)
    S = len(ext)
    if T < ctc_min_frames("a" * L):
        return None

    NEG_INF = -1e18
    dp = np.full((T, S), NEG_INF, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T):
        lp_t = log_probs[t]
        for s in range(S):
            best_val = dp[t - 1, s]
            best_prev = s
            if s > 0 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1
            if s > 1 and ext[s] != blank_id and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best_val:
                best_val = dp[t - 1, s - 2]
                best_prev = s - 2
            dp[t, s] = best_val + lp_t[ext[s]]
            bp[t, s] = best_prev

    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_s] <= NEG_INF / 2:
        return None

    path = [0] * T
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Extract frame span for each char state s = 2*i + 1
    spans: list[tuple[int, int]] = []
    for i in range(L):
        s_char = 2 * i + 1
        ts = [t for t, st in enumerate(path) if st == s_char]
        if not ts:
            return None
        spans.append((ts[0], ts[-1]))
    return spans


def main() -> None:
    OUT_WIN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, c2i, i2c, _ = _load_arm(STEP1000_CKPT, "raw", STEP1000_VOCAB, device)

    labeled = [
        json.loads(l)
        for l in (CROPS_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    long_train_ok = [
        r
        for r in labeled
        if r["split"] == "train"
        and str(r.get("status", "")).upper() == "OK"
        and str(r.get("text", "")).strip()
        and int(r["ctc_wh"][0]) > 512
    ]
    print(f"[align] Inspecting {len(long_train_ok)} TRAIN OK crops with W > 512...")

    accepted_windows: list[dict[str, Any]] = []
    excluded_lines: list[dict[str, Any]] = []
    reason_counts: Counter = Counter()
    qa_samples: list[tuple[str, Image.Image]] = []

    for r in long_train_ok:
        cid = r["crop_id"]
        orig_txt = str(r["text"]).strip()
        canon_txt = canonicalize_text(orig_txt)
        if not canon_txt:
            reason_counts["empty_canonical"] += 1
            excluded_lines.append({"crop_id": cid, "reason": "empty_canonical", "text": orig_txt})
            continue
        oov = [ch for ch in canon_txt if ch not in c2i]
        if oov:
            reason_counts["contains_oov_for_source_aligner"] += 1
            excluded_lines.append({"crop_id": cid, "reason": "contains_oov_for_source_aligner", "oov": sorted(set(oov)), "text": orig_txt})
            continue

        src_path = CROPS_ROOT / r["ctc_crop"]
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        ori_flag = int(r.get("orientation_flag", 0))

        lp = _full_strip_log_probs(model, im_rgb, ori_flag, device)
        # Greedy decode check to verify aligner isn't lost on unreadable/dark line
        pred_ids = lp.argmax(axis=-1).tolist()
        collapsed = []
        prev = -1
        for pid in pred_ids:
            if pid != prev and pid != 0:
                collapsed.append(i2c.get(pid, ""))
            prev = pid
        pred_txt = "".join(collapsed)
        cer = _levenshtein(pred_txt, canon_txt) / max(1, len(canon_txt))
        if cer > 0.35:
            reason_counts["low_alignment_confidence_cer_gt_0.35"] += 1
            excluded_lines.append({"crop_id": cid, "width": w, "reason": "low_alignment_confidence_cer_gt_0.35", "cer": round(cer, 3), "text": orig_txt, "pred": pred_txt})
            continue

        tids = [c2i[ch] for ch in canon_txt]
        spans = _viterbi_ctc_align(lp, tids, blank_id=0)
        if spans is None:
            reason_counts["viterbi_align_failed"] += 1
            excluded_lines.append({"crop_id": cid, "width": w, "reason": "viterbi_align_failed", "text": orig_txt})
            continue

        # Compute per-column ink energy (deviation from local background median) for clean valley snapping
        gray = np.asarray(im_rgb.convert("L"), dtype=np.float32)
        band = gray[10:54, :]  # central 44px height
        bg_val = float(np.median(band))
        col_ink = np.mean(np.abs(band - bg_val), axis=0)  # [W]
        # Smooth slightly (3px)
        col_ink_s = np.convolve(col_ink, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        ink_thresh = float(np.percentile(col_ink_s, 30)) + 4.0

        # Greedily partition into <=512px windows at clean inter-char ink valleys
        windows: list[tuple[int, int, str]] = []
        cur_char_start = 0
        cur_x_start = 0
        L = len(canon_txt)
        failed_split = False
        while cur_char_start < L:
            # Find furthest char index k where window [cur_x_start, cut_x] <= 512px with a clean background valley
            best_k = -1
            best_cut_x = w
            for k in range(cur_char_start, L):
                if k == L - 1:
                    end_x = w
                    valley_ok = True
                else:
                    mid_t = 0.5 * (spans[k][1] + spans[k + 1][0])
                    raw_x = int(round((mid_t + 0.5) * 4.0))
                    lo = max(cur_x_start + 16, raw_x - 16)
                    hi = min(w - 8, raw_x + 17)
                    if hi <= lo:
                        valley_ok = False
                        end_x = raw_x
                    else:
                        rel_min = int(np.argmin(col_ink_s[lo:hi]))
                        end_x = lo + rel_min
                        valley_ok = bool(col_ink_s[end_x] <= ink_thresh)
                if end_x - cur_x_start <= 512:
                    if valley_ok:
                        best_k = k
                        best_cut_x = end_x
                else:
                    break
            if best_k < cur_char_start or (best_k - cur_char_start + 1) < 2:
                failed_split = True
                break
            sub_txt = canon_txt[cur_char_start : best_k + 1]
            sub_w = best_cut_x - cur_x_start
            if sub_w < 24 or sub_w > 512 or model_output_frames(sub_w, 4) < ctc_min_frames(sub_txt):
                failed_split = True
                break
            windows.append((cur_x_start, best_cut_x, sub_txt))
            cur_char_start = best_k + 1
            cur_x_start = best_cut_x

        if failed_split or not windows:
            reason_counts["no_clean_cut_boundary"] += 1
            excluded_lines.append({"crop_id": cid, "width": w, "reason": "no_clean_cut_boundary", "text": orig_txt})
            continue

        # Save aligned window crops
        for w_idx, (x0, x1, sub_txt) in enumerate(windows):
            sub_im = im_rgb.crop((x0, 0, x1, 64))
            win_id = f"{cid}__win{w_idx:02d}"
            win_path = OUT_WIN_DIR / f"{win_id}.png"
            sub_im.save(win_path, format="PNG", compress_level=3)
            accepted_windows.append({
                "crop_id": win_id,
                "parent_crop_id": cid,
                "source_menu": r["source_menu"],
                "original_text": sub_txt,
                "canonical_text": sub_txt,
                "src_ctc_path": str(win_path),
                "native_width": x1 - x0,
                "native_height": 64,
                "orientation_flag": ori_flag,
                "split": "train",
                "text": sub_txt,
                "window_x_range": [x0, x1],
                "parent_width": w,
                "aligner_line_cer": round(cer, 4),
            })
            if len(qa_samples) < 24:
                qa_samples.append((f"{win_id} (x={x0}..{x1}/{w}, cer={cer:.2f}) | {sub_txt}", sub_im))

    # Write accepted windows manifest + audit + QA contact sheet
    (EXP_DIR / "prep/long_aligned_windows.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in accepted_windows) + ("\n" if accepted_windows else ""),
        encoding="utf-8",
    )
    audit = {
        "total_long_train_ok": len(long_train_ok),
        "lines_recovered_via_ctc_alignment": len({w["parent_crop_id"] for w in accepted_windows}),
        "aligned_windows_created": len(accepted_windows),
        "lines_excluded": len(excluded_lines),
        "exclusion_reasons": dict(reason_counts),
        "excluded_sample": excluded_lines[:15],
    }
    (EXP_DIR / "prep/long_window_alignment_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    if qa_samples:
        row_h = 92
        sheet = Image.new("RGB", (600, row_h * len(qa_samples)), (20, 24, 30))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, im_s) in enumerate(qa_samples):
            y0 = idx * row_h
            sheet.paste(im_s, (8, y0 + 22))
            draw.text((8, y0 + 4), lbl[:95], fill=(235, 240, 245))
        sheet.save(EXP_DIR / "prep/long_window_boundary_qa.jpg", format="JPEG", quality=92)

    print("[align] AUDIT:", json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
