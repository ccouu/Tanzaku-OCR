"""Batched canonical log probabilities for overlapping H64 evaluation windows."""
from collections import defaultdict
import torch
import torch.nn.functional as F
from .canonical_ctc import fold_parenthesis_logits
from .long_line_inference import window_ranges, stitch_window_logps
from .preprocessing import V2_RECOGNIZER_BUCKETS, preprocess_crop_per_crop_std


def menu_log_probs(model, entries, c2i, device):
    by_bucket: dict[int, list[tuple[int, int, torch.Tensor, int, int]]] = defaultdict(list)
    item_ranges: list[list[tuple[int, int]]] = []
    for idx, e in enumerate(entries):
        rgb, ori, w = e["rgb"], e["ori"], e["rgb"].width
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
        for bucket, group in by_bucket.items():
            for s in range(0, len(group), 64):
                chunk = group[s : s + 64]
                xs = torch.stack([g[2] for g in chunk], dim=0).to(device)
                oris = torch.tensor([g[3] for g in chunk], dtype=torch.int64, device=device)
                vts = torch.tensor([g[4] for g in chunk], dtype=torch.int64, device=device)
                logits = model(xs, oris, vts).detach().cpu().float()
                folded = fold_parenthesis_logits(logits, c2i, drop_aliases=False)
                for b_i, (orig_idx, win_i, _, _, vt) in enumerate(chunk):
                    item_logps[orig_idx][win_i] = F.log_softmax(folded[:vt, b_i, :], dim=-1)

    return [stitch_window_logps(parts, ranges) for parts, ranges in zip(item_logps, item_ranges)]
