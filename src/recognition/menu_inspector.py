"""L4 image inspector: pinned model, shared PPv6 crops and inspectable CTC decoding.

Paddle runs in its existing isolated environment. No VLM requests or registry writes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlparse
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from src.data.overlap_mask import warp_pipeline_crop_pair
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, decode_2ch_dbnet
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.char_lm_beam import DecodeConfig, ImmutableCharNGramLM, decode_with_config
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.label_normalization import normalize_digits, normalize_parentheses
from src.recognition.long_line_inference import bucket_image, window_ranges, owned_frame_slices, stitch_window_logps
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.preprocessing import normalize_crop_tensor

ROOT = Path(__file__).resolve().parents[2]
UI = Path(__file__).with_name('menu_inspector.html')
from src.recognition.recognition_assets import CHARLM_V3 as DEFAULT_LM
MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 25_000_000
PIXEL_THRESHOLD_RANGE = (0.05, 0.95)
BOX_EXPANSION_RANGE = (0.0, 3.0)

BATCH8_VLM_LABELED = ROOT / 'data/processed/recognition/retty_batch8_500jp_20261205/vlm_r35_pending/labeled_crops.jsonl'
PADDLE_MULTILINE_QUARANTINE = ROOT / 'data/processed/recognition/multiline_cleaning_all_real_20261206/quarantined_multiline_all_real.jsonl'
MULTILINE_SOURCE_DIRS: dict[str, tuple[Path, ...]] = {
    'batch8_r35': (ROOT / 'data/processed/recognition/retty_batch8_500jp_20261205/oriented_sources',),
    'batch7_r45': (ROOT / 'data/processed/recognition/retty_quality_batch7_ppv6_20261202/oriented_sources',),
    'batch6_r35': (ROOT / 'data/processed/recognition/retty_quality_batch6_ppv6_20261130/oriented_sources',),
    'batch5': (ROOT / 'data/processed/recognition/retty_quality_batch5_ppv6_20261128/oriented_sources',),
    'phase2_b3b4': (
        ROOT / 'data/processed/recognition/retty_quality_batch3_ppv6_20261125/oriented_sources',
        ROOT / 'data/processed/recognition/retty_quality_batch4_ppv6_20261126/oriented_sources',
    ),
    'phase1_sel': (
        ROOT / 'data/raw/retty_menu_quality_300_20261121/accepted',
        ROOT / 'data/raw/retty_menu_quality_next300_20261122/accepted',
    ),
}


def _resolve_menu_source_image(dataset: str, page_id: str, explicit_rel: str = '') -> Path | None:
    if explicit_rel:
        cand = (ROOT / explicit_rel).resolve()
        if cand.is_file() and cand.is_relative_to(ROOT):
            return cand
    for folder in MULTILINE_SOURCE_DIRS.get(dataset, ()):
        for ext in ('.png', '.jpg', '.jpeg', '.webp'):
            cand = (folder / f'{page_id}{ext}').resolve()
            if cand.is_file() and cand.is_relative_to(ROOT):
                return cand
    return None


def build_multiline_menu_catalog(
    vlm_labeled_path: Path = BATCH8_VLM_LABELED,
    paddle_quarantine_path: Path = PADDLE_MULTILINE_QUARANTINE,
) -> dict[str, dict]:
    """Index existing real menus that have at least one multiline-flagged crop."""
    menus: dict[str, dict] = {}

    def ensure_entry(dataset: str, page_id: str, source_path: Path) -> dict:
        menu_id = f'{dataset}__{page_id}'
        entry = menus.get(menu_id)
        if entry is None:
            entry = {
                'id': menu_id,
                'dataset': dataset,
                'page_id': page_id,
                'source_path': source_path,
                'sources': set(),
                'multiline_crops': [],
                '_seen_crops': set(),
            }
            menus[menu_id] = entry
        return entry

    if vlm_labeled_path.is_file():
        with vlm_labeled_path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('status') != 'MULTILINE':
                    continue
                page_id = str(row.get('source_menu') or '')
                if not page_id:
                    continue
                source_path = _resolve_menu_source_image('batch8_r35', page_id, str(row.get('source_image') or ''))
                if source_path is None:
                    continue
                entry = ensure_entry('batch8_r35', page_id, source_path)
                entry['sources'].add('gemini_vlm')
                cid = str(row.get('crop_id') or '')
                if cid and cid in entry['_seen_crops']:
                    continue
                if cid:
                    entry['_seen_crops'].add(cid)
                entry['multiline_crops'].append({
                    'crop_id': cid,
                    'flag_source': 'gemini_vlm',
                    'text': str(row.get('text') or ''),
                    'raw_polygon': row.get('raw_polygon') or row.get('obb_polygon') or [],
                })

    if paddle_quarantine_path.is_file():
        with paddle_quarantine_path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                dataset = str(row.get('dataset') or '')
                page_id = str(row.get('page_id') or '')
                if not dataset or not page_id:
                    continue
                source_path = _resolve_menu_source_image(dataset, page_id)
                if source_path is None:
                    continue
                entry = ensure_entry(dataset, page_id, source_path)
                entry['sources'].add('paddle_vl')
                cid = str(row.get('crop_id') or '')
                if cid and cid in entry['_seen_crops']:
                    continue
                if cid:
                    entry['_seen_crops'].add(cid)
                entry['multiline_crops'].append({
                    'crop_id': cid,
                    'flag_source': 'paddle_vl',
                    'text': str(row.get('raw_paddle') or row.get('text') or ''),
                    'raw_polygon': [],
                })

    for entry in menus.values():
        entry['sources'] = sorted(entry['sources'])
        entry['multiline_count'] = len(entry['multiline_crops'])
        del entry['_seen_crops']
    return menus


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(text):
    return normalize_digits(normalize_parentheses(text)).strip()


def crop_asset(crop, kind, masked=False):
    variant = crop.get('neighbor_mask', {}).get(kind, {}).get('asset') if masked else None
    return variant or crop[f'{kind}_crop']


def model_assets(model_dir):
    """Support legacy pins and newer manifests with explicit checkpoint filenames."""
    manifest = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))
    checkpoint = model_dir / manifest.get('checkpoint_file', 'epoch_02.pt')
    vocab_path = model_dir / manifest.get('vocab_file', 'vocab.json')
    for path, key in ((checkpoint, 'checkpoint_sha256'), (vocab_path, 'vocab_sha256')):
        if sha(path) != manifest[key]:
            raise ValueError(f'Pinned asset checksum mismatch: {path}')
    return manifest, checkpoint, vocab_path



def top5_frames(logits, i2c):
    probabilities = logits.softmax(-1)
    values, ids = logits.topk(min(5, logits.shape[-1]), dim=-1)
    probs = probabilities.gather(-1, ids)
    return [[{'id': int(cid), 'token': i2c.get(int(cid), '∅' if cid == 0 else '?'),
              'logit': round(float(value), 5), 'probability': round(float(prob), 7)}
             for cid, value, prob in zip(row_ids, row_vals, row_probs)]
            for row_ids, row_vals, row_probs in zip(ids.tolist(), values.tolist(), probs.tolist())]


def decode_upload(data, rotation=0):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Choose an image smaller than 32 MB.')
    if rotation not in (0, 90, 180, 270):
        raise ValueError('Rotation must be 0, 90, 180 or 270 degrees clockwise.')
    with Image.open(io.BytesIO(data)) as opened:
        if opened.width * opened.height > MAX_PIXELS:
            raise ValueError('Image exceeds the 25-megapixel limit.')
        image = ImageOps.exif_transpose(opened).convert('RGB')
    if rotation:
        image = image.transpose({90: Image.Transpose.ROTATE_270,
                                 180: Image.Transpose.ROTATE_180,
                                 270: Image.Transpose.ROTATE_90}[rotation])
    return image


class Recognizer:
    def __init__(self, model_dir, lm_path, device='cuda'):
        self.device = torch.device(device)
        manifest, checkpoint, vocab_path = model_assets(model_dir)
        vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
        self.c2i = {c: i + 1 for i, c in enumerate(vocab['characters'])}
        self.i2c = {i: c for c, i in self.c2i.items()}
        self.model = MenuRecognizer(classes=len(self.c2i) + 1, pretrained=False,
            orientation=True, temporal_norm='batch', use_bilstm=True,
            **{'temporal': True, **ARCH_SPECS[manifest['arch']]}).to(self.device).eval()
        state, _, _, _ = resolve_checkpoint_state(checkpoint, arm_key=manifest['arm'],
                                                 expected_sha256=manifest['checkpoint_sha256'])
        self.model.load_state_dict(state, strict=True)
        self.lm = ImmutableCharNGramLM.load_gz(lm_path)
        self.config = DecodeConfig(
            mode='beam4g_dn', alpha_lm=0.33, beam_width=5, topk_t=6,
            digit_neutral=True, routing='r1_short_greedy', short_greedy_max_chars=1,
            adaptive_confidence=True, tier0_min_prob=0.75, tier0_min_margin=1.68,
            tier2_min_prob=0.36, tier2_min_margin=1.43, tier2_beam_width=8, tier2_topk_t=10,
            blank_skip_logp=-0.005, blank_rescue_margin=1.0, confident_frame_margin=4.73,
        )
        self.metadata = {'model': manifest.get('name', manifest.get('model_id', model_dir.name)),
            'checkpoint_file': checkpoint.name, 'architecture': manifest['arch'],
            'arm': manifest['arm'], 'checkpoint_sha256': manifest['checkpoint_sha256'],
            'vocab_sha256': manifest['vocab_sha256'], 'charlm_sha256': sha(lm_path),
            'device': str(self.device), 'decode_config': asdict(self.config),
            'normalization': 'per-channel per_crop_std; floor=0.05; valid pixels only',
            'crop_profile': 'ppocrv6_small_poly960_v1 + pipeline 1.06x OBB perspective + neighbor_contour & ~self_contour head/tail fill'}
        self.lock = threading.Lock()

    @torch.inference_mode()
    def inspect(self, path, orientation, export_path, mask_path=None):
        with Image.open(path) as opened:
            strip = opened.convert('RGB')
        if strip.height != 64 or strip.width > 16384:
            raise ValueError('Expected an H64 strip at most 16384 pixels wide.')
        in_ch = int(getattr(self.model, 'in_channels', 3))
        mask_strip = None
        if in_ch == 4 and mask_path is not None and Path(mask_path).is_file():
            with Image.open(mask_path) as m_open:
                mask_strip = m_open.convert('L')
                if mask_strip.size != strip.size:
                    mask_strip = mask_strip.resize(strip.size, Image.BILINEAR)
        ranges = window_ranges(strip.width, max_width=512, overlap=100)
        raw_windows, logps, windows = [], [], []
        with self.lock:
            for left, right in ranges:
                fitted, meta = bucket_image(strip.crop((left, 0, right, 64)), max_width=512)
                array = np.asarray(fitted, dtype=np.float32) / 255.0
                x = normalize_crop_tensor(torch.from_numpy(array).permute(2, 0, 1),
                    'per_crop_std', std_floor=0.05, valid_width=right-left)
                if in_ch == 4:
                    vw = right - left
                    H_i, W_i = x.shape[-2], x.shape[-1]
                    m_ch = torch.zeros((1, H_i, W_i), dtype=torch.float32)
                    if mask_strip is not None:
                        m_win = np.asarray(mask_strip.crop((left, 0, right, 64)), dtype=np.float32) / 255.0
                        m_ch[0, :, : min(vw, W_i)] = torch.from_numpy(m_win[:, : min(vw, W_i)])
                    else:
                        m_ch[0, :, : min(vw, W_i)] = 1.0
                    x = torch.cat((x, m_ch), dim=0)
                length = meta['input_length']
                raw = self.model(x[None].to(self.device),
                    torch.tensor([orientation], device=self.device),
                    torch.tensor([length], dtype=torch.long))[:length, 0].float().cpu()
                pooled = fold_parenthesis_logits(raw[:, None, :], self.c2i, drop_aliases=False)[:, 0]
                lp = pooled.log_softmax(-1)
                raw_windows.append(raw)
                logps.append(lp)
                windows.append({'left': left, 'right': right, 'bucket': meta['canvas'],
                    'frames': length, 'raw_top5': top5_frames(raw, self.i2c),
                    'canonical_top5': top5_frames(pooled, self.i2c)})
            slices = owned_frame_slices(ranges, [len(lp) for lp in logps])
            stitched = stitch_window_logps(logps, ranges)
            decoded = decode_with_config(stitched, self.i2c, self.config, lm=self.lm)
        for window, (a, b) in zip(windows, slices):
            window['owned_start'], window['owned_end'] = a, b
        np.savez_compressed(export_path,
            **{f'window_{i}_raw_logits': raw.numpy() for i, raw in enumerate(raw_windows)},
            stitched_canonical_log_probs=stitched.numpy(),
            ranges=np.asarray(ranges), owned_frame_slices=np.asarray(slices),
            vocabulary=np.asarray(['∅'] + [self.i2c[i] for i in range(1, len(self.i2c)+1)]))
        return {'greedy': canonical(decoded['greedy']), 'charlm': canonical(decoded['text']),
                'route_used': decoded['route_used'], 'width': strip.width,
                'orientation': orientation, 'windows': windows,
                'total_owned_frames': len(stitched)}


DEFAULT_MNV4_DET_CKPT = (
    ROOT / 'checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt'
    if (ROOT / 'checkpoints/det_mnv4_med_douter4_all169/best_val_f1.pt').is_file()
    else ROOT / 'checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt'
)


def _compute_pan_affinity_mask(
    emb_s2: np.ndarray,
    dprob_s2: np.ndarray | None,
    pts: np.ndarray,
    ori: int,
    W: int,
    H: int,
    scale: float,
    ctc_rgb: np.ndarray | None = None,
    sigma: float = 1.5,
) -> np.ndarray | None:
    """Compute warped 64xW grayscale M(p) = exp(-||E - mu_k(x)||^2 / 2*sigma^2) * (1 - P_distractor).

    Samples mu_k(x) strictly from foreground ink pixels (polarity-aware, so black boards never hijack mu_k)
    and auto-bypasses P_distractor if it fires on the majority of the crop's own text ink (e.g. vivid red text on black board).
    """
    D, nh2, nw2 = emb_s2.shape
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 12)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 12)
    x1 = min(W, int(np.ceil(pts[:, 0].max())) + 12)
    y1 = min(H, int(np.ceil(pts[:, 1].max())) + 12)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    sx0 = max(0, int(np.floor(x0 * scale * 0.5)))
    sy0 = max(0, int(np.floor(y0 * scale * 0.5)))
    sx1 = min(nw2, max(sx0 + 2, int(np.ceil(x1 * scale * 0.5)) + 1))
    sy1 = min(nh2, max(sy0 + 2, int(np.ceil(y1 * scale * 0.5)) + 1))
    rw, rh = x1 - x0, y1 - y0
    pts_local = pts.copy()
    pts_local[:, 0] -= x0
    pts_local[:, 1] -= y0

    emb_roi = emb_s2[:, sy0:sy1, sx0:sx1]
    if dprob_s2 is not None:
        dp_roi = dprob_s2[sy0:sy1, sx0:sx1]
        dp_u8 = np.clip(np.rint(dp_roi * 255.0), 0, 255).astype(np.uint8)
        dp_full = cv2.resize(dp_u8, (rw, rh), interpolation=cv2.INTER_LINEAR)
        dp_w, _, _ = warp_pipeline_crop_pair(
            Image.fromarray(np.repeat(dp_full[:, :, None], 3, axis=2)),
            pts_local, [], ori, margin=1.06, target_height=64, rotate_vertical=True,
        )
        dp_crop = np.asarray(dp_w, dtype=np.float32)[:, :, 0] / 255.0
        Hc, Wc = dp_crop.shape
    else:
        dp_crop = None
        Hc, Wc = 64, 0

    emb_warped = None
    for ch_start in range(0, D, 3):
        ch_end = min(D, ch_start + 3)
        chunk = np.zeros((rh, rw, 3), dtype=np.uint8)
        for ci, c_idx in enumerate(range(ch_start, ch_end)):
            plane = np.clip(np.rint((emb_roi[c_idx] + 10.0) * (255.0 / 20.0)), 0, 255).astype(np.uint8)
            chunk[:, :, ci] = cv2.resize(plane, (rw, rh), interpolation=cv2.INTER_LINEAR)
        c_w, _, _ = warp_pipeline_crop_pair(
            Image.fromarray(chunk), pts_local, [], ori, margin=1.06, target_height=64, rotate_vertical=True,
        )
        c_arr = np.asarray(c_w, dtype=np.float32)
        if emb_warped is None:
            Hc, Wc = c_arr.shape[:2]
            emb_warped = np.zeros((D, Hc, Wc), dtype=np.float32)
        for ci, c_idx in enumerate(range(ch_start, ch_end)):
            emb_warped[c_idx] = c_arr[:, :, ci] * (20.0 / 255.0) - 10.0

    if emb_warped is None or Wc < 2:
        return None
    if dp_crop is None:
        dp_crop = np.zeros((Hc, Wc), dtype=np.float32)

    # Polarity-aware ink mask on the warped crop so mu_k(x) locks onto actual text strokes, never background!
    ink_crop = None
    if ctc_rgb is not None and ctc_rgb.shape[:2] == (Hc, Wc):
        bg_med = np.median(ctc_rgb.reshape(-1, 3), axis=0).astype(np.float32)
        color_dist = np.linalg.norm(ctc_rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
        ink_crop = color_dist >= max(24.0, float(np.percentile(color_dist, 72)))

    # Safety guard: if DistractorHead fires on >45% of the crop's own ink (e.g. vivid red chalk text on black board),
    # bypass (1 - dp_crop) so the text line itself is never inverted!
    use_dp = True
    if ink_crop is not None and int(ink_crop[14:50, :].sum()) >= 12:
        if float((dp_crop[14:50, :][ink_crop[14:50, :]] >= 0.45).mean()) > 0.45:
            use_dp = False

    core = emb_warped[:, 14:50, :]
    w_core = np.clip(1.0 - dp_crop[14:50, :], 0.05, 1.0) if use_dp else np.ones((36, Wc), dtype=np.float32)
    if ink_crop is not None:
        w_core = w_core * np.where(ink_crop[14:50, :], 1.0, 0.02).astype(np.float32)
    w_core = w_core[None, :, :]
    mu_col = (core * w_core).sum(axis=1) / np.maximum(1e-4, w_core.sum(axis=1))
    k_win = min(Wc, 49)
    if k_win % 2 == 0:
        k_win = max(1, k_win - 1)
    mu_smooth = np.stack([cv2.blur(mu_col[c : c + 1, :], (k_win, 1))[0] for c in range(D)], axis=0) if k_win >= 3 else mu_col
    dist_sq = np.sum((emb_warped - mu_smooth[:, None, :]) ** 2, axis=0)
    aff = np.exp(-dist_sq / (2.0 * sigma * sigma))
    m_map = np.clip(aff * (1.0 - dp_crop) if use_dp else aff, 0.0, 1.0)
    return np.clip(np.rint(m_map * 255.0), 0, 255).astype(np.uint8)


class MNv4MedDBNetDetector:
    """In-process 2-channel DBMobileNetV4ConvMedium @960 detector (+ optional EmbedHead v5 M-mask) + 1.06x cropper."""

    def __init__(self, checkpoint_path: Path, device: str = 'cuda'):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        has_embed = any(k.startswith('embed_head.') for k in state.keys())
        arch_cfg = ckpt.get('arch_cfg', {'embed_dim': 8}) if (isinstance(ckpt, dict) and has_embed) else {}
        self.has_embed = bool(has_embed)
        self.model = DBMobileNetV4ConvMedium(
            pretrained=False, inner_ch=128, out_ch=2, enable_embed=self.has_embed, **arch_cfg,
        ).to(self.device).eval()
        self.model.load_state_dict(state, strict=True)
        self.sha256 = sha(self.checkpoint_path)
        self.lock = threading.Lock()
        self.img_size = 960
        self.default_thresh = 0.22
        self.default_box_thresh = 0.45
        self.default_unclip_cross = 2.10
        self.default_unclip_along = 1.10

    def _preprocess_letterbox(self, rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
        h, w = rgb.shape[:2]
        scale = min(self.img_size / float(w), self.img_size / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        canvas[:new_h, :new_w] = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        canvas = (canvas - mean) / std
        return np.transpose(canvas, (2, 0, 1)), new_w, new_h

    @torch.inference_mode()
    def _ensure_prob_cache(self, source: Path, cache_dir: Path) -> tuple[np.ndarray, int, int, int, int]:
        prob_file = cache_dir / 'prob.npy'
        meta_file = cache_dir / 'meta.json'
        if prob_file.is_file() and meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
            return np.load(prob_file), int(meta['src_w']), int(meta['src_h']), int(meta['new_w']), int(meta['new_h'])

        cache_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as im:
            rgb = np.asarray(im.convert('RGB'))
        src_h, src_w = rgb.shape[:2]
        x_np, new_w, new_h = self._preprocess_letterbox(rgb)
        with self.lock:
            x = torch.from_numpy(x_np[None]).to(self.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.device.type == 'cuda')):
                out_d = self.model(x)
                prob = out_d['prob'][0].float().cpu().numpy()
                if self.has_embed and 'embed' in out_d:
                    nw2, nh2 = max(1, new_w // 2), max(1, new_h // 2)
                    np.save(cache_dir / 'embed.npy', out_d['embed'][0, :, :nh2, :nw2].float().cpu().numpy().astype(np.float16))
                    if 'distractor_prob' in out_d:
                        np.save(cache_dir / 'dprob.npy', out_d['distractor_prob'][0, 0, :nh2, :nw2].float().cpu().numpy().astype(np.float16))
        np.save(prob_file, prob)
        meta_file.write_text(json.dumps({'src_w': src_w, 'src_h': src_h, 'new_w': new_w, 'new_h': new_h}), encoding='utf-8')

        # Build crisp 2-channel RGBA heatmap (Cyan = Horizontal ch0, Hot-Pink = Vertical ch1)
        p_h = cv2.resize(prob[0, :new_h, :new_w], (src_w, src_h), interpolation=cv2.INTER_LINEAR)
        p_v = cv2.resize(prob[1, :new_h, :new_w], (src_w, src_h), interpolation=cv2.INTER_LINEAR)
        p_h = np.clip(p_h, 0.0, 1.0)
        p_v = np.clip(p_v, 0.0, 1.0)
        hm_r = np.clip(p_v * 255.0 + p_h * 30.0, 0, 255).astype(np.uint8)
        hm_g = np.clip(p_h * 215.0 + p_v * 45.0, 0, 255).astype(np.uint8)
        hm_b = np.clip(p_h * 255.0 + p_v * 145.0, 0, 255).astype(np.uint8)
        hm_a = np.clip(np.maximum(p_h, p_v) * 230.0, 0, 255).astype(np.uint8)
        rgba = np.stack([hm_r, hm_g, hm_b, hm_a], axis=-1)
        Image.fromarray(rgba, mode='RGBA').save(cache_dir / 'heatmap.png')
        return prob, src_w, src_h, new_w, new_h

    def run_job(self, source: Path, crops_dir: Path, cache_dir: Path, settings: tuple[float, float] | None = None, *, split_v_tail_h_price: bool = False) -> tuple[list[dict], dict]:
        t0 = time.perf_counter()
        prob, src_w, src_h, new_w, new_h = self._ensure_prob_cache(source, cache_dir)
        thresh = float(settings[0]) if settings else self.default_thresh
        unclip_cross = float(settings[1]) if settings else self.default_unclip_cross
        preds = decode_2ch_dbnet(
            prob, src_w, src_h, new_w, new_h,
            thresh=thresh, box_thresh=self.default_box_thresh,
            unclip_cross=unclip_cross, unclip_along=self.default_unclip_along,
            split_v_tail_h_price=split_v_tail_h_price,
        )
        all_polys = [p['polygon'] for p in preds]

        disp_dir = crops_dir / 'crops_display'
        ctc_dir = crops_dir / 'crops_ctc'
        disp_m_dir = crops_dir / 'crops_display_neighbor'
        ctc_m_dir = crops_dir / 'crops_ctc_neighbor'
        pan_m_dir = crops_dir / 'crops_pan_mask'
        for d in (disp_dir, ctc_dir, disp_m_dir, ctc_m_dir, pan_m_dir):
            d.mkdir(parents=True, exist_ok=True)

        emb_s2 = np.load(cache_dir / 'embed.npy').astype(np.float32) if (cache_dir / 'embed.npy').is_file() else None
        dprob_s2 = np.load(cache_dir / 'dprob.npy').astype(np.float32) if (cache_dir / 'dprob.npy').is_file() else None
        det_scale = min(self.img_size / float(src_w), self.img_size / float(src_h))

        with Image.open(source) as opened:
            img_pil = opened.convert('RGB')

        rows: list[dict] = []
        for idx, pred in enumerate(preds):
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in pred['polygon']]
            ori_flag = int(pred['orientation_flag'])
            is_vert = ori_flag == 1
            neighbors = [all_polys[j] for j in range(len(all_polys)) if j != idx]
            crop_id = f'upload__mnv4_{idx:03d}'

            disp_raw, disp_masked, disp_meta = warp_pipeline_crop_pair(
                img_pil, pts, neighbors, ori_flag,
                margin=1.06, target_height=None, rotate_vertical=False,
            )
            ctc_raw, ctc_masked, ctc_meta = warp_pipeline_crop_pair(
                img_pil, pts, neighbors, ori_flag,
                margin=1.06, target_height=64, rotate_vertical=True,
            )

            disp_rel = f'crops_display/{crop_id}.png'
            ctc_rel = f'crops_ctc/{crop_id}.png'
            disp_raw.save(crops_dir / disp_rel)
            ctc_raw.save(crops_dir / ctc_rel)

            pan_mask_rel = None
            if emb_s2 is not None:
                m_u8 = _compute_pan_affinity_mask(
                    emb_s2, dprob_s2, np.asarray(pts, dtype=np.float32), ori_flag, src_w, src_h, det_scale,
                    ctc_rgb=np.asarray(ctc_raw, dtype=np.uint8),
                )
                if m_u8 is not None:
                    pan_mask_rel = f'crops_pan_mask/{crop_id}.png'
                    Image.fromarray(m_u8, mode='L').save(crops_dir / pan_mask_rel)

            nm_info: dict = {}
            if disp_meta.get('was_masked'):
                dm_rel = f'crops_display_neighbor/{crop_id}.png'
                disp_masked.save(crops_dir / dm_rel)
                nm_info['display'] = {
                    'asset': dm_rel,
                    'masked_frac': round(float(disp_meta.get('masked_frac', 0.0)), 4),
                    'masked_pixels': int(disp_meta.get('masked_pixels', 0)),
                    'overlap_conflicts': 0,
                }
            if ctc_meta.get('was_masked'):
                cm_rel = f'crops_ctc_neighbor/{crop_id}.png'
                ctc_masked.save(crops_dir / cm_rel)
                nm_info['ctc'] = {
                    'asset': cm_rel,
                    'masked_frac': round(float(ctc_meta.get('masked_frac', 0.0)), 4),
                    'masked_pixels': int(ctc_meta.get('masked_pixels', 0)),
                    'overlap_conflicts': 0,
                }

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bw = max(1.0, max(xs) - min(xs))
            bh = max(1.0, max(ys) - min(ys))
            row = {
                'index': idx,
                'crop_id': crop_id,
                'source_menu': 'upload',
                'source_page_id': 'upload',
                'detector_profile': 'mnv4_med_960_3teacher_2ch',
                'provider': 'mnv4_med_960_3teacher_2ch',
                'confidence': round(float(pred['score']), 4),
                'inspection_only': True,
                'inspection_flags': [],
                'is_vertical': is_vert,
                'orientation_flag': ori_flag,
                'tail_split': bool(pred.get('tail_split', False)),
                'spawned_from_v_tail': bool(pred.get('spawned_from_v_tail', False)),
                'orientation_reason': 'dbnet_2ch_vertical' if is_vert else 'dbnet_2ch_horizontal',
                'aspect_wh': round(bw / bh, 3),
                'is_truly_curved': False,
                'curvature_ratio': 0.0,
                'rectify_method': 'pipeline_1.06x_obb',
                'raw_polygon': pts,
                'obb_polygon': pts,
                'display_crop': disp_rel,
                'display_wh': [disp_raw.width, disp_raw.height],
                'ctc_crop': ctc_rel,
                'ctc_wh': [ctc_raw.width, ctc_raw.height],
                'pan_mask_crop': pan_mask_rel,
                'needs_long_window_split': ctc_raw.width > 512,
                'detector_class': 'dish_vertical' if is_vert else 'dish_horizontal',
            }
            if nm_info:
                row['neighbor_mask'] = nm_info
            rows.append(row)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        audit = {
            'detector': 'DBMobileNetV4ConvMedium @ 960 (3-Teacher 2-ch H/V)',
            'checkpoint': str(self.checkpoint_path.name),
            'checkpoint_sha256': self.sha256,
            'elapsed_ms': elapsed_ms,
            'crops_count': len(rows),
            'runtime_config': {
                'post_op': {
                    'thresh': thresh,
                    'unclip_ratio': unclip_cross,
                    'box_thresh': self.default_box_thresh,
                }
            },
        }
        return rows, audit


class Inspector:
    def __init__(self, recognizer, out_dir, paddle_python, paddle_device='gpu:0', storage_budget=4 * 1024**3, mnv4_detector=None):
        self.recognizer = recognizer
        self.storage_budget = storage_budget
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.paddle_python, self.paddle_device = paddle_python, paddle_device
        self.mnv4_detector = mnv4_detector
        if mnv4_detector is not None:
            self.recognizer.metadata['detector'] = 'MNv4-Med @960 3-Teacher DBNet (2-ch native H/V)'
            self.recognizer.metadata['detector_checkpoint_sha256'] = mnv4_detector.sha256
            self.recognizer.metadata['crop_profile'] = 'mnv4_med_960_3teacher_2ch + pipeline 1.06x OBB perspective + neighbor_contour & ~self_contour head/tail fill'
        else:
            self.recognizer.metadata['detector'] = 'PP-OCRv6_small_det (Paddle)'
            self.recognizer.metadata['paddle_device'] = paddle_device
        self.recognizer.metadata['crop_implementation_sha256'] = {
            str(p.relative_to(ROOT)): sha(p) for p in (
                ROOT / 'src/data/ppocrv6_magazine_crops.py',
                ROOT / 'src/data/overlap_mask.py',
                ROOT / 'src/detection/seg_teacher.py',
                ROOT / 'src/detection/seg_polygons.py',
                ROOT / 'src/detection/neighbor_mask.py')}
        self.jobs = {}
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ppocr-crop')
        self._multiline_catalog = None

    def multiline_catalog(self):
        with self.lock:
            if self._multiline_catalog is None:
                self._multiline_catalog = build_multiline_menu_catalog()
            return self._multiline_catalog

    def list_multiline_menus(self, dataset='all', query='', limit=120):
        catalog = self.multiline_catalog()
        datasets = sorted({item['dataset'] for item in catalog.values()})
        q = (query or '').strip().lower()
        filtered = []
        for item in catalog.values():
            if dataset and dataset != 'all' and item['dataset'] != dataset:
                continue
            if q:
                hay = f"{item['page_id']} {item['dataset']} " + ' '.join(c['text'] for c in item['multiline_crops'][:5])
                if q not in hay.lower():
                    continue
            filtered.append(item)
        filtered.sort(key=lambda x: (-x['multiline_count'], x['dataset'], x['page_id']))
        items = [
            {
                'id': item['id'],
                'dataset': item['dataset'],
                'page_id': item['page_id'],
                'multiline_count': item['multiline_count'],
                'sources': item['sources'],
                'sample_texts': [c['text'].replace('\n', ' / ') for c in item['multiline_crops'][:3] if c.get('text')],
            }
            for item in filtered[:max(1, min(int(limit), 500))]
        ]
        return {'total': len(filtered), 'datasets': datasets, 'items': items}

    def submit_multiline_menu(self, menu_id, rotation=0):
        catalog = self.multiline_catalog()
        if menu_id not in catalog:
            raise KeyError('Unknown multiline menu.')
        entry = catalog[menu_id]
        data = entry['source_path'].read_bytes()
        meta = {
            'id': entry['id'],
            'dataset': entry['dataset'],
            'page_id': entry['page_id'],
            'multiline_count': entry['multiline_count'],
            'sources': entry['sources'],
            'multiline_crops': entry['multiline_crops'],
        }
        return self.submit(data, rotation, source_menu=meta)

    def check_storage_budget(self):
        used = sum(p.stat().st_size for p in self.out_dir.rglob('*') if p.is_file())
        if used >= self.storage_budget:
            raise ValueError('Inspection storage budget reached. Archive completed reviews or select another output directory.')

    def reserve_slot(self):
        self.check_storage_budget()
        if len(self.jobs) >= 8:
            for jid, job in self.jobs.items():
                if job['status'] in ('ready', 'error'):
                    return jid
            raise ValueError('Upload queue is full. Wait for a job to finish.')

    def submit(self, data, rotation, source_menu=None, split_v_tail=False):
        with self.lock:
            done = self.reserve_slot()
            image = decode_upload(data, rotation)
            jid = uuid.uuid4().hex
            directory = self.out_dir / jid
            directory.mkdir()
            image.save(directory / 'source.png')
            job = {'id': jid, 'status': 'queued', 'width': image.width, 'height': image.height,
                   'rotation_cw': rotation, 'split_v_tail': bool(split_v_tail), 'directory': directory, 'source': directory / 'source.png',
                   'dbnet_cache': directory / 'dbnet', 'details': {}, 'crops': []}
            if source_menu is not None:
                job['source_menu'] = source_menu
            if done is not None:
                del self.jobs[done]
            self.jobs[jid] = job
        self.worker.submit(self.crop_job, jid)
        return jid

    def recrop(self, source_jid, threshold, expansion):
        if not PIXEL_THRESHOLD_RANGE[0] <= threshold <= PIXEL_THRESHOLD_RANGE[1]:
            raise ValueError('Pixel confidence cutoff must be between 0.05 and 0.95.')
        if not BOX_EXPANSION_RANGE[0] <= expansion <= BOX_EXPANSION_RANGE[1]:
            raise ValueError('Box expansion must be between 0 and 3.')
        with self.lock:
            previous = self.jobs[source_jid]
            if previous['status'] != 'ready' or not previous.get('heatmap'):
                raise ValueError('The probability map is not ready.')
            done = self.reserve_slot()
            jid = uuid.uuid4().hex
            directory = self.out_dir / jid
            directory.mkdir()
            job = {key: previous[key] for key in ('width', 'height', 'rotation_cw', 'source', 'dbnet_cache')}
            if 'source_menu' in previous:
                job['source_menu'] = previous['source_menu']
            job.update(id=jid, status='queued', directory=directory, details={}, crops=[],
                       settings=(threshold, expansion))
            if done is not None:
                del self.jobs[done]
            self.jobs[jid] = job
        self.worker.submit(self.crop_job, jid)
        return jid

    def crop_job(self, jid):
        job = self.jobs[jid]
        job['status'] = 'detecting'
        directory = job['directory']
        source = job['source']
        try:
            if self.mnv4_detector is not None:
                rows, audit = self.mnv4_detector.run_job(
                    source, directory / 'crops', job['dbnet_cache'], job.get('settings'),
                    split_v_tail_h_price=bool(job.get('split_v_tail', False)),
                )
                job['crops'] = rows
                job['audit'] = audit
                post = audit['runtime_config']['post_op']
                job['dbnet'] = {'threshold': post['thresh'], 'expansion': post['unclip_ratio'],
                                'box_score_cutoff': post['box_thresh']}
                job['heatmap'] = (job['dbnet_cache'] / 'heatmap.png').is_file()
                job['status'] = 'ready'
                return
            digest = sha(source)
            record = {'page_id': 'upload', 'upright_png_rel': str(source),
                'upright_sha256': digest, 'original_sha256': digest, 'split': 'test',
                'group_id': jid, 'domain_type': 'menu'}
            manifest = directory / 'pages.jsonl'
            manifest.write_text(json.dumps(record) + '\n', encoding='utf-8')
            with (directory / 'crop.log').open('w', encoding='utf-8') as log:
                command = [str(self.paddle_python), '-m', 'src.data.ppocrv6_magazine_crops',
                    '--pages-manifest', str(manifest), '--out-root', str(directory / 'crops'),
                    '--device', self.paddle_device, '--min-score', '0.80', '--inspection-mode',
                    '--pipeline-crop-parity',
                    '--inspection-dbnet-cache', str(job['dbnet_cache'])]
                if 'settings' in job:
                    command += ['--inspection-settings', *map(str, job['settings'])]
                result = subprocess.run(command,
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=300)
            if result.returncode:
                raise RuntimeError('PP-OCRv6 crop worker failed. See ' + str(directory / 'crop.log'))
            rows = [json.loads(line) for line in (directory / 'crops/crops_manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
            for i, row in enumerate(rows):
                row['index'] = i
            job['crops'] = rows
            job['audit'] = json.loads((directory / 'crops/ppv6_crop_audit.json').read_text(encoding='utf-8'))
            post = job['audit']['runtime_config']['post_op']
            job['dbnet'] = {'threshold': post['thresh'], 'expansion': post['unclip_ratio'],
                            'box_score_cutoff': post['box_thresh']}
            job['heatmap'] = (job['dbnet_cache'] / 'heatmap.png').is_file()
            job['status'] = 'ready'
        except Exception as exc:
            job['error'] = str(exc)
            job['status'] = 'error'

    def public_job(self, jid):
        # Snapshot avoids iterating a mapping while the crop worker adds audit/error keys.
        job = self.jobs[jid].copy()
        return {k: v for k, v in job.items() if k not in ('directory', 'details', 'source', 'dbnet_cache')}

    def detail(self, jid, index, masked=False):
        job = self.jobs[jid]
        if job['status'] != 'ready':
            raise ValueError('Crops are not ready yet.')
        if index < 0 or index >= len(job['crops']):
            raise ValueError('Unknown crop.')
        crop = job['crops'][index]
        asset = crop_asset(crop, 'ctc', masked)
        suffix = '_neighbor' if asset != crop['ctc_crop'] else ''
        key = (index, suffix)
        with self.lock:
            # Per-crop future deduplicates double-clicks without holding a GPU lock over HTTP.
            if key not in job['details']:
                self.check_storage_budget()
                from concurrent.futures import Future
                future = Future()
                job['details'][key] = future
                owner = True
            else:
                future, owner = job['details'][key], False
        if owner:
            try:
                export = job['directory'] / f'logits_{index}{suffix}.npz'
                mask_p = (job['directory'] / 'crops' / crop['pan_mask_crop']) if crop.get('pan_mask_crop') else None
                data = self.recognizer.inspect(job['directory'] / 'crops' / asset,
                    int(crop['orientation_flag']), export, mask_path=mask_p)
                (job['directory'] / f'detail_{index}{suffix}.json').write_text(
                    json.dumps(data, ensure_ascii=False), encoding='utf-8')
                future.set_result(data)
            except Exception as exc:
                future.set_exception(exc)
        return future.result(timeout=300)


def make_handler(app):
    uploads = threading.BoundedSemaphore(1)
    # Keep the page and API on the same version for this server process.
    ui = UI.read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, content_type='application/json; charset=utf-8', attachment=None):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            parsed = urlparse(self.path)
            recrop = re.fullmatch(r'/api/jobs/([a-f0-9]{32})/recrop', parsed.path)
            if recrop:
                try:
                    if self.headers.get_content_type() != 'application/json':
                        raise ValueError('Expected an inspector recrop request.')
                    query = parse_qs(parsed.query)
                    jid = app.recrop(recrop[1], float(query['threshold'][0]), float(query['expansion'][0]))
                    return self.send(202, {'id': jid})
                except KeyError:
                    return self.send(404, {'error': 'Unknown image or missing recrop settings.'})
                except ValueError as exc:
                    return self.send(400, {'error': str(exc)})
                except OSError:
                    return self.send(500, {'error': 'Could not create a new inspection revision.'})
            if parsed.path == '/api/jobs/from-multiline':
                try:
                    if self.headers.get_content_type() != 'application/json':
                        raise ValueError('Expected JSON payload with menu_id.')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 65536:
                        raise ValueError('Invalid request size.')
                    payload = json.loads(self.rfile.read(size).decode('utf-8'))
                    menu_id = str(payload.get('menu_id') or '')
                    rotation = int(payload.get('rotation', 0))
                    if not uploads.acquire(blocking=False):
                        return self.send(429, {'error': 'Another image is being processed.'})
                    try:
                        jid = app.submit_multiline_menu(menu_id, rotation)
                    finally:
                        uploads.release()
                    return self.send(202, {'id': jid})
                except KeyError:
                    return self.send(404, {'error': 'Unknown multiline menu.'})
                except Exception as exc:
                    return self.send(400, {'error': str(exc)})
            if parsed.path != '/api/jobs':
                return self.send(404, {'error': 'Not found'})
            try:
                if not self.headers.get('Content-Type', '').startswith('image/'):
                    raise ValueError('Upload an image file directly.')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BYTES:
                    return self.send(413, {'error': 'Image must be smaller than 32 MB.'})
                qs = parse_qs(parsed.query)
                rotation = int(qs.get('rotation', ['0'])[0])
                split_v_tail = qs.get('split_v_tail', ['0'])[0] in ('1', 'true', 'True')
                if not uploads.acquire(blocking=False):
                    return self.send(429, {'error': 'Another upload is being processed.'})
                try:
                    self.connection.settimeout(15)
                    jid = app.submit(self.rfile.read(size), rotation, split_v_tail=split_v_tail)
                finally:
                    uploads.release()
                self.send(202, {'id': jid})
            except Exception as exc:
                self.send(400, {'error': str(exc)})

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == '/':
                return self.send(200, ui, 'text/html; charset=utf-8')
            if path == '/api/meta':
                return self.send(200, {**app.recognizer.metadata, 'dbnet_inspection': True,
                                       'neighbor_mask_inspection': True,
                                       'pipeline_crop_parity': True,
                                       'multiline_menu_picker': True})
            if path == '/api/multiline-menus':
                try:
                    query = parse_qs(parsed.query)
                    dataset = query.get('dataset', ['all'])[0]
                    q = query.get('q', [''])[0]
                    limit = int(query.get('limit', ['120'])[0])
                    return self.send(200, app.list_multiline_menus(dataset=dataset, query=q, limit=limit))
                except Exception as exc:
                    return self.send(400, {'error': str(exc)})
            match = re.fullmatch(r'/api/jobs/([a-f0-9]{32})(?:/(source|heatmap|detail|crop|strip|pan_mask|logits)(?:/(\d+))?)?', path)
            if not match:
                return self.send(404, {'error': 'Not found'})
            jid, action, raw_index = match.groups()
            try:
                job = app.jobs[jid]
                if action is None:
                    return self.send(200, app.public_job(jid))
                if action == 'source':
                    return self.send(200, job['source'].read_bytes(), 'image/png')
                if action == 'heatmap':
                    if not job.get('heatmap'):
                        raise KeyError('heatmap')
                    return self.send(200, (job['dbnet_cache'] / 'heatmap.png').read_bytes(), 'image/png')
                index = int(raw_index) if raw_index is not None else -1
                if index < 0 or index >= len(job['crops']):
                    raise KeyError('crop')
                crop = job['crops'][index]
                if action == 'pan_mask':
                    pm = crop.get('pan_mask_crop')
                    if not pm:
                        raise KeyError('pan_mask')
                    return self.send(200, (job['directory'] / 'crops' / pm).read_bytes(), 'image/png')
                masked = parse_qs(parsed.query).get('mask') == ['neighbor']
                if action in ('detail', 'logits'):
                    active = masked and crop_asset(crop, 'ctc', True) != crop.get('ctc_crop')
                    detail = app.detail(jid, index, masked=True) if active else app.detail(jid, index)
                    if action == 'detail':
                        return self.send(200, detail)
                    suffix = '_neighbor' if active else ''
                    return self.send(200, (job['directory'] / f'logits_{index}{suffix}.npz').read_bytes(),
                                     'application/octet-stream', f'ctc_logits_{index}{suffix}.npz')
                asset = crop_asset(crop, 'display' if action == 'crop' else 'ctc', masked)
                return self.send(200, (job['directory'] / 'crops' / asset).read_bytes(), 'image/png')
            except KeyError:
                self.send(404, {'error': 'Unknown image or crop. Re-upload if the session expired.'})
            except Exception as exc:
                self.send(500, {'error': str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    default_model_dir = ROOT / 'checkpoints/l5_v09'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l5_v08'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l5_v06'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l5_v03'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l5_v02'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l4_v19'
    if not (default_model_dir / 'manifest.json').is_file():
        default_model_dir = ROOT / 'checkpoints/l4_v11'
    parser.add_argument('--model-dir', type=Path, default=default_model_dir)
    default_lm = ROOT / 'data/processed/lexicon/char_lm_4g_v6_strict_2330.json.gz'
    if not default_lm.is_file():
        default_lm = ROOT / 'data/processed/lexicon/char_lm_4g_v5_2326.json.gz'
    if not default_lm.is_file():
        default_lm = DEFAULT_LM
    parser.add_argument('--char-lm', type=Path, default=default_lm)
    parser.add_argument('--detector', choices=('mnv4_med_dbnet', 'ppocrv6'), default='mnv4_med_dbnet')
    parser.add_argument('--det-checkpoint', type=Path, default=DEFAULT_MNV4_DET_CKPT)
    parser.add_argument('--paddle-python', type=Path, default=ROOT / '.venv-ppocrv6/Scripts/python.exe')
    parser.add_argument('--paddle-device', default='gpu:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--storage-budget-mib', type=int, default=4096)
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = ROOT / 'outputs/recognition/inspection' / args.model_dir.name
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mnv4_det = MNv4MedDBNetDetector(args.det_checkpoint, device=args.device) if args.detector == 'mnv4_med_dbnet' else None
    app = Inspector(Recognizer(args.model_dir.resolve(), args.char_lm.resolve(), args.device),
                    args.out_dir, args.paddle_python.resolve(), args.paddle_device,
                    args.storage_budget_mib * 1024**2, mnv4_detector=mnv4_det)
    class LocalServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self):
            if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    server = LocalServer(('127.0.0.1', args.port), make_handler(app))
    print(f"{app.recognizer.metadata['model']} inspector ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.worker.shutdown(wait=False)


if __name__ == '__main__':
    main()
