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

import numpy as np
from PIL import Image, ImageOps
import torch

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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(text):
    return normalize_digits(normalize_parentheses(text)).strip()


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
        self.config = DecodeConfig(mode='beam4g_dn', alpha_lm=0.30, beam_width=5,
            topk_t=6, digit_neutral=True, routing='r1_short_greedy', short_greedy_max_chars=2)
        self.metadata = {'model': manifest.get('name', manifest.get('model_id', model_dir.name)),
            'checkpoint_file': checkpoint.name, 'architecture': manifest['arch'],
            'arm': manifest['arm'], 'checkpoint_sha256': manifest['checkpoint_sha256'],
            'vocab_sha256': manifest['vocab_sha256'], 'charlm_sha256': sha(lm_path),
            'device': str(self.device), 'decode_config': asdict(self.config),
            'normalization': 'per-channel per_crop_std; floor=0.05; valid pixels only',
            'crop_profile': 'ppocrv6_small_poly960_v1; inspection mode: long/thin and score<0.80 flagged, not dropped'}
        self.lock = threading.Lock()

    @torch.inference_mode()
    def inspect(self, path, orientation, export_path):
        with Image.open(path) as opened:
            strip = opened.convert('RGB')
        if strip.height != 64 or strip.width > 16384:
            raise ValueError('Expected an H64 strip at most 16384 pixels wide.')
        ranges = window_ranges(strip.width, max_width=512, overlap=100)
        raw_windows, logps, windows = [], [], []
        with self.lock:
            for left, right in ranges:
                fitted, meta = bucket_image(strip.crop((left, 0, right, 64)), max_width=512)
                array = np.asarray(fitted, dtype=np.float32) / 255.0
                x = normalize_crop_tensor(torch.from_numpy(array).permute(2, 0, 1),
                    'per_crop_std', std_floor=0.05, valid_width=right-left)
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


class Inspector:
    def __init__(self, recognizer, out_dir, paddle_python, paddle_device='gpu:0', storage_budget=4 * 1024**3):
        self.recognizer = recognizer
        self.storage_budget = storage_budget
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.paddle_python, self.paddle_device = paddle_python, paddle_device
        self.recognizer.metadata['paddle_device'] = paddle_device
        self.recognizer.metadata['crop_implementation_sha256'] = {
            str(p.relative_to(ROOT)): sha(p) for p in (
                ROOT / 'src/data/ppocrv6_magazine_crops.py',
                ROOT / 'src/detection/seg_teacher.py',
                ROOT / 'src/detection/seg_polygons.py')}
        self.jobs = {}
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ppocr-crop')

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

    def submit(self, data, rotation):
        with self.lock:
            done = self.reserve_slot()
            image = decode_upload(data, rotation)
            jid = uuid.uuid4().hex
            directory = self.out_dir / jid
            directory.mkdir()
            image.save(directory / 'source.png')
            job = {'id': jid, 'status': 'queued', 'width': image.width, 'height': image.height,
                   'rotation_cw': rotation, 'directory': directory, 'source': directory / 'source.png',
                   'dbnet_cache': directory / 'dbnet', 'details': {}, 'crops': []}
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

    def detail(self, jid, index):
        job = self.jobs[jid]
        if job['status'] != 'ready':
            raise ValueError('Crops are not ready yet.')
        if index < 0 or index >= len(job['crops']):
            raise ValueError('Unknown crop.')
        with self.lock:
            # Per-crop future deduplicates double-clicks without holding a GPU lock over HTTP.
            if index not in job['details']:
                self.check_storage_budget()
                from concurrent.futures import Future
                future = Future()
                job['details'][index] = future
                owner = True
            else:
                future, owner = job['details'][index], False
        if owner:
            try:
                crop = job['crops'][index]
                export = job['directory'] / f'logits_{index}.npz'
                data = self.recognizer.inspect(job['directory'] / 'crops' / crop['ctc_crop'],
                    int(crop['orientation_flag']), export)
                (job['directory'] / f'detail_{index}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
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
            if parsed.path != '/api/jobs':
                return self.send(404, {'error': 'Not found'})
            try:
                if not self.headers.get('Content-Type', '').startswith('image/'):
                    raise ValueError('Upload an image file directly.')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BYTES:
                    return self.send(413, {'error': 'Image must be smaller than 32 MB.'})
                rotation = int(parse_qs(parsed.query).get('rotation', ['0'])[0])
                if not uploads.acquire(blocking=False):
                    return self.send(429, {'error': 'Another upload is being processed.'})
                try:
                    self.connection.settimeout(15)
                    jid = app.submit(self.rfile.read(size), rotation)
                finally:
                    uploads.release()
                self.send(202, {'id': jid})
            except Exception as exc:
                self.send(400, {'error': str(exc)})

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                return self.send(200, ui, 'text/html; charset=utf-8')
            if path == '/api/meta':
                return self.send(200, {**app.recognizer.metadata, 'dbnet_inspection': True})
            match = re.fullmatch(r'/api/jobs/([a-f0-9]{32})(?:/(source|heatmap|detail|crop|strip|logits)(?:/(\d+))?)?', path)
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
                if action == 'detail':
                    return self.send(200, app.detail(jid, index))
                if action == 'logits':
                    app.detail(jid, index)
                    return self.send(200, (job['directory'] / f'logits_{index}.npz').read_bytes(),
                                     'application/octet-stream', f'ctc_logits_{index}.npz')
                crop = job['crops'][index]
                asset = crop['display_crop'] if action == 'crop' else crop['ctc_crop']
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
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'checkpoints/l4_v11')
    parser.add_argument('--char-lm', type=Path, default=DEFAULT_LM)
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
    app = Inspector(Recognizer(args.model_dir.resolve(), args.char_lm.resolve(), args.device),
                    args.out_dir, args.paddle_python.resolve(), args.paddle_device, args.storage_budget_mib * 1024**2)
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
