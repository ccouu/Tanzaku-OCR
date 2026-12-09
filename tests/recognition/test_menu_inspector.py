"""CTC evidence, window boundaries, upload geometry, and local HTTP contracts."""
import io
import json
from pathlib import Path
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest
import torch
from PIL import Image

from src.recognition.menu_inspector import (
    Inspector, Recognizer, decode_upload, make_handler, model_assets, owned_frame_slices, top5_frames, sha,
)
from src.recognition.char_lm_beam import DecodeConfig
from src.recognition.long_line_inference import window_ranges


def png(w=100, h=50):
    buffer = io.BytesIO()
    Image.new('RGB', (w, h), 'white').save(buffer, format='PNG')
    return buffer.getvalue()


def test_manifest_selects_explicit_epoch_and_verifies_hashes(tmp_path):
    checkpoint = tmp_path/'epoch_03.pt'
    checkpoint.write_bytes(b'pinned epoch three')
    vocab = tmp_path/'vocab.json'
    vocab.write_text('{}')
    (tmp_path/'epoch_02.pt').write_bytes(b'wrong old epoch')
    (tmp_path/'manifest.json').write_text(json.dumps({
        'model_id':'l4_v11', 'checkpoint_file':'epoch_03.pt', 'vocab_file':'vocab.json',
        'checkpoint_sha256':sha(checkpoint), 'vocab_sha256':sha(vocab)}))
    manifest, selected, selected_vocab = model_assets(tmp_path)
    assert selected == checkpoint and selected_vocab == vocab
    assert manifest['model_id'] == 'l4_v11'
    checkpoint.write_bytes(b'modified')
    with pytest.raises(ValueError, match='checksum'):
        model_assets(tmp_path)


def test_upload_clockwise_rotation_and_size_limit():
    assert decode_upload(png(), 90).size == (50, 100)
    with pytest.raises(ValueError, match='Rotation'):
        decode_upload(png(), 45)
    with pytest.raises(ValueError, match='32 MB'):
        decode_upload(b'')


def test_top5_probabilities_use_full_vocabulary_not_only_five():
    rows = top5_frames(torch.zeros(2, 10), {i: str(i) for i in range(1, 10)})
    assert len(rows) == 2 and len(rows[0]) == 5
    assert sum(item['probability'] for item in rows[0]) == pytest.approx(.5)
    assert all(item['logit'] == 0 for item in rows[0])


def test_window_ownership_matches_lineage_evaluator():
    from src.recognition.long_line_inference import stitch_window_logps
    ranges = [(0, 512), (412, 924)]
    first = torch.arange(128)
    second = torch.arange(128) + 1000
    assert owned_frame_slices(ranges, [128, 128]) == [(0, 116), (12, 128)]
    assert torch.equal(stitch_window_logps([first, second], ranges), torch.cat([first[:116], second[12:]]))


def test_recognizer_preserves_long_strip_and_excludes_padding_frames(tmp_path):
    class Model:
        def __call__(self, x, orientation, lengths):
            assert x.shape[-1] in (64, 128, 256, 384, 512)
            assert int(orientation[0]) == 1
            # Deliberately longer physical output: padding frames must be excluded.
            out = torch.full((x.shape[-1]//4, 1, 7), -5.)
            out[:, 0, 0] = 5
            out[0, 0, 1] = 10
            return out
    rec = Recognizer.__new__(Recognizer)
    rec.device = torch.device('cpu')
    rec.model = Model()
    rec.lock = threading.Lock()
    rec.c2i = {c:i+1 for i,c in enumerate('食円（(）)')}
    rec.i2c = {i:c for c,i in rec.c2i.items()}
    rec.config, rec.lm = DecodeConfig(mode='greedy'), None
    for width in (59, 900):
        path = tmp_path / f'{width}.png'
        Image.new('RGB', (width,64),'white').save(path)
        result = rec.inspect(path, 1, tmp_path / f'{width}.npz')
        assert result['width'] == width
        assert result['windows'][-1]['right'] == width
        assert result['windows'][0]['frames'] == (result['windows'][0]['right']+3)//4
        assert len(result['windows']) == (1 if width == 59 else 2)
        assert result['greedy'] == '食'
        assert (tmp_path / f'{width}.npz').is_file()


def test_http_upload_poll_detail_and_unknown_path(tmp_path):
    class App:
        jobs = {'a'*32: {'status':'ready', 'crops':[{'index':0}]}}
        class recognizer:
            metadata = {'model':'test'}
        def submit(self, data, rotation):
            assert decode_upload(data).size == (100,50)
            return 'a'*32
        def public_job(self, jid):
            return self.jobs[jid]
        def detail(self,jid,index):
            return {'greedy':'食','charlm':'食','windows':[]}
    server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(App()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        req = Request(base+'/api/jobs', data=png(), headers={'Content-Type':'image/png'})
        with urlopen(req) as response:
            assert response.status == 202
            jid = json.load(response)['id']
        with urlopen(base+f'/api/jobs/{jid}/detail/0') as response:
            assert json.load(response)['greedy'] == '食'
        with pytest.raises(HTTPError) as caught:
            urlopen(base+'/api/jobs/'+'b'*32)
        assert caught.value.code == 404
        with pytest.raises(HTTPError) as caught:
            urlopen(Request(base+'/api/jobs',data=b'bad',headers={'Content-Type':'text/plain'}))
        assert caught.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_threshold_variant_reuses_source_map_and_recomputes_crop_logits(tmp_path, monkeypatch):
    import src.recognition.menu_inspector as inspector

    calls = []

    class StubRecognizer:
        metadata = {}

        def inspect(self, path, orientation, export):
            calls.append(path)
            export.write_bytes(path.name.encode())
            return {'greedy': str(len(calls)), 'charlm': '食'}

    def worker(command, **kwargs):
        out = Path(command[command.index('--out-root') + 1])
        out.mkdir()
        cache = Path(command[command.index('--inspection-dbnet-cache') + 1])
        if '--inspection-settings' in command:
            assert (cache / 'heatmap.png').is_file()
            threshold, expansion = map(float, command[-2:])
        else:
            cache.mkdir()
            (cache / 'heatmap.png').write_bytes(png())
            threshold, expansion = .2, 1.4
        (out / 'strip.png').write_bytes(png(64, 64))
        (out / 'strip_neighbor.png').write_bytes(png(64, 64) + b'variant')
        (out / 'crops_manifest.jsonl').write_text(json.dumps({
            'ctc_crop': 'strip.png', 'display_crop': 'strip.png', 'orientation_flag': 0,
            'neighbor_mask': {'ctc': {'asset': 'strip_neighbor.png', 'masked_pixels': 21}},
        }), encoding='utf-8')
        (out / 'ppv6_crop_audit.json').write_text(json.dumps({
            'runtime_config': {'post_op': {'thresh': threshold, 'unclip_ratio': expansion, 'box_thresh': .45}},
        }), encoding='utf-8')
        return type('Result', (), {'returncode': 0})()

    monkeypatch.setattr(inspector.subprocess, 'run', worker)
    app = Inspector(StubRecognizer(), tmp_path, Path('paddle'))
    # Use the actual handler and deterministic completion of the queued work.
    monkeypatch.setattr(app.worker, 'submit', lambda fn, *args: fn(*args))
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}/api/jobs'
    try:
        with urlopen(Request(base, data=png(), headers={'Content-Type': 'image/png'})) as response:
            original = f"{base}/{json.load(response)['id']}"
        with urlopen(original + '/detail/0') as response:
            assert json.load(response)['greedy'] == '1'
        with urlopen(original + '/detail/0?mask=neighbor') as response:
            assert json.load(response)['greedy'] == '2'
        with urlopen(original + '/strip/0?mask=neighbor') as response:
            assert response.read().endswith(b'variant')
        with urlopen(original + '/logits/0?mask=neighbor') as response:
            assert response.read() == b'strip_neighbor.png'
        with urlopen(original + '/heatmap') as response:
            heatmap = response.read()
            assert response.headers.get_content_type() == 'image/png'

        settings = '/recrop?threshold=0.35&expansion=0'
        with pytest.raises(HTTPError) as caught:
            urlopen(Request(original + settings, method='POST'))
        assert caught.value.code == 400
        with urlopen(Request(original + settings, method='POST',
                             headers={'Content-Type': 'application/json'})) as response:
            variant = f"{base}/{json.load(response)['id']}"
        assert variant != original
        with urlopen(variant) as response:
            assert json.load(response)['dbnet'] == {'threshold': .35, 'expansion': 0, 'box_score_cutoff': .45}
        with urlopen(variant + '/detail/0') as response:
            assert json.load(response)['greedy'] == '3'
        with urlopen(variant + '/heatmap') as response:
            assert response.read() == heatmap
        assert len(set(calls)) == 3
        with urlopen(original + '/detail/0') as response:
            assert json.load(response)['greedy'] == '1'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        app.worker.shutdown()


def test_multiline_menu_catalog_and_pipeline_parity_flag(tmp_path, monkeypatch):
    import numpy as np
    import src.recognition.menu_inspector as inspector
    from src.data.overlap_mask import warp_pipeline_crop_pair

    # 1. Verify warp_pipeline_crop_pair masks overlapping neighbors (does not skip them!)
    canvas = Image.new('RGB', (200, 120), (240, 240, 240))
    arr = np.array(canvas)
    # Paint dark red neighbor ink overlapping the bottom edge of target
    arr[55:80, 40:140] = (200, 10, 10)
    canvas = Image.fromarray(arr)
    target_poly = [[40, 20], [150, 20], [150, 60], [40, 60]]
    neighbor_poly = [[40, 56], [150, 56], [150, 80], [40, 80]]
    unmasked, masked, info = warp_pipeline_crop_pair(
        canvas, target_poly, [neighbor_poly], ori_flag=0, target_height=64, rotate_vertical=True,
    )
    assert unmasked.height == 64 and masked.size == unmasked.size
    assert info['was_masked'] is True and info['masked_pixels'] > 0
    assert info['method'] == 'pipeline_obb106_head_tail_fill'

    # 2. Verify multiline catalog endpoints, source_menu preservation on recrop, and --pipeline-crop-parity
    seen_commands = []
    menu_img = tmp_path / 'menu_ml.png'
    menu_img.write_bytes(png(160, 90))

    class StubRecognizer:
        metadata = {'model': 'l4_v19'}

    def worker(command, **kwargs):
        seen_commands.append(list(command))
        out = Path(command[command.index('--out-root') + 1])
        out.mkdir()
        cache = Path(command[command.index('--inspection-dbnet-cache') + 1])
        cache.mkdir(exist_ok=True)
        (cache / 'heatmap.png').write_bytes(png())
        (out / 'strip.png').write_bytes(png(64, 64))
        (out / 'crops_manifest.jsonl').write_text(json.dumps({
            'ctc_crop': 'strip.png', 'display_crop': 'strip.png', 'orientation_flag': 0,
            'raw_polygon': [[10, 10], [80, 10], [80, 40], [10, 40]],
        }), encoding='utf-8')
        (out / 'ppv6_crop_audit.json').write_text(json.dumps({
            'runtime_config': {'post_op': {'thresh': .2, 'unclip_ratio': 1.4, 'box_thresh': .45}},
        }), encoding='utf-8')
        return type('Result', (), {'returncode': 0})()

    monkeypatch.setattr(inspector.subprocess, 'run', worker)
    app = Inspector(StubRecognizer(), tmp_path / 'out', Path('paddle'))
    app._multiline_catalog = {
        'batch8_r35__menu_ml': {
            'id': 'batch8_r35__menu_ml',
            'dataset': 'batch8_r35',
            'page_id': 'menu_ml',
            'source_path': menu_img,
            'sources': ['gemini_vlm'],
            'multiline_count': 2,
            'multiline_crops': [
                {'crop_id': 'menu_ml__ppv6_001', 'flag_source': 'gemini_vlm', 'text': '一行目\n二行目',
                 'raw_polygon': [[10, 10], [80, 10], [80, 40], [10, 40]]},
                {'crop_id': 'menu_ml__ppv6_002', 'flag_source': 'gemini_vlm', 'text': 'A\nB', 'raw_polygon': []},
            ],
        }
    }
    monkeypatch.setattr(app.worker, 'submit', lambda fn, *args: fn(*args))
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        from urllib.parse import quote
        with urlopen(base + '/api/multiline-menus?dataset=batch8_r35&q=' + quote('一行目')) as response:
            cat = json.load(response)
            assert cat['total'] == 1 and cat['items'][0]['id'] == 'batch8_r35__menu_ml'
        req = Request(
            base + '/api/jobs/from-multiline',
            data=json.dumps({'menu_id': 'batch8_r35__menu_ml', 'rotation': 0}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urlopen(req) as response:
            assert response.status == 202
            jid = json.load(response)['id']
        assert '--pipeline-crop-parity' in seen_commands[0]
        with urlopen(base + f'/api/jobs/{jid}') as response:
            job = json.load(response)
            assert job['source_menu']['page_id'] == 'menu_ml'
            assert job['source_menu']['multiline_count'] == 2
        with urlopen(Request(base + f'/api/jobs/{jid}/recrop?threshold=0.3&expansion=1.2',
                             method='POST', headers={'Content-Type': 'application/json'})) as response:
            jid2 = json.load(response)['id']
        with urlopen(base + f'/api/jobs/{jid2}') as response:
            job2 = json.load(response)
            assert job2['source_menu']['page_id'] == 'menu_ml'
        with pytest.raises(HTTPError) as caught:
            urlopen(Request(base + '/api/jobs/from-multiline',
                            data=json.dumps({'menu_id': 'missing'}).encode('utf-8'),
                            headers={'Content-Type': 'application/json'}, method='POST'))
        assert caught.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        app.worker.shutdown()
