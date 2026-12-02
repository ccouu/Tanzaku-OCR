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
    Recognizer, decode_upload, make_handler, model_assets, owned_frame_slices, top5_frames, sha,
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
    from outputs.recognition.experiments.l2_v14_r35_321_4ep_20261130.eval_l2_v14_charlm import stitch_window_logps
    for width in (1, 59, 512, 513, 900, 1531):
        ranges = window_ranges(width, 512, 100)
        logps = [torch.randn((b-a+3)//4, 8) for a, b in ranges]
        owned = owned_frame_slices(ranges, [len(x) for x in logps])
        actual = torch.cat([lp[a:b] for lp, (a,b) in zip(logps, owned)])
        assert torch.equal(actual, stitch_window_logps(logps, ranges))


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
