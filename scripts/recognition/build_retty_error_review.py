"""Build a static top-error review from saved predictions; no inference or asset edits."""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'outputs/recognition/training_runs/l2_magazine_heavy_synth40_replay50_real10_full10'
PRED = EXP / 'evaluation/paired_predictions_retty300_val.jsonl'
MANIFEST = ROOT / 'data/processed/recognition/retty_quality300_vlm_20261121/manifests/new_val_all_ok.jsonl'
OUT = EXP / 'evaluation/retty_val_top30'
ARM = 'main_ep10_raw'


def edits(gt: str, pred: str) -> tuple[int, int, int]:
    # Cells hold distance and deletion/insertion/substitution counts, deterministic ties.
    previous = [(j, 0, j, 0) for j in range(len(pred) + 1)]
    for i, a in enumerate(gt, 1):
        current = [(i, i, 0, 0)]
        for j, b in enumerate(pred, 1):
            if a == b:
                current.append(previous[j - 1])
            else:
                cost, d, ins, s = previous[j - 1]
                candidates = [(cost + 1, d, ins, s + 1)]
                cost, d, ins, s = previous[j]
                candidates.append((cost + 1, d + 1, ins, s))
                cost, d, ins, s = current[j - 1]
                candidates.append((cost + 1, d, ins + 1, s))
                current.append(min(candidates, key=lambda x: x[0]))
        previous = current
    return previous[-1][1:]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = [json.loads(line) for line in PRED.read_text(encoding='utf-8').splitlines() if line.strip()]
    metadata = {r['crop_id']: r for r in (json.loads(line) for line in MANIFEST.read_text(encoding='utf-8').splitlines() if line.strip())}
    assert len(rows) == 174 and len({r['id'] for r in rows}) == len(rows)
    scored = []
    for row in rows:
        gt, pred = row['gt'], row['preds'][ARM]
        d, ins, s = edits(gt, pred)
        count = d + ins + s
        row = {**row, 'D': d, 'I': ins, 'S': s, 'edits': count, 'gt_chars': len(gt), 'cer': count / max(1, len(gt))}
        if count:
            scored.append(row)
    scored.sort(key=lambda r: (-r['cer'], -r['edits'], -r['gt_chars'], r['id']))
    selected = scored[:30]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'assets').mkdir(exist_ok=True)
    cards = []
    for rank, row in enumerate(selected, 1):
        meta = metadata[row['id']]
        source = ROOT / meta['display_crop_rel']
        assert source.is_file(), source
        if meta.get('display_sha256'):
            assert sha(source) == meta['display_sha256'], source
        filename = f'{rank:02d}_{source.name}'
        shutil.copyfile(source, OUT / 'assets' / filename)
        row.update(rank=rank, image=f'assets/{filename}', image_sha256=sha(source), restaurant_id=meta.get('restaurant_id'), source_image=meta.get('source_image'), source_crop=meta['display_crop_rel'])
        esc = html.escape
        pred = row['preds'][ARM]
        base = row['preds']['source_step1000_raw']
        e1 = row['preds'].get('main_ep01_raw', '')
        row['source_edits'] = sum(edits(row['gt'], base))
        delta = row['edits'] - row['source_edits']
        status = 'improved' if delta < 0 else ('worsened' if delta > 0 else 'same edit count')
        cards.append(f'''<article id="case-{rank}"><header><b>#{rank} · CER {row['cer']:.1%}</b> · {row['edits']} edits / {row['gt_chars']} GT characters · D/I/S {row['D']}/{row['I']}/{row['S']} · {'Vertical' if row['ori'] else 'Horizontal'}</header>
<p class="id">{esc(row['id'])} · Restaurant {esc(str(row['restaurant_id']))}</p>
<a href="{esc(row['image'], quote=True)}" target="_blank" rel="noopener"><img loading="lazy" src="{esc(row['image'], quote=True)}" alt="Native upright crop {rank}"></a>
<dl><dt>Ground truth (VLM)</dt><dd class="gt" lang="ja">{esc(row['gt'])}</dd><dt>Epoch 10 RAW</dt><dd lang="ja">{esc(pred) or '[EMPTY]'}</dd><dt>Original Step1000 RAW</dt><dd lang="ja">{esc(base) or '[EMPTY]'}</dd><dt>Epoch 1 RAW</dt><dd lang="ja">{esc(e1) or '[EMPTY]'}</dd></dl>
<p>Epoch 10 vs original source: <b>{status}</b> ({delta:+d} edits). <a href="#top">Back to top</a></p></article>''')
    nav = ' '.join(f'<a href="#case-{i}">{i}</a>' for i in range(1, len(selected) + 1))
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Retty validation — Top 30 errors</title>
<style>body{{font:16px system-ui,sans-serif;margin:24px auto;padding:0 18px;max-width:1200px;background:#10151d;color:#e8eef7}}a{{color:#8bc8ff}}article{{background:#1b2533;padding:18px;border:1px solid #3c4e68;border-radius:10px;margin:24px 0;scroll-margin-top:12px}}header{{line-height:1.8}}img{{max-width:100%;max-height:360px;background:white;object-fit:contain;border:1px solid #999}}dt{{font-size:14px;color:#b7c7dd;margin-top:12px}}dd{{margin:4px 0;white-space:pre-wrap;overflow-wrap:anywhere;font-size:24px}}.gt{{color:#96e6ab}}.id{{font-size:13px;overflow-wrap:anywhere}}nav a{{display:inline-block;padding:6px 10px}}p{{line-height:1.6}}</style></head>
<body id="top"><h1>Retty validation: Top 30 errors</h1><p>Latest heavy-augmentation candidate <b>main epoch 10 RAW</b>, FP32 canonical greedy, no CharLM. Top 30 of {len(scored)} error crops from all {len(rows)} validation crops. Ranked by descending per-line CER, then edit count, then reference length; CER can exceed 100% with insertions. This ranks by normalized error, not total corpus contribution.</p>
<p>VLM ground truth is provisional. Images are native upright display crops; click to inspect original crop pixels. Source and epoch 1 predictions are included for comparison. No inference, training or label changes were performed to build this page.</p>
<p><a href="top30.json">Download all 30 cases (JSON)</a> · <a href="top30.csv">CSV</a> · <a href="provenance.json">Provenance</a></p><nav>{nav}</nav>{''.join(cards)}</body></html>'''
    (OUT / 'index.html').write_text(document, encoding='utf-8')
    (OUT / 'top30.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'top30.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rank', 'crop_id', 'gt', 'epoch10_raw', 'source_raw', 'epoch1_raw', 'cer', 'edits', 'D', 'I', 'S', 'image'])
        for r in selected:
            writer.writerow([r['rank'], r['id'], r['gt'], r['preds'][ARM], r['preds']['source_step1000_raw'], r['preds'].get('main_ep01_raw', ''), r['cer'], r['edits'], r['D'], r['I'], r['S'], r['image']])
    provenance = {'arm': ARM, 'prediction_sha256': sha(PRED), 'manifest_sha256': sha(MANIFEST), 'report_sha256': sha(EXP / 'evaluation/report.json'), 'cohort_count': len(rows), 'error_count': len(scored), 'review_count': len(selected), 'ranking': 'descending CER, edits, GT length; ascending crop ID', 'inference_performed': False, 'images_verified': len(selected)}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ('src', 'href') and value and not value.startswith('#'):
                    assert (OUT / value).is_file(), value
    Links().feed(document)
    print(json.dumps({'page': str(OUT / 'index.html'), **provenance}, indent=2))


if __name__ == '__main__':
    main()
