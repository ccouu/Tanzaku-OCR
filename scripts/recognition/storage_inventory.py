"""Read-only recursive storage inventory; does not follow links or remove files."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.relative_to(root)
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    suffixes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    skipped: list[str] = []
    errors: list[dict] = []
    total = count = 0
    start = time.time()
    with gzip.open(out / 'inventory.jsonl.gz', 'wt', encoding='utf-8') as stream:
        pending = [root]
        while pending:
            directory = pending.pop()
            if directory == out:
                continue
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        p = Path(entry.path)
                        rel = p.relative_to(root).as_posix()
                        if entry.is_symlink():
                            skipped.append(rel)
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if hasattr(p, 'is_junction') and p.is_junction():
                                    skipped.append(rel)
                                    continue
                                pending.append(p)
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            size = st.st_size
                            stream.write(json.dumps({'path': rel, 'bytes': size, 'mtime_ns': st.st_mtime_ns}, ensure_ascii=False) + '\n')
                            count += 1
                            total += size
                            parts = rel.split('/')
                            for depth in (1, 2, 3, 4, 5, 6):
                                if len(parts) > depth:
                                    key = '/'.join(parts[:depth])
                                    groups[key][0] += size
                                    groups[key][1] += 1
                            ext = p.suffix.lower() or '[no extension]'
                            suffixes[ext][0] += size
                            suffixes[ext][1] += 1
                            if count % 100000 == 0:
                                stream.flush()
                                print(f'Inventoried {count:,} files / {total / 2**30:.2f} GiB', flush=True)
                        except OSError as exc:
                            errors.append({'path': rel, 'error': str(exc)})
            except OSError as exc:
                errors.append({'path': str(directory), 'error': str(exc)})
    summary = {
        'root': str(root), 'total_bytes': total, 'file_count': count,
        'elapsed_seconds': round(time.time() - start, 2),
        'groups': [{'path': k, 'bytes': v[0], 'files': v[1]} for k, v in sorted(groups.items(), key=lambda kv: -kv[1][0])],
        'suffixes': [{'suffix': k, 'bytes': v[0], 'files': v[1]} for k, v in sorted(suffixes.items(), key=lambda kv: -kv[1][0])],
        'skipped_links': skipped, 'errors': errors,
    }
    (out / 'inventory_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'bytes': total, 'GiB': round(total / 2**30, 2), 'files': count, 'elapsed_seconds': summary['elapsed_seconds'], 'errors': len(errors), 'skipped_links': len(skipped)}, ensure_ascii=False), flush=True)
    for item in summary['groups']:
        if item['path'].count('/') <= 2 and item['bytes'] >= 150 * 2**20:
            print(f"{item['bytes']/2**30:8.2f} GiB {item['files']:9,d} files  {item['path']}")


if __name__ == '__main__':
    main()
