"""Audited disposable-data cleanup and exact duplicate checkpoint storage sharing.

The additional legacy-checkpoint mode implements explicit user authorization for
recognition V1–V72 .pt deletion. Raw menus, newer/L2 models, evaluation fixtures,
code and recipes are protected. Directory links are rejected.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'outputs/cleanup/20261123_synthetic_prune'
IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
SYNTH_TRAIN = (
    'data/processed/synthetic_base_v1/ctc_lines/images/train/',
    'data/processed/synthetic_base_v1/yolo_obb/images/train/',
    'data/datasets/recognition/v27_fonts/masks/train/',
    'outputs/recognition/training/v40_new_characters_2000/targeted/images/train/',
)
PRESERVE_PARTS = {'evaluation', 'eval', 'review', 'validation', 'val', 'test', 'heldout', 'holdout', 'frozen_probes', 'payload', 'downloads'}
LEGACY_TAG = ''


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safe_file(rel: str) -> Path:
    p = ROOT / rel
    if p.is_absolute() and not p.is_relative_to(ROOT):
        raise ValueError(f'Outside workspace: {rel}')
    q = p.resolve(strict=True)
    if q != p or not q.is_relative_to(ROOT) or q == ROOT:
        raise ValueError(f'Path resolution changed/outside workspace: {rel}')
    for parent in (p.parent, *p.parent.parents):
        if parent == ROOT:
            break
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError(f'Linked ancestor: {rel}')
    if p.is_symlink() or not p.is_file():
        raise ValueError(f'Not a plain file: {rel}')
    return p


def iter_inventory():
    with gzip.open(AUDIT / 'inventory.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def reason_to_delete(rel: str) -> str | None:
    if rel.startswith('.cache/test-runs/'):
        return 'completed automated-test scratch copies; not original research checkpoints'
    parts = rel.split('/')
    if any(s in PRESERVE_PARTS for s in parts):
        return None
    if (len(parts) > 5 and parts[:2] == ['outputs', 'recognition']
            and parts[2] in {'training_runs', 'experiments', 'pilots', 'training'}
            and (parts[4] == 'chunks' or (parts[4] in {'stage_a', 'stage_b'} and parts[5] == 'chunks'))):
        name = parts[-1]
        if name.endswith(('.tar.gz', '.tgz', '.tar')) or re.search(r'\.part\d+$', name):
            return 'regenerable completed Colab upload archive/chunks; extracted sources, menus and checkpoints retained'
    if any(rel.startswith(prefix) for prefix in SYNTH_TRAIN) and Path(rel).suffix.lower() in IMAGE_EXT:
        return 'explicit synthetic TRAIN render/mask; recipe, labels, fonts and validation/test retained'
    return None


def plan_delete() -> None:
    sizes = defaultdict(int)
    counts = defaultdict(int)
    plan = AUDIT / 'deletion_plan.jsonl.gz'
    with gzip.open(plan, 'wt', encoding='utf-8') as out:
        for row in iter_inventory():
            reason = reason_to_delete(row['path'])
            if reason:
                safe_file(row['path'])
                out.write(json.dumps({**row, 'reason': reason}, ensure_ascii=False) + '\n')
                sizes[reason] += row['bytes']
                counts[reason] += 1
    summary = {'planned_bytes': sum(sizes.values()), 'planned_files': sum(counts.values()),
               'groups': [{'reason': k, 'bytes': v, 'files': counts[k]} for k, v in sizes.items()],
               'plan_sha256': sha(plan), 'unique_checkpoint_deletion': False}
    write_json(AUDIT / 'deletion_plan_summary.json', summary)
    print(json.dumps(summary), flush=True)


def execute_delete() -> None:
    summary = json.loads((AUDIT / 'deletion_plan_summary.json').read_text())
    plan = AUDIT / 'deletion_plan.jsonl.gz'
    assert sha(plan) == summary['plan_sha256']
    before = shutil.disk_usage(ROOT).free
    done = total = 0
    errors = []
    with gzip.open(plan, 'rt', encoding='utf-8') as f, gzip.open(AUDIT / 'deleted_files.jsonl.gz', 'wt', encoding='utf-8') as log:
        for line in f:
            row = json.loads(line)
            rel = row['path']
            try:
                assert reason_to_delete(rel) == row['reason']
                p = safe_file(rel)
                st = p.stat()
                if st.st_size != row['bytes'] or st.st_mtime_ns != row['mtime_ns']:
                    raise ValueError('Changed since inventory; skipped')
                p.unlink()
                log.write(json.dumps(row, ensure_ascii=False) + '\n')
                done += 1
                total += row['bytes']
                if done % 5000 == 0:
                    log.flush()
                    print(f'Deleted {done:,} audited disposable files / {total / 2**30:.2f} GiB', flush=True)
            except (OSError, ValueError, AssertionError) as exc:
                errors.append({'path': rel, 'error': str(exc)})
    rep = {'deleted_files': done, 'deleted_logical_bytes': total, 'free_before': before,
           'free_after': shutil.disk_usage(ROOT).free, 'errors': errors,
           'preserved_unique_models_and_original_menus': True}
    write_json(AUDIT / 'deletion_result.json', rep)
    print(json.dumps(rep), flush=True)


def plan_checkpoint_duplicates() -> None:
    by_size = defaultdict(list)
    for row in iter_inventory():
        rel = row['path']
        if (rel.startswith(('outputs/recognition/', 'archive/', 'checkpoints/'))
                and Path(rel).suffix.lower() in {'.pt', '.pth', '.ckpt'} and row['bytes'] > 8 * 2**20
                and (ROOT / rel).is_file()):
            by_size[row['bytes']].append(row)
    groups = defaultdict(list)
    n = total_read = 0
    with gzip.open(AUDIT / 'checkpoint_hashes.jsonl.gz', 'wt', encoding='utf-8') as log:
        for size, rows in by_size.items():
            if len(rows) < 2:
                continue
            for row in rows:
                p = safe_file(row['path'])
                st = p.stat()
                if st.st_size != row['bytes'] or st.st_mtime_ns != row['mtime_ns']:
                    continue
                digest = sha(p)
                item = {**row, 'sha256': digest}
                log.write(json.dumps(item) + '\n')
                groups[(size, digest)].append(item)
                total_read += size
                n += 1
                if n % 50 == 0:
                    log.flush()
                    print(f'Hashed {n} immutable checkpoint files / {total_read / 2**30:.2f} GiB', flush=True)
    planned = []
    recover = 0
    for (_, digest), rows in groups.items():
        if len(rows) < 2:
            continue
        # Prefer named publication checkpoint, then original downloaded checkpoints over aliases/payload copies.
        rows.sort(key=lambda r: (not r['path'].startswith('checkpoints/'), '/downloads/' not in r['path'], len(r['path']), r['path']))
        source = rows[0]
        for row in rows[1:]:
            sp, dp = safe_file(source['path']), safe_file(row['path'])
            if os.path.samefile(sp, dp) or dp.stat().st_nlink != 1:
                continue
            planned.append({'canonical': source['path'], 'duplicate': row['path'], 'bytes': row['bytes'], 'mtime_ns': row['mtime_ns'], 'sha256': digest})
            recover += row['bytes']
    rep = {'method': 'NTFS hardlinks for exact-byte identical immutable checkpoint copies; every existing path and model content retained',
           'future_write_policy': 'Checkpoint files are immutable. To replace one path independently, write a new file and atomically replace it; never overwrite shared file content in place.',
           'files': planned, 'duplicate_count': len(planned), 'potential_logical_bytes': recover}
    write_json(AUDIT / 'checkpoint_deduplication_plan.json', rep)
    print(json.dumps({'duplicates': len(planned), 'potential_GiB': round(recover / 2**30, 2)}), flush=True)


def execute_checkpoint_duplicates() -> None:
    plan = json.loads((AUDIT / 'checkpoint_deduplication_plan.json').read_text())
    before = shutil.disk_usage(ROOT).free
    done = total = 0
    errors = []
    verified = {}
    with gzip.open(AUDIT / 'checkpoint_deduplicated.jsonl.gz', 'wt', encoding='utf-8') as log:
        for row in plan['files']:
            temporary = None
            try:
                source = safe_file(row['canonical'])
                duplicate = safe_file(row['duplicate'])
                st = duplicate.stat()
                if st.st_size != row['bytes'] or st.st_mtime_ns != row['mtime_ns'] or st.st_nlink != 1:
                    raise ValueError('Duplicate changed or already shared; skipped')
                ss = source.stat()
                signature = (ss.st_size, ss.st_mtime_ns)
                if verified.get(str(source)) != signature:
                    assert sha(source) == row['sha256']
                    verified[str(source)] = signature
                assert sha(duplicate) == row['sha256']
                temporary = duplicate.with_name(duplicate.name + '.dedup-' + uuid.uuid4().hex + '.tmp')
                temporary.resolve().relative_to(ROOT)
                os.link(source, temporary)
                os.replace(temporary, duplicate)
                assert os.path.samefile(source, duplicate)
                log.write(json.dumps(row) + '\n')
                total += row['bytes']
                done += 1
            except (OSError, ValueError, AssertionError) as exc:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
                errors.append({'path': row['duplicate'], 'error': str(exc)})
    rep = {'duplicate_files_shared': done, 'duplicate_logical_bytes_eliminated': total,
           'free_before': before, 'free_after': shutil.disk_usage(ROOT).free, 'errors': errors,
           'all_checkpoint_paths_and_bytes_retained': True, 'unique_model_deletion': False}
    write_json(AUDIT / 'checkpoint_deduplication_result.json', rep)
    print(json.dumps(rep), flush=True)


def allocated_bytes(p: Path) -> int:
    high = ctypes.c_ulong(0)
    api = ctypes.windll.kernel32.GetCompressedFileSizeW
    api.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    api.restype = ctypes.c_ulong
    low = api(str(p), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.windll.kernel32.GetLastError():
        raise ctypes.WinError()
    return (high.value << 32) + low


def compress_preserved() -> None:
    """Transparent NTFS compression preserves paths and content; no WOF/EXE compression."""
    before = shutil.disk_usage(ROOT).free
    seen = set()
    selected = []
    for row in iter_inventory():
        rel = row['path']
        if not rel.startswith(('outputs/recognition/', 'archive/')) or row['bytes'] < 2**20:
            continue
        if Path(rel).suffix.lower() not in {'.pt', '.pth', '.ckpt', '.jsonl', '.json', '.ttf', '.otf', '.ttc', '.bin'}:
            continue
        if not (ROOT / rel).is_file():
            continue
        p = safe_file(rel)
        st = p.stat()
        identity = (st.st_dev, st.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        if getattr(st, 'st_file_attributes', 0) & 0x800:  # FILE_ATTRIBUTE_COMPRESSED
            continue
        selected.append((p, rel, allocated_bytes(p)))
    total_saved = count = 0
    errors = []
    with gzip.open(AUDIT / 'ntfs_compression.jsonl.gz', 'wt', encoding='utf-8') as log:
        for start in range(0, len(selected), 8):
            batch = selected[start:start + 8]
            result = subprocess.run(['compact.exe', '/C', '/I', '/Q', *[str(x[0]) for x in batch]], capture_output=True)
            for p, rel, old in batch:
                new = allocated_bytes(p)
                saved = max(0, old - new)
                total_saved += saved
                count += 1
                log.write(json.dumps({'path': rel, 'logical_bytes': p.stat().st_size, 'allocated_before': old, 'allocated_after': new, 'saved_bytes': saved}) + '\n')
            if result.returncode:
                errors.append({'batch': start, 'exit_code': result.returncode})
            if start % 80 == 0:
                log.flush()
                print(f'NTFS compressed {count}/{len(selected)} preserved files; {total_saved / 2**30:.2f} GiB saved so far', flush=True)
    rep = {'files_processed': count, 'allocated_bytes_saved': total_saved, 'free_before': before,
           'free_after': shutil.disk_usage(ROOT).free, 'errors': errors, 'contents_paths_unchanged': True}
    write_json(AUDIT / 'ntfs_compression_result.json', rep)
    print(json.dumps(rep), flush=True)


def old_legacy_checkpoint(rel: str) -> bool:
    """User's additional authorization: recognition V1–V72 .pt only, not L2/YOLO."""
    lower = rel.lower()
    if not lower.endswith('.pt') or re.search(r'(?:^|/)(?:h4_k41_)?l2[^/]*(?:/|$)', lower):
        return False
    # A recognizer trained on YOLO crops (e.g. V38_yolo25) is NOT a YOLO detector.
    if Path(rel).name.lower().startswith('yolo') or '/detection/' in lower:
        return False
    if rel.startswith('archive/stage3_legacy_20261111/'):
        return True
    parts = rel.split('/')
    if rel.startswith('checkpoints/') and len(parts) == 2:
        m = re.search(r'(?:^|_)v(\d+)(?:\.|_|$)', parts[-1], re.I)
        return bool(m and 1 <= int(m.group(1)) < 73)
    if len(parts) < 5 or parts[:2] != ['outputs', 'recognition'] or parts[2] not in {
        'training_runs', 'experiments', 'pilots', 'training', 'evaluation', 'validation', 'review'
    }:
        return False
    # Explicit source checkpoint names and phase subdirectories disambiguate mixed V72/V73 runs.
    m_file = re.search(r'(?:^|_)v(\d+)(?:\.|_|ep|$)', parts[-1], re.I)
    if m_file:
        return 1 <= int(m_file.group(1)) < 73
    for component in reversed(parts[4:-1]):
        m_sub = re.fullmatch(r'v(\d+)', component, re.I)
        if m_sub:
            return 1 <= int(m_sub.group(1)) < 73
    run = parts[3]
    primary = re.search(r'(?:^|_)v(\d+)(?:_|$)', run, re.I)
    if not primary or int(primary.group(1)) >= 73:
        return False
    # Fail closed for a run combining newer V73+ phases unless the file's phase is explicit.
    run_versions = [int(x) for x in re.findall(r'(?:^|_)v(\d+)(?=_|ep|$)', run, re.I)]
    return bool(run_versions and max(run_versions) < 73)


def plan_legacy_checkpoints() -> None:
    rows = []
    for row in iter_inventory():
        if old_legacy_checkpoint(row['path']) and (ROOT / row['path']).is_file():
            p = safe_file(row['path'])
            st = p.stat()
            rows.append({**row, 'mtime_ns': st.st_mtime_ns, 'reason': 'user explicitly authorized deletion of recognition checkpoints before V73'})
    write_json(AUDIT / f'legacy_v1_v72_checkpoint_deletion_plan{LEGACY_TAG}.json', {
        'authorization': 'User2026-11-23: all pt files can be delete prior to V73',
        'files': rows, 'planned_bytes': sum(r['bytes'] for r in rows), 'planned_count': len(rows),
        'protected': 'V73+, all L2 lineages, all detector weights, core candidate and promoted model',
    })
    print(json.dumps({'old_checkpoint_files': len(rows), 'logical_GiB': round(sum(r['bytes'] for r in rows) / 2**30, 3)}), flush=True)


def execute_legacy_checkpoints() -> None:
    plan = json.loads((AUDIT / f'legacy_v1_v72_checkpoint_deletion_plan{LEGACY_TAG}.json').read_text())
    before = shutil.disk_usage(ROOT).free
    total = done = 0
    errors = []
    with gzip.open(AUDIT / f'legacy_v1_v72_checkpoints_deleted{LEGACY_TAG}.jsonl.gz', 'wt', encoding='utf-8') as log:
        for row in plan['files']:
            try:
                rel = row['path']
                assert old_legacy_checkpoint(rel)
                p = safe_file(rel)
                st = p.stat()
                if st.st_size != row['bytes'] or st.st_mtime_ns != row['mtime_ns']:
                    raise ValueError('Changed since plan; skipped')
                p.unlink()
                total += row['bytes']
                done += 1
                log.write(json.dumps(row) + '\n')
            except (OSError, ValueError, AssertionError) as exc:
                errors.append({'path': row['path'], 'error': str(exc)})
    rep = {'files_deleted': done, 'logical_bytes_removed': total, 'free_before': before,
           'free_after': shutil.disk_usage(ROOT).free, 'errors': errors,
           'authorization': plan['authorization'], 'V73_and_L2_and_detectors_preserved': True}
    write_json(AUDIT / f'legacy_checkpoint_deletion_result{LEGACY_TAG}.json', rep)
    print(json.dumps(rep), flush=True)


def main() -> None:
    global LEGACY_TAG
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['plan-delete', 'execute-delete', 'plan-dedup', 'execute-dedup', 'compress-preserved', 'plan-legacy-checkpoints', 'execute-legacy-checkpoints'])
    ap.add_argument('--legacy-pass', default='')
    args = ap.parse_args()
    if args.legacy_pass:
        if not re.fullmatch('[a-z0-9_]+', args.legacy_pass):
            raise ValueError('Invalid audit pass identifier')
        LEGACY_TAG = '_' + args.legacy_pass
    {'plan-delete': plan_delete, 'execute-delete': execute_delete,
     'plan-dedup': plan_checkpoint_duplicates, 'execute-dedup': execute_checkpoint_duplicates,
     'compress-preserved': compress_preserved,
     'plan-legacy-checkpoints': plan_legacy_checkpoints,
     'execute-legacy-checkpoints': execute_legacy_checkpoints}[args.mode]()


if __name__ == '__main__':
    main()
