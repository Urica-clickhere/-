"""在数据目录离线回放仓库端点。只写汇总，不发送请求、不保留音频或转写。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def init_worker(repo):
    global Endpoint, FRAME_BYTES
    sys.path.insert(0, str(repo))
    from voice_security.endpoint import Endpoint, FRAME_BYTES


def replay(pcm):
    detector = Endpoint()
    count, marks = 0, []
    for i in range(0, len(pcm), FRAME_BYTES):
        frame = pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b'\x00')
        if detector.feed(frame) is not None:
            count += 1
            marks.append(i // FRAME_BYTES + 1)
    pending = bool(detector.take())
    return dict(no_start=int(not count and not pending),
                pending_only=int(not count and pending), auto_any=int(count > 0),
                auto_count=count, tail_pending=int(pending)), marks


def probe(job):
    split, path = job
    proc = subprocess.run(
        ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror',
         '-threads', '1', '-filter_threads', '1', '-i', str(path),
         '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'],
        capture_output=True, check=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    raw = proc.stdout
    if not raw:
        raise ValueError(f'空音轨 {path}')
    samples = np.frombuffer(raw, '<i2')
    half = np.rint(samples.astype(np.float32) * 0.5).astype('<i2').tobytes()
    a, am = replay(raw)
    b, bm = replay(half)
    quiet = min(len(samples), len(samples) // 320 * 320)
    rms = np.sqrt(np.mean(samples[:quiet].reshape(-1, 320).astype(np.float32)**2, axis=1))
    row = {'tracks': 1, 'full_peak_frame_rms_below_110': int(rms.max() < 110),
           'lost_start_at_half': int(not a['no_start'] and b['no_start']),
           'gained_start_at_half': int(a['no_start'] and not b['no_start']),
           'auto_count_changed': int(len(am) != len(bm)),
           'auto_count_decreased': int(len(am) > len(bm)),
           'auto_count_increased': int(len(am) < len(bm))}
    for tag, values in [('original', a), ('half', b)]:
        row.update({tag + '_' + k: v for k, v in values.items()})
    return split, path.parents[2].name, row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='.', type=Path, help='包含 train 和 val 的数据根目录')
    ap.add_argument('--repo', required=True, type=Path, help='含 voice_security 的本地仓库根目录')
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--limit', type=int, default=0, help='每集最多文件数，0 为全量')
    ap.add_argument('--out', required=True, type=Path, help='另存汇总 JSON 的路径')
    args = ap.parse_args()
    if not shutil.which('ffmpeg'):
        ap.error('请先将 FFmpeg 所在目录加入 PATH')
    if args.workers < 1 or args.limit < 0:
        ap.error('并行数须为正，文件数限制不可为负')
    jobs = []
    for split in ['train', 'val']:
        folder = args.data / split / split / 'Audio_files'
        if not folder.exists():
            folder = args.data / split / 'Audio_files'
        files = sorted(p for p in folder.rglob('*.wav') if not p.name.startswith('.'))
        if not files:
            ap.error(f'没有找到 {folder} 下的 WAV')
        jobs.extend((split, p) for p in files[:args.limit or None])
    repo = args.repo.resolve()
    src = (repo / 'voice_security' / 'endpoint.py').read_bytes().replace(b'\r\n', b'\n')
    report = dict(endpoint_sha256_lf=hashlib.sha256(src).hexdigest(),
                  ffmpeg=subprocess.check_output(['ffmpeg', '-version']).decode().splitlines()[0],
                  numpy=np.__version__, files=len(jobs), limit=args.limit)
    results = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(repo,)) as workers:
        for i, (split, corpus, values) in enumerate(workers.map(probe, jobs, chunksize=4), 1):
            for group in [split, split + '/' + corpus, 'total']:
                results[group].update(values)
            if i % 250 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)}', flush=True)
    report['counts'] = results
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(results['total'], ensure_ascii=False))


if __name__ == '__main__':
    main()
