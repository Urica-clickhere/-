"""核对双人音轨、表情文件、官方验证索引。只读本地文件路径，不修改数据。"""
import argparse
import csv
from collections import Counter
from pathlib import Path
import json

ROLES = {
    'Expert_video': 'P1', 'Novice_video': 'P2',
    'P25': 'P1', 'P26': 'P2', 'P41': 'P1', 'P42': 'P2',
    'P45': 'P1', 'P46': 'P2',
}


def stem_set(folder, suffix):
    if not folder.is_dir():
        raise ValueError(f'缺少目录 {folder}')
    return {p.relative_to(folder).with_suffix('').as_posix()
            for p in folder.rglob('*' + suffix)
            if not p.name.startswith('.') and p.is_file()}


def emotion(stem):
    source, session, role, clip = stem.split('/')
    return '/'.join([source, session, ROLES[role], clip])


def stats(data, index):
    summary = {}
    sessions = {}
    for name in ('train', 'val'):
        root = data / name
        if (root / name / 'Audio_files').is_dir():
            root = root / name
        wav = stem_set(root / 'Audio_files', '.wav')
        video = stem_set(root / 'Video_files', '.mp4')
        labels = stem_set(root / 'Emotion', '.csv')
        mapped = {emotion(f) for f in wav}
        if len(mapped) != len(wav):
            raise ValueError('角色映射有冲突，需检查')
        sessions[name] = {'/'.join(k.split('/')[:2]) for k in wav}
        num = Counter((s, session, clip) for s, session, role, clip in
                      (v.split('/') for v in mapped))
        paired = Counter((s, session, clip) for s, session, role, clip in
                         (v.split('/') for v in mapped & labels))
        summary[name] = dict(wav=len(wav), paired_clips=sum(n == 2 for n in num.values()),
                             sessions=len(sessions[name]), mp4=len(video), emotion=len(labels),
                             matching_tracks=len(mapped & labels),
                             complete_pairs=sum(n == 2 for n in paired.values()),
                             wav_without_emotion=sorted(mapped - labels),
                             emotion_without_wav=sorted(labels - mapped),
                             video_wav_mismatch=sorted(video ^ wav))
    summary['common_session_directories'] = len(sessions['train'] & sessions['val'])
    if index:
        with index.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        forward = [r['speaker_path'].strip().replace('\\', '/') for r in rows]
        reverse = [r['listener_path'].strip().replace('\\', '/') for r in rows]
        order = forward + reverse
        # 只检查覆盖范围，不生成、重排或过滤官方索引。
        summary['official_val'] = dict(
            pairs=len(rows), directions=len(order), unique_tracks=len(set(order)),
            missing_audio=len(set(order) - wav), missing_video=len(set(order) - video),
            missing_emotion_after_map=len({emotion(f) for f in order} - labels),
            unmapped_recola_paths=sum(s.startswith('RECOLA/') and s not in labels for s in order),
            audio_not_in_index=len(wav - set(order)))
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('.'))
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--index', type=Path, help='官方自测包 person_specific_val.csv，可省略')
    args = ap.parse_args()
    report = stats(args.data, args.index)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for name, row in report.items():
        print(name, {k: (len(v) if isinstance(v, list) else v) for k,v in row.items()}
              if isinstance(row, dict) else row)
