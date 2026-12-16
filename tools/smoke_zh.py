"""Test only 3 local synthetic voices and 10 fixed sentences. No external API."""
from pathlib import Path
import json
import argparse
import re
import sys
import subprocess
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'runtime')]
from fastapi.testclient import TestClient
from voice_security.api import create_app
from voice_security.asr import ffmpeg_path
from score_zh import distance

PHRASES = ['今天我有点想女儿了', '我今天不高兴', '等一下让我想想', '有人问我要验证码',
           '我想去公园散步', '明天早上一起去看花', '你还记得我刚才说了什么吗',
           '我小时候很喜欢听戏', '今天的天气真好', '我想跟你聊聊天']


def normalize(text):
    return re.sub(r'[\s。，、！？,.!?]', '', unicodedata.normalize('NFKC', text))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('synth', type=Path, help='Folder created by synth.ps1')
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    rows = []
    with TestClient(create_app(model="")) as c:
        health = c.get('/health').json()
        if not health['mp3_ready']:
            raise RuntimeError('Local ASR or FFmpeg unavailable')
        for path in sorted(args.synth.glob('*.wav')):
            name, number = path.stem.rsplit('-', 1)
            if name not in ('Huihui','Yaoyao','Kangkang'):
                raise ValueError('Only use the synthetic fixture directory')
            ref = PHRASES[int(number)]
            mp3 = subprocess.check_output([ffmpeg_path(), '-loglevel', 'error', '-i', str(path),
                                           '-ar','16000','-ac','1','-b:a','64k','-f','mp3','-'])
            start = time.perf_counter()
            ret = c.post('/asr', content=mp3, headers={'Content-Type':'audio/mpeg'})
            ms = round((time.perf_counter()-start)*1000)
            hyp = normalize(ret.json()['result']) if ret.status_code==200 else ''
            rows.append(dict(voice=name, item=int(number), status=ret.status_code,
                             ms=ms, characters=len(ref), edits=distance(ref,hyp)))
            if ref!=hyp:
                print(path.stem, ref, '=>', hyp)
    if len(rows)!=30:
        raise RuntimeError('Expected 3 voices x 10 sentences')
    report = dict(fixture='Windows 3 synthetic voices, 10 fixed phrases; unofficial',
                  backend=health['backend'], count=len(rows),
                  errors=sum(r['status']!=200 for r in rows),
                  CER=sum(r['edits'] for r in rows)/sum(r['characters'] for r in rows),
                  SER=sum(r['edits']>0 for r in rows)/len(rows),
                  median_ms=sum(sorted(r['ms'] for r in rows)[14:16])/2)
    print(report)
    report['rows']=rows
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
