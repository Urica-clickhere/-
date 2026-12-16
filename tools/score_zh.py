"""离线计算已分词的中文对照结果。只输出汇总，无需联网或模型。"""
import json
import argparse
from pathlib import Path


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        cur = [i]
        for j, token in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (word != token)))
        prev = cur
    return prev[-1]


def score(lines):
    n_words = errors = sent_errors = 0
    ids = set()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key, ref, hyp = row['id'], row['ref'], row['hyp']
            if not isinstance(key, str) or not key.strip() or key.strip() in ids:
                raise ValueError
            if not ref or not all(isinstance(toks, list) for toks in (ref, hyp)):
                raise ValueError
            if any(not isinstance(w, str) or not w or len(w.split()) != 1 or w.strip() != w
                   for w in ref + hyp):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise ValueError(f'第 {i} 行的编号重复或格式不正确') from None
        ids.add(key.strip())
        n_words += len(ref)
        errors += distance(ref, hyp)
        sent_errors += ref != hyp
    if not n_words:
        raise ValueError('没有可计分的参考句子')
    return dict(reference_words=n_words, edits=errors, sentences=len(ids),
                wrong_sentences=sent_errors, WER=errors/n_words, SER=sent_errors/len(ids))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs', type=Path, help='一行一句，id 唯一，ref 和 hyp 是分好词的字符串数组')
    args = ap.parse_args()
    with args.pairs.open(encoding='utf-8-sig') as f:
        try:
            print(json.dumps(score(f), ensure_ascii=False, indent=2))
        except ValueError as e:
            ap.error(str(e))
