# -*- coding: utf-8 -*-
"""ASR 自评：WER（词错误率）/ SER（句错误率）

清单 JSONL 每行：{"audio": "xx.mp3", "ref": "标准文本"}
用法：
    python 识别评测.py --manifest 输出/asr_test/manifest.jsonl --model auto
    python 识别评测.py --manifest 输出/asr_test/manifest.jsonl --asr_url http://127.0.0.1:8000/asr
"""
import argparse
import json
import os
import re
import time
import unicodedata
import urllib.request


def guifan_wenben(s):
    """ASR 文本规范化：全角转半角、去标点空白、英文小写；数字保留"""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "Z", "C"):
            continue
        if ch.isspace():
            continue
        out.append(ch)
    return "".join(out)


_CI = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def fenci_chars(s):
    return list(guifan_wenben(s))


def fenci_words(s):
    """词级切分：优先 jieba，否则中文单字 + 连续英文数字为一个 token"""
    t = guifan_wenben(s)
    try:
        import jieba
        return [w for w in jieba.lcut(t) if w.strip()]
    except Exception:
        return _CI.findall(t)


def bianji_juli(ref, hyp):
    """Levenshtein 距离（插入/删除/替换 各 1）"""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        a = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def suan_wer_ser(cu_shi, can_kao, fenci=fenci_chars):
    """多条样本 -> (WER, SER, 每条明细)
    WER = 总编辑距离 / 总参考长度；SER = 出错句数 / 总句数
    """
    tot_e = tot_n = err_sent = 0
    xq = []
    for h, r in zip(cu_shi, can_kao):
        rh, rr = fenci(h), fenci(r)
        e = bianji_juli(rr, rh)
        tot_e += e
        tot_n += max(1, len(rr))
        err = e > 0
        err_sent += int(err)
        xq.append({"ref": r, "hyp": h, "edits": e, "ref_len": len(rr),
                   "sent_err": bool(err)})
    n = max(1, len(xq))
    return (tot_e / max(1, tot_n)), (err_sent / n), xq


def _shibie_shengcheng(asr_url, zuijia=8):
    def fn(audio_path):
        with open(audio_path, "rb") as f:
            body = f.read()
        req = urllib.request.Request(asr_url, data=body, method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode("utf-8")).get("result", "")
    return fn


def _shibie_bendi(model):
    import 语音识别服务 as asr
    return lambda p: asr.shibie_wenjian(p, model=model)


def pinggu_qingdan(manifest, model="auto", asr_url=None):
    items = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    base = os.path.dirname(os.path.abspath(manifest))
    fn = _shibie_shengcheng(asr_url) if asr_url else _shibie_bendi(model)
    t0 = time.time()
    cu, ck, hy = [], [], []
    for it in items:
        p = it["audio"]
        if not os.path.isabs(p):
            p = os.path.join(base, p)
        cu.append(fn(p)); ck.append(it["ref"]); hy.append(p)
    wc, sc, xq = suan_wer_ser(cu, ck, fenci_chars)
    ww, sw, xq_w = suan_wer_ser(cu, ck, fenci_words)
    for a, b in zip(xq, xq_w):
        a["edits_word"] = b["edits"]; a["ref_len_word"] = b["ref_len"]
    return {"n": len(items), "WER_char": round(wc, 4), "SER_char": round(sc, 4),
            "WER_word": round(ww, 4), "SER_word": round(sw, 4),
            "seconds": round(time.time() - t0, 1), "details": xq}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--asr_url", default=None)
    ap.add_argument("--output_json", default=None)
    a = ap.parse_args()
    res = pinggu_qingdan(a.manifest, model=a.model, asr_url=a.asr_url)
    out = a.output_json or os.path.splitext(a.manifest)[0] + "_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("[asr-eval] n=%d  WER(字)=%.3f  SER(句)=%.3f  WER(词)=%.3f  SER(词)=%.3f  %.1fs"
          % (res["n"], res["WER_char"], res["SER_char"], res["WER_word"], res["SER_word"], res["seconds"]))
    print("已写出", out)
