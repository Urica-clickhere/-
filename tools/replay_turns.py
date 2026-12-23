"""Replay local paired-experiment WAVs one side at a time, without ASR or future labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import wave

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.signal import resample_poly
from voice_security.endpoint import Endpoint
from voice_security.turn_gru import TurnWindow, TurnPolicy


def replay(path):
    with wave.open(str(path), 'rb') as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (44100, 2, 2):
            raise ValueError("Expected stereo PCM16, 44100 Hz")
        samples = np.frombuffer(f.readframes(f.getnframes()), '<i2').reshape(-1, 2)
    x = resample_poly(samples.mean(1, dtype=np.float32), 160, 441)
    raw = np.clip(np.rint(x), -32768, 32767).astype('<i2').tobytes()
    stats = Counter(tracks=1)
    model = TurnPolicy()
    assert model.mode == 'gru'
    baseline, live = Endpoint(), Endpoint()
    history = TurnWindow()
    extended = False
    for start in range(0, len(raw)-639, 640):
        frame = raw[start:start+640]
        if baseline.feed(frame):
            stats["base_cuts"] += 1
        pcm = live.feed(frame)
        if pcm:
            stats["gru_cuts"] += 1
            if extended:
                stats["delayed_cuts"] += 1
            extended = False
            history.clear()
            continue
        sample = history.push(frame, live.pause)
        if sample is not None and model.predict(sample):
            live.protect_gap()
        if live.pause >= live._base_wait:
            extended = True
        elif extended and live.pause == 0:
            stats["continued_after_deadline"] += 1
            extended = False
    if extended:
        stats["unfinished"] += 1
    assert model.mode == 'gru'
    stats.update(calls=model.calls, positive=model.positive)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["partition"] == "val"]
    paths = [args.data / r[side] for r in rows for side in ("A", "B")]
    counts = Counter(sessions=len(set(r["session"] for r in rows)))
    with ProcessPoolExecutor(args.workers) as pool:
        for index, result in enumerate(pool.map(replay, paths, chunksize=4), 1):
            counts.update(result)
            if index % 200 == 0:
                print(index, len(paths), flush=True, file=sys.stderr)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
