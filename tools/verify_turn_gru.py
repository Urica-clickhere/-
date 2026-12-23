"""Compare the runtime ensemble to the original frozen validation predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_security.turn_gru import TurnGRU


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    root = parser.parse_args().experiment
    with np.load(root / "cache/val.npz", allow_pickle=False) as data:
        features = data["x"].astype(np.float32)
        keys = list(zip(data["pair"], data["side"], data["t_ms"]))
    with (root / "results/predictions.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or keys != [(r["pair"], r["side"], int(r["t_ms"])) for r in rows]:
        raise ValueError("Predictions and validation windows are not aligned")
    model = TurnGRU()
    actual = np.array([model.score(x) for x in features])
    expected = np.array([float(r["GRU"]) for r in rows])
    diff = float(np.max(np.abs(actual - expected)))
    mismatch = int(np.count_nonzero((actual >= model.threshold) != (expected >= model.threshold)))
    print(json.dumps(dict(windows=len(rows), max_error=diff, decision_mismatches=mismatch)))
    if not diff < .002 or mismatch:
        raise SystemExit("Parity check failed")


if __name__ == "__main__":
    main()
