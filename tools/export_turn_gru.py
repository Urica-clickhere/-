"""Convert the three frozen GRU runs once, using the offline training environment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch


def export(experiment, output):
    config = json.loads((experiment / "results/frozen.json").read_text(encoding="utf-8"))
    spec = config["models"]["GRU"]
    if [run["seed"] for run in spec["runs"]] != [22, 42, 62]:
        raise ValueError("Expected the three frozen GRU runs")
    rows = []
    for run in spec["runs"]:
        path = experiment / "weights" / ("GRU_%d.pt" % run["seed"])
        if sha256(path.read_bytes()).hexdigest() != run["sha256"]:
            raise ValueError("GRU checkpoint digest mismatch")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["name"] != "GRU" or obj["seed"] != run["seed"]:
            raise ValueError("Wrong checkpoint")
        w = obj["weights"]
        rows.append(dict(mu=obj["mean"], std=obj["std"], correction=obj["correction"],
                         wi=w["encoder.weight_ih_l0"].T, wh=w["encoder.weight_hh_l0"].T,
                         bi=w["encoder.bias_ih_l0"], bh=w["encoder.bias_hh_l0"],
                         gamma=w["head.0.weight"], beta=w["head.0.bias"],
                         out=w["head.2.weight"][0], bias=w["head.2.bias"][0]))
    arrays = {k: np.stack([np.asarray(r[k], dtype=np.float32) for r in rows]) for k in rows[0]}
    np.savez_compressed(output, **arrays, threshold=spec["threshold"], schema="a22-turn-gru-v1")
    print("Update WEIGHT_SHA256 after validating parity:", sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.experiment, args.output)
