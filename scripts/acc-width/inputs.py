"""Original model exports, frozen inputs and archived controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
from plan import DEPTHS

work = Path("work/acc-width")
out = Path("results/acc-width")
sample = Path("results/resnet-1000")
deep = Path("results/resnet-depth")


def weights(d):
    return Path("work/build/weights.bin") if d == 20 else Path(f"work/depth/{d}/weights.bin")


def check_files():
    sums = json.loads((sample / "manifest.json").read_text())["sha256"]
    deepmeta = json.loads((deep / "manifest.json").read_text())["models"]
    for d in (56, 110):
        sums[str(weights(d))] = deepmeta[str(d)]["weights"]
    files = [
        sample / "sample.csv",
        Path("work/k1000/images.bin"),
        Path("work/data/test.parquet"),
        *map(weights, DEPTHS),
    ]
    for p in files:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sums[str(p)], p


def saved(d, name):
    if d == 20:
        return np.load(sample / f"logits/host/{name}.npy")
    with np.load(deep / f"logits/host/resnet-{d}-{name}.npz") as data:
        assert np.array_equal(data["rows"], np.arange(1000))
        return data["logits"]
