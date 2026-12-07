"""Repeat the BF16 functional check. Use --count 30 to replay the full saved sample."""
import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
build = root / "work/build"
results = root / "results/formats"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--count", type=int, choices=range(1, 31), default=2, metavar="1..30")
count = parser.parse_args().count
env = dict(os.environ, PATH=f"{root}/work/tools/usr/bin:{os.environ['PATH']}")
modes = ("stock", "fp32", "bf16")

def run(mode, guest, *args):
    executable = build / ("spike-stock" if mode == "stock" else "spike-approx")
    data = subprocess.check_output([executable, "--isa=rv64gc", "-m32", build / guest, *args],
                                   env=dict(env, SPIKE_APPROX_FMA=mode))
    return np.frombuffer(data, dtype="<f4")

dots = {}
saved = {}
for mode in modes:
    dots[mode] = run(mode, "dot.elf")
    reference_dot = [1.00390625, 3.8701171875, 15.97607421875, 10.16015625]
    if mode == "bf16":
        # Only a[0] rounds: 1 + 2^-8 rounds to the even BF16 value 1.
        reference_dot = np.array(reference_dot) - 2**-8
    np.testing.assert_array_equal(dots[mode], reference_dot)
    saved[mode] = np.load(results / f"{mode}-logits.npy")
    assert saved[mode].shape == (30, 10) and np.isfinite(saved[mode]).all()
    replay = run(mode, "network.elf", str(count)).reshape(count, 10)
    np.testing.assert_array_equal(replay.view("<u4"), saved[mode][:count].view("<u4"))
    print(f"{mode}: dot and {count} replayed predictions verified", flush=True)

stock, control, reduced = (saved[name] for name in modes)
np.testing.assert_array_equal(stock.view("<u4"), control.view("<u4"))
difference = np.abs(stock - reduced)
ref = np.load(build / "reference.npz")
labels = ref["labels"][:30]
indices = ref["indices"][:30]
out = root / "results/history/bf16-wrapper"
out.mkdir(exist_ok=True)
with (out / "predictions.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["test_index", "label", "stock_class", "control_class", "bf16_class", "max_abs_logit_change"])
    writer.writerows(zip(indices, labels, stock.argmax(1), control.argmax(1), reduced.argmax(1), difference.max(1)))
with (out / "dot.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mode", 1, 16, 128, 2048])
    for mode in modes:
        writer.writerow([mode, *map(float, dots[mode])])
print("Correct (stock, BF16):", (stock.argmax(1) == labels).sum(), (reduced.argmax(1) == labels).sum())
print("Changed classes:", (stock.argmax(1) != reduced.argmax(1)).sum())
print("Changed logits:", np.count_nonzero(difference), "max |delta|:", difference.max())
