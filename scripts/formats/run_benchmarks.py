"""Collect deterministic predictions separately from serial timing runs."""
import argparse
import csv
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
build, results = root / "work/build", root / "results/formats"
results.mkdir(exist_ok=True)
modes = ["stock", "fp32", "bf16", "fp8", "fp8_acc"]
parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=30)
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--reuse", nargs="+", choices=modes, default=[],
                    help="load verified predictions from the same ELF and sample for these modes")
args = parser.parse_args()
os.environ["PATH"] = f"{root}/work/tools/usr/bin:{os.environ['PATH']}"
ref = np.load(build / "reference.npz")
if not 1 <= args.count <= len(ref["labels"]): parser.error("invalid count")

def run(mode, guest, *guest_args):
    exe = build / ("spike-stock" if mode == "stock" else "spike-approx")
    command = [exe, "-m32", "--isa=rv64gc", build / (guest + ".elf"), *map(str, guest_args)]
    start = time.perf_counter()
    data = subprocess.check_output(command, env={**os.environ, "SPIKE_APPROX_FMA": mode})
    return np.frombuffer(data, dtype="<f4"), time.perf_counter() - start

def predict(mode):
    if mode in args.reuse:
        cached = np.load(results / f"{mode}-logits.npy")
        if cached.shape != (args.count, 10) or cached.dtype != np.dtype("<f4"):
            raise ValueError(f"Incompatible saved predictions for {mode}")
        return cached
    logits, _ = run(mode, "network", args.count)
    logits = logits.reshape(args.count, 10)
    np.save(results / f"{mode}-logits.npy", logits)
    print(f"Predictions ready: {mode}", flush=True)
    return logits

with ThreadPoolExecutor(args.workers) as pool:
    predictions = dict(zip(modes, pool.map(predict, modes)))
baseline = predictions["stock"]
np.testing.assert_array_equal(baseline.view("u4"), predictions["fp32"].view("u4"))
np.testing.assert_allclose(baseline, ref["logits"][:args.count], atol=2e-4, rtol=1e-4)
for mode in modes:
    assert np.isfinite(predictions[mode]).all()

with (results / "predictions.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["cifar_index","label","pytorch",*modes])
    for i in range(args.count):
        writer.writerow([ref["indices"][i], ref["labels"][i],ref["logits"][i].argmax(),
                         *[predictions[m][i].argmax() for m in modes]])

# One identical image per process. Alternate mode order, and run only one at a time.
rng = random.Random(2026)
with (results / "timing.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["repetition","mode","seconds_one_image"])
    for rep in range(args.repeats + 1):
        order = modes.copy()
        rng.shuffle(order)
        for mode in order:
            logits, elapsed = run(mode, "network", 1)
            np.testing.assert_array_equal(logits.view("u4"), predictions[mode][0].view("u4"))
            if rep: writer.writerow([rep, mode, elapsed])
            f.flush()
        print(f"Timing round {rep} finished", flush=True)
