"""Replay the four FP8 operand/accumulator combinations on the same ResNet-20 sample."""
import csv
import multiprocessing as mp
import runpy

import numpy as np

from bit_sweep import load, out, sample, setup, work


def replay(start):
    batch = images[start:start + 10]
    outputs = {}
    for factors, network in networks.items():
        for accumulator, kernel in networks.items():
            def narrow(patches, weights, bias, channels, terms, sites, sums):
                kernel["accumulate"](patches, weights, bias, channels, terms, sites, True, sums)
                if not np.isfinite(sums).all():
                    raise ValueError(f"Nonfinite output: {factors}/{accumulator} at {start}")

            logits, _ = network["network"](batch, True, custom_accumulate=narrow)
            outputs[f"{factors}_{accumulator}"] = logits
    return outputs


def main():
    global images, networks
    e5 = setup()
    e4 = runpy.run_path("scripts/accumulation/layer_precision.py", init_globals={"LIB_DIR": work})
    networks = {"e4": e4, "e5": e5}
    images = np.fromfile("work/k1000/images.bin", "<f4").reshape(1000, 3, 32, 32)
    sample_rows = np.loadtxt(sample / "sample.csv", delimiter=",", skiprows=1, dtype=int)
    with mp.get_context("fork").Pool(3) as pool:
        batches = pool.map(replay, range(0, len(images), 10), chunksize=1)
    logits = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    for key, mode in (("e4_e4", "fp8_acc"), ("e5_e5", "e5m2_acc")):
        for engine in ("host", "spike"):
            np.testing.assert_array_equal(logits[key].view("u4"), load(mode, engine).view("u4"))
    predictions = {key: scores.argmax(axis=1) for key, scores in logits.items()}
    with (out / "cross.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["index", "label", *predictions])
        writer.writerows(zip(*sample_rows.T, *predictions.values(), strict=True))
    for key, classes in predictions.items():
        print(key, np.count_nonzero(classes == sample_rows[:, 1]))


if __name__ == "__main__":
    main()
