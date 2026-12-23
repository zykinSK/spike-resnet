"""Measure true packed FMA shifts and suppress selected terms in a CPU replay."""
import csv
import ctypes as ct
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import runpy
import subprocess
import numpy as np

work = Path("work/fp12/alignment")
out = Path("results/fp12/alignment")
# No finite nonzero pair in the experiment can have a gap of 256.
keep = 256


def run_batch(job):
    start, cutoff, direct = job
    hist = np.zeros((2, 12, 4), dtype=np.int64)

    def layer(x, w, b, c, t, n, y):
        if direct:
            lib.measure(x, w, b, c, t, n, y, cutoff, hist)
        else:
            lib.replay(x, w, b, c, t, n, y, cutoff)
        assert np.isfinite(y).all()

    v = api["network"](images[start:start+10], True, custom_accumulate=layer)[0]
    return v, hist


def save(name, header, rows):
    with (out / name).open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def compare_widths():
    """Compare top-1 decisions and mean absolute logit errors on matched inputs."""
    rows = []
    with (np.load("results/acc-width/selection.npz") as original,
          np.load("results/acc-width/extra-fraction.npz") as extra):
        for key in ("labels", "indices"):
            np.testing.assert_array_equal(original[key], extra[key])
        labels = original["labels"]
        for depth in (20, 56, 110):
            ref = original[f"4-8-23-{depth}"].astype(float)
            base = original[f"4-4-7-{depth}"].argmax(1)
            for m in range(3, 11):
                y = (original if m <= 7 else extra)[f"4-4-{m}-{depth}"]
                pred = y.argmax(1)
                broken = int(((base == labels) & (pred != labels)).sum())
                fixed = int(((base != labels) & (pred == labels)).sum())
                n = broken + fixed
                # Exact two-sided McNemar test, descriptive (selection set).
                p = min(1., 2 * sum(math.comb(n, k) for k in range(min(broken, fixed)+1)) / 2**n)
                rows.append([depth, m, len(labels), int((pred == labels).sum()),
                             int((pred != base).sum()), broken, fixed, f"{p:.8g}",
                             f"{np.abs(y - ref).mean():.8f}"])
    save("widths.csv", ["depth", "fraction_bits", "n", "correct", "changed_vs_m7",
                        "broken_vs_m7", "fixed_vs_m7", "mcnemar_p", "mae_vs_fp32_acc"], rows)


def main():
    global images, api, lib
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    compare_widths()
    hashes = json.loads(Path("results/acc-width/manifest.json").read_text())["sha256"]
    for f in ("work/build/weights.bin", "work/k1000/images.bin"):
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == hashes[f]
    images = np.fromfile("work/k1000/images.bin", "<f4").reshape(1000, 3, 32, 32)
    api = runpy.run_path("scripts/accumulation/layer_precision.py", init_globals={"LIB_DIR": work})
    so = work / "alignment.so"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", "-fopenmp-simd",
                    "-ffp-contract=off", "-fno-trapping-math", "-fno-math-errno",
                    "-fPIC", "-shared", "src/host/fp12-alignment.cpp",
                    "-o", so], check=True)
    lib = ct.CDLL(str(so.resolve()))
    args = [api["array"]]*3 + [ct.c_int]*3 + [api["array"], ct.c_int]
    lib.replay.argtypes = args
    lib.measure.argtypes = args + [np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")]
    lib.replay.restype = lib.measure.restype = None
    with np.load("results/fp12/selection.npz") as data:
        ref, labels, indices = data["20"], data["labels"], data["indices"]
    sample = np.loadtxt("results/resnet-1000/sample.csv", delimiter=",", skiprows=1, dtype=int)
    np.testing.assert_array_equal(sample, np.column_stack((indices, labels)))
    assert np.all(np.bincount(labels[:20]) == 2)
    base = ref.argmax(1)
    results, predictions = [], {}
    with mp.get_context("fork").Pool(4) as pool:
        for cutoff in (keep, 5, 8):
            direct = pool.map(run_batch, [(i, cutoff, True) for i in (0, 10)])
            check = np.concatenate([r[0] for r in direct])
            if cutoff == keep:
                assert check.tobytes() == ref[:20].tobytes()
                hist = sum(r[1] for r in direct)
                gaps = ["<0", *range(10), ">=10"]
                save("gaps.csv", ["term", "gap", "pairs", "unchanged", "abs_product_units",
                                  "unchanged_abs_product_units"],
                     ([term, gap, *row] for term, buckets in zip(["later", "first"], hist)
                      for gap, row in zip(gaps, buckets)))
            print("Packed check complete", cutoff, flush=True)
            batches = pool.map(run_batch, [(i, cutoff, False) for i in range(0, 1000, 10)], chunksize=1)
            y = np.concatenate([r[0] for r in batches])
            assert y[:20].tobytes() == check.tobytes()
            if cutoff == keep:
                assert y.tobytes() == ref.tobytes()
            pred = y.argmax(1)
            name = "normal" if cutoff == keep else f"drop_ge_{cutoff}"
            predictions[name] = pred
            results.append([name, len(pred), sum(pred == labels), sum(pred != base),
                            sum((base == labels) & (pred != labels)),
                            sum((base != labels) & (pred == labels))])
            print(results[-1], flush=True)
    save("accuracy.csv", ["mode", "n", "correct", "changed", "broken", "fixed"], results)
    save("predictions.csv", ["index", "label", *predictions], zip(indices, labels, *predictions.values()))


if __name__ == "__main__":
    main()
