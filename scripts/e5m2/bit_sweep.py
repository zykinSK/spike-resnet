"""ResNet-20 ablations with fixed E5M2 operand policy. Linux, from project root."""
import csv
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import runpy
import subprocess
import numpy as np

work = Path("work/e5-bits")
sample = Path("results/resnet-1000")
out = Path("results/e5m2/bits")
modes = ["narrow", "wide", "last_round", "bias_out", "m2", "m3", "m4", "m5", "m7"]


def setup():
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((sample/"manifest.json").read_text())["sha256"]
    for p in ("work/build/weights.bin", "work/k1000/images.bin", "results/resnet-1000/sample.csv"):
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == manifest[p]
    return runpy.run_path("scripts/accumulation/layer_precision.py",
                          init_globals={"USE_E5M2": True, "LIB_DIR": work})


def load(mode, engine="host"):
    return np.load(sample/"logits"/engine/(mode+".npy"))


def replay(job):
    mode, start = job
    layer = 0

    def accumulate(x, w, b, c, t, n, y):
        nonlocal layer
        if mode in ("last_round", "wide"):
            api["accumulate"](x, w, b, c, t, n, False, y)
            if mode == "last_round":
                y[:] = api["operands"](y)
        else:
            width = int(mode[1:]) if mode.startswith("m") else 0
            vary(x, w, b, c, t, n, width, mode == "bias_out", y)
        assert np.isfinite(y).all()
        layer += 1
        if layer == 20 and mode in ("wide", "narrow"):
            alt = np.empty_like(y)
            api["accumulate"](x, w, b, c, t, n, mode == "wide", alt)
            other.append(alt.T.copy())

    other = []
    logits = api["network"](images[start:start+10], True, custom_accumulate=accumulate)[0]
    assert layer == 20
    return (logits, *other)


def main():
    global api, vary, images
    api = setup()
    lib = work/"vary.so"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", "-shared", "-fPIC",
                    "src/host/e5-sweep.cpp", "-o", lib], check=True)
    vary = ct.CDLL(str(lib.resolve())).vary
    vary.argtypes = [api["array"]]*3 + [ct.c_int]*4 + [ct.c_bool, api["array"]]
    vary.restype = None
    images = np.fromfile("work/k1000/images.bin", "<f4").reshape(1000,3,32,32)
    labels = np.loadtxt(sample/"sample.csv", delimiter=",", skiprows=1, dtype=int)[:,1]
    values = {}
    with mp.get_context("fork").Pool(3) as pool:
        for mode in modes:
            batches = pool.map(replay, [(mode, i) for i in range(0,1000,10)], chunksize=1)
            for name, pieces in zip([mode, mode+"_swap_head"], zip(*batches)):
                v = values[name] = np.concatenate(pieces)
                if name in ("wide", "narrow"):
                    ref = "e5m2" if name == "wide" else "e5m2_acc"
                    for engine in ("host", "spike"):
                        assert v.tobytes() == load(ref, engine).tobytes()
                print(name, (v.argmax(1)==labels).sum(), flush=True)
    np.savez_compressed(out/"ablation.npz", **values)
    for name in ("stock", "fp8_acc", "e5m2_block8", "e5m2_group2", "e5m2_group3"):
        values[name] = load(name)
    wide = values["wide"].argmax(1)
    with (out/"ablation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode","n","correct","changed_vs_wide","broken","fixed","top_ties",
                         "correct_expected_random_ties","mean_abs_error_vs_wide"])
        for name, v in values.items():
            pred = v.argmax(1)
            ties = v == v.max(1,keepdims=True)
            sizes = ties.sum(1)
            writer.writerow([name,len(pred),(pred==labels).sum(),(pred!=wide).sum(),
                             ((pred!=labels)&(wide==labels)).sum(),((pred==labels)&(wide!=labels)).sum(),
                             (sizes>1).sum(),(ties[np.arange(len(v)),labels]/sizes).sum(),
                             np.abs(v.astype(float)-values["wide"]).mean()])


if __name__ == "__main__":
    main()
