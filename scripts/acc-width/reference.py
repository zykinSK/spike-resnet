"""Small independent CPU replay of the selection and validation splits."""
import ctypes as ct
from pathlib import Path
import runpy
import subprocess
import numpy as np
from plan import GRID, DEPTHS, code

work = Path("work/acc-width")
out = Path("results/acc-width")


def replay():
    work.mkdir(parents=True, exist_ok=True)
    lib = work / "oracle.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-march=native",
            "-O3",
            "-fPIC",
            "-shared",
            "tests/acc-width.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    oracle = ct.CDLL(str(lib.resolve())).accumulate_grid
    api = {
        f: runpy.run_path(
            "scripts/accumulation/layer_precision.py",
            init_globals={"USE_E5M2": f == 5, "LIB_DIR": work},
        )
        for f in (4, 5)
    }
    a = api[4]["array"]
    oracle.argtypes = [a] * 3 + [ct.c_int] * 5 + [a]
    oracle.restype = None
    selection = np.fromfile("work/k1000/images.bin", "<f4").reshape(-1, 3, 32, 32)
    holdout = np.fromfile(work / "holdout.bin", "<f4").reshape(-1, 3, 32, 32)
    batch = np.stack([selection[0], holdout[0]])
    results = {}

    class Identity:
        def prepare(self, i, w, x):
            return w, x

    for d in DEPTHS:
        params = np.fromfile(
            "work/build/weights.bin" if d == 20 else f"work/depth/{d}/weights.bin", "<f4"
        )
        for spec in GRID:
            f, e, m = spec

            def accumulate(x, w, b, c, t, n, y):
                oracle(x, w, b, c, t, n, e, m, y)

            v = api[f or 4]["network"](
                batch,
                True,
                blocks_per_stage=(d - 2) // 6,
                parameters=params,
                custom_accumulate=accumulate,
                formats=Identity() if not f else None,
            )[0]
            key = f"{code(spec)}-{d}"
            results[key] = v.copy()
            print(key, flush=True)
    np.savez_compressed(out / "cpu.npz", **results)


if __name__ == "__main__":
    replay()
