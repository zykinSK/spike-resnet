import csv
import ctypes
import os
import subprocess
from pathlib import Path

import ml_dtypes as ml
import numpy as np

root = Path(__file__).resolve().parents[1]
build = root / "work/build"
out = root / "results/formats"
out.mkdir(exist_ok=True)
shared = build / "rounding.so"
subprocess.run(["g++", "-std=c++11", "-O2", "-shared", "-fPIC",
                root / "tests/rounding.cpp", "-o", shared], check=True)
convert = ctypes.CDLL(str(shared)).convert
convert.argtypes = [np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS"),
                    ctypes.c_size_t, ctypes.c_bool]
convert.restype = None
rng = np.random.default_rng(2026)
# Every BF16 midpoint and its neighbors; these include the FP8 midpoints.
upper = np.arange(65536, dtype="u4") << 16
mid = upper | 0x8000
fp8_codes = np.arange(256, dtype="u1").view(ml.float8_e4m3fn).astype("f4")
finite = np.unique(fp8_codes[np.isfinite(fp8_codes)])
halves = ((finite[1:] + finite[:-1]) * .5).view("u4")
halves = np.append(halves, np.array([464., -464.], dtype="f4").view("u4"))
cases = np.unique(np.concatenate([upper, mid-1, mid, mid+1, halves-1, halves,
                                  halves+1, rng.integers(0, 2**32, 100000, dtype="u4")]))
for fmt in (ml.bfloat16, ml.float8_e4m3fn):
    got = cases.copy()
    convert(got, len(got), fmt == ml.float8_e4m3fn)
    with np.errstate(all="ignore"):
        ref = cases.view("f4").astype(fmt).astype("f4")
    np.testing.assert_equal(np.isnan(got.view("f4")), np.isnan(ref))
    mask = ~np.isnan(ref)
    np.testing.assert_array_equal(got[mask], ref.view("u4")[mask])
    print(f"{fmt.__name__}: {len(cases)} FP32 inputs passed")

os.environ["PATH"] = f"{root}/work/tools/usr/bin:{os.environ['PATH']}"
i = np.arange(2048)
a = (((i*31)%97-48) / 64).astype("f4")
b = (((i*17)%53-26) / 32).astype("f4")
a[0], b[0] = 1.00390625, 1.
lengths = [1,16,128,2048]
with (out/"dot.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["mode", *lengths])
    for mode in ("stock", "fp32", "bf16", "fp8", "fp8_acc"):
        fmt = {"bf16": ml.bfloat16, "fp8": ml.float8_e4m3fn, "fp8_acc": ml.float8_e4m3fn}.get(mode, np.float32)
        x, y = a.astype(fmt).astype("f4"), b.astype(fmt).astype("f4")
        total = np.float32(0)
        expected = []
        for n, (left,right) in enumerate(zip(x,y), 1):
            # Exact for this bounded dyadic test data before conversion to FP32.
            total = np.float32(float(left)*float(right) + float(total))
            if mode == "fp8_acc": total = np.float32(fmt(total))
            if n in lengths: expected.append(total)
        exe = build / ("spike-stock" if mode == "stock" else "spike-approx")
        data = subprocess.check_output([exe, "--isa=rv64gc", "-m32", build/"dot.elf"],
                                       env={**os.environ, "SPIKE_APPROX_FMA":mode})
        got = np.frombuffer(data, "<f4")
        np.testing.assert_array_equal(got, expected)
        writer.writerow([mode, *got])
        print(mode, got)
