"""Measure both arithmetic paths on the same recorded operands."""
from pathlib import Path
import os
import subprocess
import numpy as np

work = Path("work/fp12/study")
exe = work / "micro"
subprocess.run(["g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-iquote", "work/src/vector/softfloat",
                "tests/fp12-cost.cpp", "work/trends/vector/libsoftfloat.a", "-o", exe], check=True)
with np.load("results/spike-isa/operands.npz") as data:
    v = data["fma"].astype("<u4")
assert v.shape == (4951, 4)
os.sched_setaffinity(0, {int(os.environ.get("CPU", min(os.sched_getaffinity(0))))})
raw = subprocess.check_output([exe], input=v.tobytes())
Path("results/fp12/micro.csv").write_bytes(raw)
