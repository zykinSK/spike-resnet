"""Check FP8 rounding after each FMA on the exactly predictable sum of 32 ones."""
import csv
import os
import subprocess
import struct
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / "work/build"
subprocess.run([root / "scripts/build/build-guest.sh", "sum-ones"], check=True)
env = dict(os.environ, PATH=f"{root}/work/tools/usr/bin:{os.environ['PATH']}")
modes = ("stock", "fp8", "fp8_acc")
columns = {}
for mode in modes:
    simulator = build / ("spike-stock" if mode == "stock" else "spike-approx")
    raw = subprocess.check_output([simulator, "--isa=rv64gc", "-m32", build / "sum-ones.elf"],
                                  env=dict(env, SPIKE_APPROX_FMA=mode))
    values = struct.unpack("<32f", raw)
    # E4M3FN represents 16 and 18. The midpoint 17 rounds to the even significand at 16.
    expected = tuple(min(i, 16) if mode == "fp8_acc" else i for i in range(1, 33))
    if values != expected:
        raise AssertionError(f"{mode}: expected {expected}, got {values}")
    columns[mode] = values
out = root / "results/history/fp8-accumulator"
out.mkdir(exist_ok=True)
with (out / "sum-ones.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", *modes])
    writer.writerows(zip(range(1, 33), *(columns[mode] for mode in modes)))
print("All 32 partial sums match in each of the three modes.")
