"""Time complete repeated-dot jobs on an idle machine, in randomized rounds."""
import csv
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
build = root / "work/build"
output = root / "results/formats"
os.environ["PATH"] = f"{root}/work/tools/usr/bin:{os.environ['PATH']}"
with (output / "dot.csv").open() as f:
    expected = {r["mode"]: np.float32(r["2048"]) for r in csv.DictReader(f)}
rng = random.Random(2026)
with (output / "dot-timing.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["rep","mode","seconds_1024_dots"])
    for rep in range(4):
        modes = list(expected)
        rng.shuffle(modes)
        for mode in modes:
            binary = build / ("spike-stock" if mode == "stock" else "spike-approx")
            start = time.perf_counter()
            raw = subprocess.check_output([binary,"-m32","--isa=rv64gc",build/"dot-speed.elf"],
                                         env={**os.environ,"SPIKE_APPROX_FMA":mode})
            elapsed = time.perf_counter()-start
            np.testing.assert_array_equal(np.frombuffer(raw,"<f4"), [expected[mode]])
            if rep: writer.writerow([rep,mode,elapsed])
