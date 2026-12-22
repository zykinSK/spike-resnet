"""Sample FP32 and xfp12 network arithmetic at corresponding positions on image 0."""
import os,subprocess
from pathlib import Path
import numpy as np
W=Path("work/fp12/vs-fp32")
W.mkdir(parents=True,exist_ok=True)
out=Path("results/fp12/vs-fp32")
out.mkdir(parents=True,exist_ok=True)
net=Path("src/guest/network.c").read_text().split("#ifdef RANGE_INPUT")[0]
for item in ['#include "output.h"','#include "dataset.h"','#include "fp12-network.h"',
             "extern const float weights[];","extern const float images[];"]:
    assert net.count(item)==1
    net=net.replace(item,"")
assert net.count("return a*b+sum;")==1
(W/"sample-network.inc").write_text(net.replace("return a*b+sum;","return trace32(a,b,sum);"))
exe=W/"arith"
subprocess.run(["g++","-std=c++20","-O3","-Wall","-Wextra","-iquote","work/src/vector/softfloat",
                "-iquote",W,"tests/fp32-vs-fp12.cpp","work/k1000/blobs.S","work/trends/vector/libsoftfloat.a",
                "-Wl,-z,noexecstack","-o",exe],check=True)
os.sched_setaffinity(0,{int(os.environ.get("CPU",min(os.sched_getaffinity(0))))})
p=subprocess.run([exe],capture_output=True)
if p.returncode: raise RuntimeError(p.stderr)
with np.load("results/acc-width/selection.npz") as a, np.load("results/fp12/selection.npz") as b:
    assert p.stderr==a["0-8-23-20"][0].tobytes()+b["20"][0].tobytes()
(out/"arithmetic.csv").write_bytes(p.stdout)
