"""Measure thread CPU time for the decoder, conversions, rounding and handlers."""
import os, subprocess
import numpy as np
from network import W, OUT, command, dump_csv
from check_isa import vectors
import ml_dtypes as ml


def measure():
    cpu = int(os.environ.get("CPU", min(os.sched_getaffinity(0))))
    os.sched_setaffinity(0, {cpu})
    with np.load(OUT / "operands.npz") as data:
        sample, raw = data["fma"], data["pack"]
    # FP8 products have <=8 significant bits. Use libc fmaf to avoid double rounding.
    import ctypes

    fma = ctypes.CDLL("libm.so.6").fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    lut = np.arange(256, dtype="u1").view(ml.float8_e4m3fn).astype("f4")
    pre = np.array(
        [
            fma(lut[a], lut[b], c)
            for a, b, c in zip(sample[:, 1], sample[:, 2], sample[:, 3].copy().view("f4"))
        ],
        dtype="<f4",
    )
    assert np.isfinite(pre).all()
    root = W / "cost"
    np.c_[sample, pre.view("u4")].astype("<u4").tofile(root / "fma.bin")
    raw.tofile(root / "pack.bin")
    cmd = command("e4m7")
    cmd[0] = root / "spike"
    result = subprocess.run([*cmd, W / "probe-2.elf"], capture_output=True, timeout=240, check=True)
    (root / "bench.log").write_bytes(result.stderr)
    _, ref = vectors()
    assert result.stdout == ref[:2].astype("<u8").tobytes() + (105).to_bytes(8, "little")
    rows = []
    for line in result.stderr.decode().splitlines():
        if line.startswith("bench,"):
            _, r, stage, mode, calls, ns, checksum = line.split(",")
            rows.append(
                dict(
                    round=int(r),
                    stage=stage,
                    mode=mode,
                    cpu=cpu,
                    calls=int(calls),
                    thread_ns=int(ns),
                    checksum=checksum if stage != "decode" else "",
                )
            )
    assert len(rows) == 198, len(rows)
    dump_csv(OUT / "micro.csv", rows)
    print("Microbenchmarks:", len(rows))


if __name__ == "__main__":
    measure()
