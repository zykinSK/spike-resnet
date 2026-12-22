"""Build the packed xfp12 extension, check its ISA and run one ResNet-20 image."""
import argparse
from pathlib import Path
import runpy
import subprocess
import sys

import ml_dtypes as ml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from spike_extension import build_extension, build_guest, spike_command

W = Path("work/fp12")
SO = W / "xfp12.so"


def spike(elf):
    return spike_command(SO, "xfp12", "rv64gc", elf, W / "run.dtb")


def grid():
    i = np.arange(1921)
    # Include 256 as the virtual endpoint for rounding to infinity.
    return np.ldexp((i % 128 + (i >= 128) * 128).astype("f8"), np.maximum(1, i >> 7) - 14)


def encode(x):
    g = grid()
    mid = (g[1:] + g[:-1]) / 2
    # Odd lower codes round up on equality.
    mid[1::2] = np.nextafter(mid[1::2], -np.inf)
    code = np.searchsorted(mid, np.abs(x)) | (np.signbit(x).astype("i4") << 11)
    return np.where(np.isnan(x), 0x7c0, code)


def vectors():
    g = grid()
    t = np.arange(65536, dtype="u4")
    rng = np.random.default_rng(42)
    a, b = t >> 8, t & 255
    c = rng.integers(0, 4096, len(t), dtype="u4")
    c[:4096] = t[:4096]
    lut = np.arange(256, dtype="u1").view(ml.float8_e4m3fn).astype("f8")
    # Exercise binary32 values on and immediately around every midpoint.
    mid = np.r_[(g[1:] + g[:-1]) / 2, (lut[1:127] + lut[:126]) / 2, 464].astype("f4")
    edge = np.r_[mid, np.nextafter(mid, np.float32(0)), np.nextafter(mid, np.float32(np.inf)),
                 np.float32(0), np.float32(np.inf), np.float32(np.nan)].astype("f4")
    f = rng.integers(0, 2**32, len(t), dtype="u4").view("f4")
    f[:2*len(edge)] = np.r_[edge, -edge]
    table = np.r_[g[:-1], np.inf, np.full(127, np.nan)]
    acc = np.r_[table, -table][c]
    # Products and sums are exact in binary64 for these input formats.
    with np.errstate(invalid="ignore", over="ignore"):
        result = encode(lut[a] * lut[b] + acc)
        unpacked = acc.astype("<f4").view("<u4")
        unpacked[np.isnan(acc)] = 0x7fc00000
        packed = f.astype(ml.float8_e4m3fn).view("u1")
        ref = np.column_stack((result, encode(f), unpacked, packed))
    inputs = np.column_stack((a, b, c, f.view("u4"))).astype("<u4")
    # 2^-9 * 2^-5 + 2^-13 is exactly halfway between codes 1 and 2.
    # Rounding the product on its own would give zero and leave code 1.
    return np.vstack((np.array([1, 16, 1, 0], dtype="<u4"), inputs)), np.vstack(([2, 0, 0x39000000, 0], ref))


def check_isa():
    inputs, ref = vectors()
    inputs.tofile(W / "vectors.bin")
    blob = W / "vectors.S"
    blob.write_text('.section .rodata\n.balign 16\n.global vectors\nvectors:\n.incbin "work/fp12/vectors.bin"\n')
    for count in (1, len(inputs)):
        elf = W / f"probe-{count}.elf"
        build_guest(elf, ["tests/fp12-guest.c", blob], [f"-DCOUNT={count}"])
        trace = W / "trace.log"
        log = ["-l", f"--log={trace}"] if count == 1 else []
        raw = subprocess.check_output([*spike(elf), *log, elf], timeout=120)
        actual = np.frombuffer(raw, "<u8")
        np.testing.assert_equal(actual[-1], 0x69)
        np.testing.assert_array_equal(actual[:-1].reshape(-1, 4), ref[:count])
        if count == 1:
            line = next(s for s in trace.read_text().splitlines() if "fmacc.e4m3.e4m7.p " in s)
            print(line)
    print(f"Spike: {ref.size} instruction results matched, fcsr unchanged")


def network():
    # Independent reference, using ml_dtypes for FP8 and binary64 for exact sums.
    api = runpy.run_path("scripts/accumulation/layer_precision.py", init_globals={"LIB_DIR": W})

    def round12(x):
        step = np.exp2(np.maximum(np.frexp(x)[1] - 1, -6).astype("f8") - 7)
        y = np.rint(x / step) * step
        return np.where(np.abs(y) > 255, np.copysign(np.inf, y), y)

    def reduce(x, w, bias, channels, terms, sites, out):
        weights = w.reshape(channels, terms).astype("f8")
        total = round12(bias[:, None])
        for k in range(terms):
            total = round12(weights[:, k, None] * x[k] + total)
        out[:] = total

    elf = W / "network.elf"
    build_guest(elf, ["src/guest/network.c", "work/build/blobs.S"],
                ["-DNATIVE_FP8", "-DPACKED_E4M7"])
    data = subprocess.check_output([*spike(elf), elf, "1"], timeout=180)
    actual = np.frombuffer(data, "<f4")
    ref = api["network"](api["images"][:1], True, custom_accumulate=reduce)[0][0]
    np.testing.assert_array_equal(actual.view("u4"), ref.view("u4"))
    print(f"ResNet-20, CIFAR-10 #{api['indices'][0]}: {actual}")
    print(f"Class {actual.argmax()}, label {api['labels'][0]}, 10/10 logits matched bitwise")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    build_extension(SO, "src/spike/fp12-extension.cc")
    check_isa()
    if args.network:
        network()
