"""ISA regression: mixed instruction stream, independent RN32 and grid references."""
from network import W, OUT, build_guest, command, dump_csv
import ctypes
import subprocess
import numpy as np
import ml_dtypes as ml
import re

names = ("e4m7", "f16", "bf16", "f32")


def midpoints(e, m):
    bias = (1 << (e - 1)) - 1
    i = np.arange(((1 << e) - 1) << m)
    exp = i >> m
    v = np.ldexp(((i % (1 << m)) + ((exp != 0) << m)).astype("f8"), np.maximum(1, exp) - bias - m)
    mid = ((v + np.r_[v[1:], 2.0 ** (bias + 1)]) / 2).astype("f4")
    grid = np.concatenate(
        [
            v.astype("f4"),
            np.nextafter(mid, np.float32(0)),
            mid,
            np.nextafter(mid, np.float32(np.inf)),
        ]
    )
    return np.r_[grid, -grid]


def vectors():
    # Every pair of FP8 bytes, including both NaNs. Arbitrary binary32 addends.
    i = np.arange(65536, dtype="u4")
    a = i >> 8
    b = i & 255
    rng = np.random.default_rng(20261220)
    c = rng.integers(0, 1 << 32, len(i), dtype="u4")
    c[::2] = rng.uniform(-4, 4, len(i) // 2).astype("f4").view("u4")
    lib = ctypes.CDLL("libm.so.6")
    fma = lib.fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    lut = np.arange(256, dtype="u1").view(ml.float8_e4m3fn).astype("f4")
    first = np.array([fma(lut[x], lut[y], z) for x, y, z in zip(a, b, c.view("f4"))], dtype="f4")
    # Add a signed zero to each boundary. Preserve the sign even for -0 + -0.
    z = np.concatenate(
        [
            midpoints(4, 7),
            midpoints(5, 10),
            midpoints(8, 7),
            np.array([np.inf, -np.inf, np.nan], dtype="f4"),
        ]
    )
    inputs = np.vstack(
        (
            np.c_[a, b, c],
            np.c_[np.signbit(z).astype("u4") * 128, np.full(len(z), 0x38, "u4"), z.view("u4")],
        )
    ).astype("<u4")
    v = np.concatenate([first, z])
    with np.errstate(over="ignore", invalid="ignore"):
        mag = np.abs(v.astype("f8"))
        steps = np.exp2(np.maximum(np.frexp(mag)[1] - 1, -6) - 7.0)
        rounded = np.rint(mag / steps) * steps
        e4 = np.copysign(np.where(rounded > 255, np.inf, rounded), v)
        ref = np.stack(
            [e4, v.astype("f2").astype("f4"), v.astype(ml.bfloat16).astype("f4"), v], axis=1
        ).astype("<f4")
    ref.view("u4")[np.isnan(ref)] = 0x7FC00000
    return inputs, ref.view("u4")


def main(output=OUT):
    inputs, ref = vectors()
    inputs.tofile(W / "vectors.bin")
    blob = W / "vectors.S"
    blob.write_text(
        '.section .rodata\n.balign 16\n.global vectors\nvectors:\n.incbin "work/spike-isa/vectors.bin"\n'
    )
    rows = []
    for n in (2, len(inputs)):
        elf = W / f"probe-{n}.elf"
        build_guest(elf, ["tests/spike-isa-guest.c", blob], ["-DFP8_FORMAT=FP8_E4", f"-DCOUNT={n}"])
        trace = W / "isa.trace"
        log = ["-l", "--log=" + str(trace)] if n == 2 else []
        data = subprocess.check_output([*command("f32"), *log, elf], timeout=120)
        actual = np.frombuffer(data, "<u8")
        assert len(actual) == 4 * n + 1 and actual[-1] == 105
        np.testing.assert_array_equal(actual[:-1].reshape(-1, 4), ref[:n])
        if n == 2:
            lines = [line for line in trace.read_text().splitlines() if "fmacc.e4m3." in line]
            assert len(lines) == 8, lines
            for j, name in enumerate(names):
                assert all("fmacc.e4m3." + name in line for line in lines[j::4])
                raw = int(re.search(r"\(0x([a-f0-9]+)\)", lines[j])[1], 16)
                assert raw & 0xFE00707F == ((5 + j) << 25) | 0x0B
            (output / "trace.txt").write_text("\n".join(lines) + "\n")
        else:
            for j, name in enumerate(names):
                rows.append(
                    dict(
                        mode=name,
                        funct7=j + 5,
                        match=f"0x{((5+j)<<25)|11:08x}",
                        pairs=65536,
                        grid_and_special=n - 65536,
                        total=n,
                        bitwise=n,
                        fcsr_before=105,
                        fcsr_after=int(actual[-1]),
                    )
                )
    dump_csv(output / "isa.csv", rows)
    print("ISA:", len(inputs) * 4, "bitwise matches including high bits and fcsr")


if __name__ == "__main__":
    main()
