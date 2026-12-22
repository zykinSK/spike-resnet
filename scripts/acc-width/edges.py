"""Check the GPU grid at all finite values and both sides of rounding ties."""
import csv
import numpy as np
import ml_dtypes as ml
from run import cl, out, compile_kernels
from plan import GRID


def check():
    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    rows = []
    for e, m in sorted({s[1:] for s in GRID if s[2] != 23}):
        # Construct adjacent positive values directly from integer fields.
        bias = (1 << (e - 1)) - 1
        idx = np.arange(((1 << e) - 1) << m)
        exponent = idx >> m
        part = idx % (1 << m)
        values = np.ldexp(
            np.where(exponent, part + (1 << m), part).astype("f8"),
            np.maximum(1, exponent) - bias - m,
        )
        following = np.r_[values[1:], 2.0 ** (bias + 1)]
        mid = ((values + following) / 2).astype("f4")
        x = np.concatenate(
            [
                values.astype("f4"),
                np.nextafter(mid, np.float32(0)),
                mid,
                np.nextafter(mid, np.float32(np.inf)),
            ]
        )
        following[-1] = np.inf
        ref = np.concatenate(
            [values, values, np.where(idx % 2, following, values), following]
        ).astype("f4")
        x = np.r_[x, -x]
        ref = np.r_[ref, -ref]
        if (e, m) in [(5, 10), (8, 7), (5, 2)]:
            dtype = {(5, 10): np.float16, (8, 7): ml.bfloat16, (5, 2): ml.float8_e5m2}[e, m]
            with np.errstate(over="ignore", invalid="ignore"):
                assert ref.tobytes() == x.astype(dtype).astype("f4").tobytes()
        k = cl.Kernel(compile_kernels(q, 4, e, m)[0].program, "test_grid")
        a = cl.Buffer(q.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x)
        b = cl.Buffer(q.context, cl.mem_flags.WRITE_ONLY, x.nbytes)
        k(q, (len(x),), None, a, b)
        actual = np.empty_like(x)
        cl.enqueue_copy(q, actual, b)
        np.testing.assert_array_equal(actual.view("u4"), ref.view("u4"))
        rows.append((e, m, len(x)))
        print(e, m, len(x), flush=True)
    with (out / "boundaries.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["exponent", "fraction", "matched"])
        writer.writerows(rows)


if __name__ == "__main__":
    check()
