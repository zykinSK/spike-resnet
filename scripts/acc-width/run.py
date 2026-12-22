"""Reproduce the accumulator comparison from the project root using OpenCL."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import ml_dtypes as ml

from inputs import work, out, sample, weights, saved
from plan import GRID, BASE, DEPTHS, code, finalists

sys.path.insert(0, str(work / "packages"))
import pyopencl as cl


def model(d, f):
    wb = np.fromfile(weights(d), "<f4")
    layers = []
    off = 0
    cin = 3
    for cout in [16] + [c for c in (16, 32, 64) for _ in range((d - 2) // 3)] + [10]:
        k = cin * (9 if cout != 10 else 1)
        if f:
            dtype = ml.float8_e4m3fn if f == 4 else ml.float8_e5m2
            wb[off : off + k * cout] = wb[off : off + k * cout].astype(dtype).astype("f4")
        layers.append((off, cin, cout))
        off += cout * (k + 1)
        cin = cout
    assert off == len(wb) and len(layers) == d and np.isfinite(wb).all()
    return wb, layers


def evaluate(d, f, images, kernels, queue, batch=50, *, prepared=None):
    patches, reduce, activate, head = kernels
    buf = lambda size: cl.Buffer(queue.context, cl.mem_flags.READ_WRITE, size)
    wb, layers = model(d, f) if prepared is None else prepared
    params = buf(wb.nbytes)
    cl.enqueue_copy(queue, params, wb)
    x, mid, y = [buf(batch * 16 * 1024 * 4) for _ in range(3)]
    p = buf(batch * 16 * 1024 * 9 * 4)
    bad = buf(4)
    flags = np.zeros(1, "i4")
    cl.enqueue_copy(queue, bad, flags)
    logits = np.empty((len(images), 10), "f4")
    for start in range(0, len(images), batch):
        data = np.ascontiguousarray(images[start : start + batch].transpose(1, 0, 2, 3))
        n = data.shape[1]
        assert n % 2 == 0
        cl.enqueue_copy(queue, x, data)
        side = 32
        for i, (off, cin, cout) in enumerate(layers[:-1]):
            stride = 2 if i and cout != cin else 1
            dst = side // stride
            sites = n * dst * dst
            src = x if i == 0 or i % 2 else mid
            target = mid if i % 2 else y
            patches(
                queue, (sites, cin), None, src, p, np.int32(side), np.int32(sites), np.int32(stride)
            )
            reduce(
                queue,
                (sites // 4, cout // 4),
                (32, 4),
                p,
                params,
                target,
                np.int32(off),
                np.int32(cout),
                np.int32(cin * 9),
                np.int32(sites),
                bad,
            )
            mode = 0 if i == 0 or i % 2 else skip
            activate(
                queue,
                (sites * cout,),
                None,
                target,
                x,
                np.int32(mode),
                np.int32(dst),
                np.int32(n),
                np.int32(cout),
            )
            if i % 2:
                skip = stride
            else:
                x, y = y, x
            side = dst
        head(queue, (n, 10), None, x, params, y, np.int32(layers[-1][0]), np.int32(n))
        cl.enqueue_copy(queue, logits[start : start + n], y)
    cl.enqueue_copy(queue, flags, bad)
    assert not flags[0] and np.isfinite(logits).all()
    return logits


def compile_kernels(q, f, e, m):
    src = Path("src/host/acc-width.cl").read_text()
    program = cl.Program(q.context, src).build(options=[f"-DF={f}", f"-DE={e}", f"-DM={m}"])
    return [cl.Kernel(program, name) for name in ("patches", "reduce", "activate", "head")]


def run_set(q, split, specs):
    path = sample / "sample.csv" if split == "selection" else out / f"{split}.csv"
    inputs = Path("work/k1000/images.bin") if split == "selection" else work / f"{split}.bin"
    ids, labels = np.loadtxt(path, delimiter=",", dtype=int, skiprows=1).T
    images = np.fromfile(inputs, "<f4").reshape(len(ids), 3, 32, 32)
    assert len(ids) == {"selection": 1000, "holdout": 3000, "confirmation": 5500}[split]
    arrays = {"indices": ids, "labels": labels}
    loss = {}
    for spec in specs:
        f, e, m = spec
        ref = {0: "stock", 4: "fp8", 5: "e5m2"}[f]
        kernels = None
        differences = []
        for d in DEPTHS:
            key = f"{code(spec)}-{d}"
            cache = work / (key + ".npy")
            t = time.monotonic()
            if kernels is None:
                kernels = compile_kernels(q, f, e, m)
            v = evaluate(d, f, images, kernels, q)
            if split == "selection":
                np.save(cache, v)
            assert v.shape == (len(ids), 10) and v.dtype == np.float32 and np.isfinite(v).all()
            if split == "selection" and (m == 23 or (f, e, m) == (5, 5, 2)):
                expected = saved(d, ref if m == 23 else "e5m2_acc")
                assert v.tobytes() == expected.tobytes(), key
            arrays[key] = v
            correct = int((v.argmax(1) == labels).sum())
            base = arrays[f"{code(BASE)}-{d}"]
            differences.append(int((base.argmax(1) == labels).sum()) - correct)
            print(split, key, correct, round(time.monotonic() - t, 2), flush=True)
        loss[spec] = max(differences)
    np.savez_compressed(out / f"{split}.npz", **arrays)
    return loss


def main():
    from holdout import prepare

    prepare()
    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)
    print(q.device.name, flush=True)
    # Check earlier CPU/Spike anchors and select before scoring any new image.
    loss = run_set(q, "selection", GRID)
    test = finalists(loss)
    print("Locked holdout:", test, flush=True)
    run_set(q, "holdout", test)
    info = {
        "device": q.device.name,
        "driver": q.device.driver_version,
        "numpy": np.__version__,
        "pyopencl": cl.VERSION_TEXT,
        "ml_dtypes": ml.__version__,
        "holdout_seed": 20261220,
        "selection": GRID,
        "holdout": test,
        "sha256": {},
    }
    for path in [
        Path("src/host/acc-width.cl"),
        *map(weights, DEPTHS),
        Path("work/k1000/images.bin"),
        work / "holdout.bin",
        sample / "sample.csv",
        out / "holdout.csv",
        out / "selection.npz",
        out / "holdout.npz",
    ]:
        info["sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
