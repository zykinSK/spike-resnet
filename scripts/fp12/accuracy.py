"""Replay the three frozen splits with packed E4M7 bias and accumulator."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, "scripts/acc-width")
from run import cl, evaluate, compile_kernels, model
from inputs import weights, work, out
from plan import DEPTHS

OUT = Path("results/fp12")
W = Path("work/fp12/study")
SPLITS = {"selection": 1000, "holdout": 3000, "confirmation": 5500}


def round_bias(v):
    step = np.exp2(np.maximum(np.frexp(v)[1].astype("f8") - 1, -6) - 7)
    a = np.rint(v / step) * step
    assert np.abs(a).max() <= 255
    return a.astype("f4")


def packed_model(d):
    wb, layers = model(d, 4)
    raw = np.fromfile(weights(d), "<f4")
    changed = total = 0
    for off, cin, cout in layers:
        start = off + cin * cout * (1 if cout == 10 else 9)
        bias = slice(start, start + cout)
        rounded = round_bias(wb[bias])
        changed += int((rounded != wb[bias]).sum())
        total += cout
        raw[bias] = wb[bias] = rounded
    # Matched arithmetic control for Spike, with the original FP32 multipliers.
    raw.tofile(W / f"rounded-{d}.bin")
    return (wb, layers), dict(total=total, changed=changed)


def main():
    W.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    # This gate proves RN32 followed by E4M7 is equivalent on this input domain.
    proof = subprocess.check_output(["work/fp12/exact"], text=True)
    assert "finite=247741440 via_binary32_differences=0" in proof
    print(proof, flush=True)
    for split in ("holdout", "confirmation"):
        if not (work / f"{split}.bin").exists():
            from holdout import prepare
            prepare(final=split=="confirmation")
    hashes = json.loads((out / "manifest.json").read_text())["sha256"]
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    kernels = compile_kernels(q, 4, 4, 7)
    meta = dict(device=q.device.name, driver=q.device.driver_version,
                proof=proof.splitlines(), biases={}, inputs=hashes)
    models = {}
    for d in DEPTHS:
        models[d], meta["biases"][d] = packed_model(d)
    for split, n in SPLITS.items():
        path = Path("work/k1000/images.bin") if split == "selection" else work / f"{split}.bin"
        x = np.fromfile(path, "<f4").reshape(n, 3, 32, 32)
        with np.load(out / f"{split}.npz") as base:
            arrays = {k: base[k] for k in ("labels", "indices")}
            for d in DEPTHS:
                # Replay the archived unrounded-bias path on the same GPU first.
                old = evaluate(d, 4, x[:10], kernels, q)
                assert old.tobytes() == base[f"4-4-7-{d}"][:10].tobytes()
                y = evaluate(d, 4, x, kernels, q, prepared=models[d])
                arrays[str(d)] = y
                print(split, d, int((y.argmax(1) == arrays["labels"]).sum()), n, flush=True)
        np.savez_compressed(OUT / f"{split}.npz", **arrays)
    (OUT / "accuracy.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
