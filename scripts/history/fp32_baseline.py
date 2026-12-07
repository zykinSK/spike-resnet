"""Validate the saved stock-Spike predictions and time the same ELF without tracing."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

root = Path(__file__).resolve().parents[2]
build = root / "work/build"
results = root / "results/history/fp32-baseline"
results.mkdir(exist_ok=True)
spike, guest = build / "spike-stock", build / "network.elf"
reference = np.load(build / "reference.npz")
logits = np.load(root / "results/formats/stock-logits.npy")
assert logits.shape == (30, 10)
expected = reference["logits"][:len(logits)]
np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=2e-4)
labels = reference["labels"][:len(logits)]
np.testing.assert_array_equal(np.bincount(labels), np.full(10, 3))
with (results / "predictions.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["test_index", "label", "spike_class", "pytorch_class", "max_abs_logit_error"])
    writer.writerows(zip(reference["indices"], labels, logits.argmax(1), expected.argmax(1),
                         np.abs(logits - expected).max(1)))
print("correct:", (logits.argmax(1) == labels).sum(), "agreement:",
      (logits.argmax(1) == expected.argmax(1)).sum(), "max error:", np.abs(logits - expected).max(), flush=True)
env = {**os.environ, "PATH": f"{root}/work/tools/usr/bin:{os.environ['PATH']}"}
with (results / "timing.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["images", "run", "elapsed_seconds", "guest_sha256"])
    digest = hashlib.sha256(guest.read_bytes()).hexdigest()
    for count, run in [(1,"warmup"), (1,"1"), (1,"2"), (1,"3"), (3,"1")]:
        start = time.perf_counter()
        data = subprocess.check_output([spike, "--isa=rv64gc", "-m32", guest, str(count)], env=env)
        elapsed = time.perf_counter() - start
        output = np.frombuffer(data, dtype="<u4").reshape(count, 10)
        np.testing.assert_array_equal(output, logits[:count].view("<u4"))
        writer.writerow([count, run, f"{elapsed:.6f}", digest])
        f.flush()
        print(count, run, f"{elapsed:.3f} s", flush=True)
