#!/usr/bin/env python3
"""Publish a finished prefix of the native-instruction campaign with its frozen input IDs."""

import argparse
import csv
import fcntl
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from run_native import (
    BATCH, MODES, ROOT, SAMPLE, WORK, atomic_bytes, reference_path,
    summarize, validate_inputs, version,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--vlen", type=int, default=256, choices=(128, 256, 512))
    parser.add_argument("--output", type=Path, default=ROOT / "results/resnet-50-native")
    args = parser.parse_args()
    if not 1 <= args.count < 1000:
        parser.error("--count: 1–999.")
    output = args.output.resolve()
    os.chdir(ROOT)
    labels = validate_inputs()
    manifest = version(args.vlen)
    cache = WORK / sha256(manifest.encode()).hexdigest()[:16]
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (cache / "manifest.json").read_text() != manifest + "\n":
            raise RuntimeError("Эталон и контрольные точки принадлежат разным сборкам.")
        references = {m.name: np.load(reference_path(m)).astype("<f4", copy=False) for m in MODES}
        rows = summarize(MODES, cache, labels, references, args.count)
        for mode, row in zip(MODES, rows):
            if row[1] != args.count or mode.strict and row[3] != args.count:
                raise RuntimeError(f"Сверка {mode.name} не завершена: {row}")
        folder = output / "logits"
        folder.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            parts = [(cache / f"{mode.name}-{start:04d}.bin").read_bytes()
                     for start in range(0, args.count, BATCH)]
            actual = np.frombuffer(b"".join(parts), "<f4").reshape(-1, 10)[:args.count]
            if actual.shape != (args.count, 10) or not np.isfinite(actual).all():
                raise RuntimeError(f"Неполные или нечисловые логиты: {mode.name}")
            temp = folder / (mode.name + ".tmp.npy")
            np.save(temp, actual)
            temp.replace(folder / (mode.name + ".npy"))
        with SAMPLE.open() as file:
            prefix = [next(file) for _ in range(args.count + 1)]
        atomic_bytes(output / "sample.csv", "".join(prefix).encode())
        atomic_bytes(output / "manifest.json", (manifest + "\n").encode())
        atomic_bytes(output / "summary.csv", (cache / f"progress-{args.count}.csv").read_bytes())
    with (output / "sample.csv").open(newline="") as file:
        if len(list(csv.DictReader(file))) != args.count:
            raise RuntimeError("Неверное число сохранённых входов.")
    print(f"Сохранены {len(MODES)} наборов по {args.count} входов и хеши исходных данных.")


if __name__ == "__main__":
    main()
