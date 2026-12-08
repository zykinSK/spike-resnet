#!/usr/bin/env python3
"""Validate packed MXFP4 execution in Spike on the original ResNet-20 sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from mxfp4_codec import bf16, pack, unpack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from spike_extension import ROOT, SPIKE, build_extension, build_guest, spike_command


MODES = ("bf_bf", "mx_bf", "bf_mx", "mx_mx", "first_last", "budget")
RESULTS = Path("results/mxfp4")
ISA = "rv64gc_zfbfmin"


def verify(command, test):
    a = np.array([0, -0.0, .25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75,
                  2.5, -2.5, 3.5, -3.5, 5, -5, 6, -6, .5, -.5, 1, -1,
                  1.5, -1.5, 2, -2, 3, -3, 4, -4, 6, -6], dtype="f4")[None, :]
    b = a[:, ::-1] / 8
    a_mx, b_mx = pack(a), pack(b)
    raw = subprocess.check_output([*command, test], timeout=30)
    assert len(raw) == 34 + 28 * 4
    assert raw[:34] == a_mx.tobytes() + b_mx.tobytes()
    expected = []
    for fmt in range(4):
        x = bf16(a) if fmt & 2 else unpack(a_mx, 32)
        w = bf16(b) if fmt & 1 else unpack(b_mx, 32)
        # All values in this fixture are small dyadics, exact in FP32.
        for count in (1, 15, 16, 17, 31, 32):
            expected.append(-0.125 + np.dot(x[0, :count], w[0, :count]))
    words = np.frombuffer(raw, "<u4", offset=34)
    np.testing.assert_array_equal(words[:24], np.array(expected, dtype="<f4").view("<u4"))
    np.testing.assert_array_equal(words[24:], [0x4b800000, 0x00200000, 0x7fc00000, 0])
    print("Проверены коды и масштабы MXFP4, смешанные форматы, хвосты и порядок FP32-суммы.",
          flush=True)


def prepare_weights(temp):
    with (RESULTS / "layers.csv").open(newline="") as file:
        layers = list(csv.DictReader(file))
    names = [row["layer"] for row in layers]
    chosen = set(json.loads((RESULTS / "policy.json").read_text())["selected"])
    if len(names) != 20 or not chosen <= set(names):
        raise SystemExit("Параметры слоёв MXFP4 не соответствуют ResNet-20.")
    flat = np.fromfile("work/build/weights.bin", "<f4")
    bias_rows, encoded = [], []
    offset = 0
    for row in layers:
        count, outputs = int(row["weights"]), int(row["bias_values"])
        weights = flat[offset:offset + count].reshape(outputs, -1)
        offset += count
        bias_rows.append(flat[offset:offset + outputs])
        offset += outputs
        encoded.append((pack(weights).tobytes(), (bf16(weights).view("<u4") >> 16).astype("<u2").tobytes()))
    if offset != flat.size:
        raise SystemExit("Сохранённые размеры слоёв не совпали с объёмом весов.")
    biases = temp / "biases.bin"
    np.concatenate(bias_rows).tofile(biases)
    return names, chosen, encoded, biases


def mode_assets(mode, temp, names, chosen, encoded, biases, images="work/build/images.bin"):
    selected = {
        "bf_bf": set(names), "bf_mx": set(names),
        "first_last": {names[0], names[-1]}, "budget": chosen,
    }.get(mode, set())
    mask = sum(1 << i for i, name in enumerate(names) if name in selected)
    weights = temp / f"{mode}.bin"
    weights.write_bytes(b"".join(payload[int(name in selected)] for name, payload in zip(names, encoded)))
    assembly = temp / f"{mode}.S"
    assets = {"packed_weights": weights, "layer_biases": biases, "images": images}
    assembly.write_text("".join(f'.section .rodata\n.balign 64\n.global {symbol}\n'
                                f'{symbol}:\n.incbin "{path}"\n' for symbol, path in assets.items()))
    return assembly, mask


def run_case(guest, command, mode, count, reference, labels, output):
    start = perf_counter()
    raw = subprocess.check_output([*command, guest, str(count)], timeout=180 * count)
    elapsed = perf_counter() - start
    actual = np.frombuffer(raw, "<f4").reshape(count, 10)
    matches = np.count_nonzero(actual.view("<u4") == reference.view("<u4"))
    if matches != actual.size:
        raise SystemExit(f"{mode}: побитово совпали только {matches}/{actual.size} логитов.")
    correct = np.count_nonzero(actual.argmax(1) == labels)
    np.save(output / f"{mode}.npy", actual)
    print(f"{mode}: {matches}/{actual.size} логитов побитово, {correct}/{count} верных, {elapsed:.1f} с.",
          flush=True)
    return (mode, count, matches, correct, elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "work/mxfp4-native")
    args = parser.parse_args()
    if not 1 <= args.count <= 30 or args.workers < 1:
        parser.error("--count должен быть в диапазоне 1–30, --workers должен быть положительным.")
    output = args.output.resolve()
    os.chdir(ROOT)
    if not (SPIKE.is_file() and Path("work/build/weights.bin").is_file()
            and Path("work/build/images.bin").is_file()):
        raise SystemExit("Требуются данные make setup и сборка scripts/vectorization/build-vector.sh.")
    output.mkdir(parents=True, exist_ok=True)
    with Path("results/formats/predictions.csv").open(newline="") as file:
        baseline_ids = [int(row["cifar_index"]) for row in csv.DictReader(file)][:args.count]
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        library, test = temp / "libxmxfp4.so", temp / "test.elf"
        build_extension(library, "src/spike/mxfp4-extension.cc")
        build_guest(test, ["tests/mxfp4-native-guest.c"])
        command = spike_command(library, "xmxfp4", ISA, test, temp / "spike.dtb")
        verify(command, test)
        assets = prepare_weights(temp)
        jobs = []
        with np.load(RESULTS / "selection-logits.npz") as saved:
            np.testing.assert_array_equal(saved["indices"][:args.count], baseline_ids)
            for mode in dict.fromkeys(args.mode or MODES):
                guest = temp / f"{mode}.elf"
                assembly, mask = mode_assets(mode, temp, *assets)
                bf_activations = int(mode not in ("bf_mx", "mx_mx"))
                build_guest(guest, ["src/guest/network.c", assembly],
                            ["-DNATIVE_MXFP4", f"-DMX_BF16_WEIGHTS={mask}u",
                             f"-DMX_BF16_ACTIVATIONS={bf_activations}"])
                jobs.append((guest, command, mode, args.count, saved[mode][:args.count],
                             saved["labels"][:args.count], output))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_case, *job) for job in jobs]
            rows = [future.result() for future in futures]
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "images", "bitwise_logits", "correct", "seconds"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
