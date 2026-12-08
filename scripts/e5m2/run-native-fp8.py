#!/usr/bin/env python3
"""Verify and run the deterministic FP8 instructions on the original ResNet-20 sample."""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import ml_dtypes
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from spike_extension import ROOT, SPIKE, build_extension, build_guest, spike_command


FORMATS = {
    "e4m3fn": ("FP8_E4", ml_dtypes.float8_e4m3fn,
               "results/fp8-accumulation/selection-logits.npz"),
    "e5m2": ("FP8_E5", ml_dtypes.float8_e5m2, "results/e5m2/selection.npz"),
}
MODES = {"wide": [], "narrow": ["-DFP8_ACC"],
         **{f"block{k}": [f"-DFP8_BLOCK={k}"] for k in (4, 8, 16, 32)}}
DEFAULT_MODES = ("wide", "narrow", "block8")


def exact_narrow_fma(fraction, scale, max_finite):
    """Round exact integer sums on the grid of smallest FP8 subnormal units."""
    hidden = 1 << fraction
    grid = []
    for code in range(max_finite + 1):
        exponent, significand = divmod(code, hidden)
        grid.append((hidden + significand) << (exponent - 1) if exponent else significand)
    centers = [value * scale for value in grid]
    centers.append(2 * centers[-1] - centers[-2])

    seed = 0x12345678

    def draw():
        nonlocal seed
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        code = seed >> 24
        return code if (code & 0x7f) <= max_finite else code & 0x80

    def integer_value(code):
        value = grid[code & 0x7f]
        return -value if code & 0x80 else value

    result = bytearray()
    for _ in range(4096):
        a, b, c = draw(), draw(), draw()
        product = integer_value(a) * integer_value(b)
        exact = product + integer_value(c) * scale
        mag = abs(exact)
        upper = bisect_left(centers, mag)
        if upper == len(centers):
            code = max_finite + 1
        elif upper == 0:
            code = 0
        else:
            lower = upper - 1
            left, right = mag - centers[lower], centers[upper] - mag
            code = lower if left < right or (left == right and lower % 2 == 0) else upper
        negative_zero = exact == 0 and product == 0 and (a ^ b) & c & 0x80
        result.append(code | (0x80 if exact < 0 or negative_zero else 0))
    return bytes(result)


def verify(command, test, fmt, dtype):
    raw = subprocess.check_output([*command, test], timeout=30)
    words = np.frombuffer(raw, "<u4", count=522)
    unpacked = words[:256].view("<f4")
    decoded = np.arange(256, dtype="u1").view(dtype).astype("<f4")
    np.testing.assert_array_equal(np.isnan(unpacked), np.isnan(decoded))
    finite = ~np.isnan(decoded)
    np.testing.assert_array_equal(unpacked[finite].view("<u4"), decoded[finite].view("<u4"))
    np.testing.assert_array_equal(words[256:512][finite], np.arange(256)[finite])

    if fmt == "e4m3fn":
        midpoint, rounded, upper, overflow_midpoint, overflow = 1.3125, 0x3a, 0x3b, 0x7e, 0x7f
        expected = exact_narrow_fma(3, 1 << 9, 0x7e)
    else:
        midpoint, rounded, upper, overflow_midpoint, overflow = 1.125, 0x3c, 0x3d, 0x7c, 0x7c
        expected = exact_narrow_fma(2, 1 << 16, 0x7b)
    mid_bits = np.float32(midpoint).view("<u4")
    np.testing.assert_array_equal(words[512:], [
        0x80, 0, 1, overflow_midpoint, overflow, mid_bits, rounded, rounded, upper, 0,
    ])
    np.testing.assert_equal(raw[522 * 4:], expected)
    print(f"{fmt}: проверены 256 кодов, границы преобразования и 4096 точных FP8 FMA.",
          flush=True)


def run_case(guest, command, fmt, mode, count, reference, labels, output):
    start = perf_counter()
    data = subprocess.check_output([*command, guest, str(count)], timeout=180 * count)
    elapsed = perf_counter() - start
    actual = np.frombuffer(data, "<f4").reshape(count, 10)
    if not np.isfinite(actual).all():
        raise SystemExit(f"{fmt} {mode}: обнаружены NaN или бесконечность.")
    equal = actual.view("<u4") == reference.view("<u4")
    predicted = actual.argmax(1)
    same = np.count_nonzero(predicted == reference.argmax(1))
    correct = np.count_nonzero(predicted == labels)
    max_error = np.max(np.abs(actual - reference))
    if mode == "wide" and not equal.all():
        raise SystemExit(f"{fmt} {mode}: только {equal.sum()} из {equal.size} логитов совпали побитово.")
    np.save(output / f"{fmt}-{mode}.npy", actual)
    print(f"{fmt} {mode}: {equal.sum()}/{equal.size} логитов побитово, "
          f"{same}/{count} совпавших классов, {correct}/{count} верных, {elapsed:.1f} с.",
          flush=True)
    return (fmt, mode, count, equal.sum(), same, correct, max_error, elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--format", choices=FORMATS, action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "work/fp8-native")
    args = parser.parse_args()
    if not 1 <= args.count <= 30 or args.workers < 1:
        parser.error("--count должен быть в диапазоне 1–30, --workers должен быть положительным.")
    output = args.output.resolve()
    os.chdir(ROOT)
    if not (Path("work/build/blobs.S").is_file() and SPIKE.is_file()):
        raise SystemExit("Требуются данные make setup и сборка scripts/vectorization/build-vector.sh.")
    output.mkdir(parents=True, exist_ok=True)
    with Path("results/formats/predictions.csv").open(newline="") as file:
        baseline_ids = [int(row["cifar_index"]) for row in csv.DictReader(file)][:args.count]
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        library, dtb = temp / "libxfp8.so", temp / "spike.dtb"
        build_extension(library, "src/spike/fp8-extension.cc")
        jobs = []
        for fmt in dict.fromkeys(args.format or FORMATS):
            define, dtype, reference = FORMATS[fmt]
            flags = ["-DNATIVE_FP8", f"-DFP8_FORMAT={define}"]
            test = temp / f"{fmt}-test.elf"
            build_guest(test, ["tests/fp8-native-guest.c"], flags)
            if not dtb.exists():
                command = spike_command(library, "xfp8", "rv64gc", test, dtb)
            verify(command, test, fmt, dtype)
            with np.load(reference) as saved:
                np.testing.assert_array_equal(saved["indices"][:args.count], baseline_ids)
                for mode in dict.fromkeys(args.mode or DEFAULT_MODES):
                    guest = temp / f"{fmt}-{mode}.elf"
                    build_guest(guest, ["src/guest/network.c", "work/build/blobs.S"], [*flags, *MODES[mode]])
                    jobs.append((guest, command, fmt, mode, args.count, saved[mode][:args.count],
                                 saved["labels"][:args.count], output))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = [pool.submit(run_case, *job) for job in jobs]
            rows = [result.result() for result in results]
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["format", "accumulator", "images", "bitwise_logits", "same_class",
                         "correct", "max_logit_error", "seconds"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
