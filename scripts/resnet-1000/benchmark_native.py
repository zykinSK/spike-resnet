#!/usr/bin/env python3
"""Pair serial, pinned whole-network runs with the same arithmetic and input order."""

import argparse
import csv
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import runpy
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from run_native import (
    DATA, DEFINES, IMAGES, MODES, NETWORK, ROOT, SCRIPTS, WORK,
    build_guest, prepare_guests, spike_command, validate_inputs,
)
from spike_extension import TOOLS


MEASURE = ("-Wl,--wrap=main", "src/guest/measure-network.c")
EXTENSION = {
    "bf16-wide": "bf16", "e4m3fn-wide": "fp8", "e5m2-wide": "e5m2",
}
PACKED = ("mx-bf_bf", "mx-mx_bf", "mx-first_last", "mx-budget")
COMPARABLE = (*EXTENSION, *PACKED)


def build_old(modes, temp):
    commands = {}
    if any(mode in EXTENSION for mode in modes):
        guest = temp / "old-approx.elf"
        build_guest(guest, [NETWORK, DATA / "blobs.S"], (*DEFINES, *MEASURE))
        for mode, value in EXTENSION.items():
            env = dict(os.environ, PATH=f"{TOOLS}:{os.environ['PATH']}", SPIKE_APPROX_FMA=value)
            commands[mode] = (["work/build/spike-approx", "--isa=rv64gc", "-m32", guest], env, 40)
    if any(mode in PACKED for mode in modes):
        mx = runpy.run_path(str(SCRIPTS / "mxfp4/run-native-mxfp4.py"))
        with Path("results/mxfp4/layers.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assets = mx["prepare_weights"](temp)
        for mode in modes:
            if mode not in PACKED:
                continue
            kind = mode.removeprefix("mx-")
            assembly, mask = mx["mode_assets"](kind, temp, *assets, images=IMAGES)
            shapes = temp / (kind + "-shapes.bin")
            shape = [(int(row["bias_values"]), int(row["weights"]) // int(row["bias_values"]),
                     (mask >> i) & 1) for i, row in enumerate(rows)]
            shapes.write_bytes(b"".join(struct.pack("<III", *item) for item in shape))
            with assembly.open("a") as file:
                file.write(f'.section .rodata\n.balign 64\n.global layer_shapes\n'
                           f'layer_shapes:\n.incbin "{shapes}"\n')
            guest = temp / ("old-" + kind + ".elf")
            build_guest(guest, [NETWORK, assembly], (*DEFINES, "-DPACKED_NETWORK", *MEASURE))
            spike = spike_command(None, None, "rv64gc_zicntr", guest, temp / ("old-" + kind + ".dtb"))
            commands[mode] = ([*spike, guest], None, 56)
    return commands


def measure(command, env, row_bytes, cpu, count, start):
    launch = ["taskset", "-c", str(cpu), *command, str(count), str(start)]
    began = perf_counter()
    raw = subprocess.check_output(launch, env=env, timeout=300 * count)
    seconds = perf_counter() - began
    expected = row_bytes * count + 8
    if len(raw) != expected:
        raise RuntimeError(f"Гость вернул {len(raw)} байт вместо {expected}.")
    inst = struct.unpack_from("<Q", raw, expected - 8)[0]
    logits = b"".join(raw[pos + row_bytes - 40:pos + row_bytes]
                      for pos in range(0, row_bytes * count, row_bytes))
    return seconds, inst, sha256(logits).hexdigest()


def write_rows(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--mode", action="append", choices=COMPARABLE)
    parser.add_argument("--output", type=Path, default=ROOT / "results/resnet-50-native")
    args = parser.parse_args()
    if not 0 <= args.start < args.start + args.count <= 1000 or args.pairs < 1:
        parser.error("Нужны положительный объём и число пар, диапазон должен входить в выборку.")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("Ядро недоступно текущему процессу.")
    output = args.output.resolve()
    os.chdir(ROOT)
    validate_inputs()
    names = args.mode or COMPARABLE
    modes = [mode for mode in MODES if mode.name in names]
    output.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    rows, summary = [], []
    with (WORK / "run.lock").open("a") as lock:
        # Wait for the parallel numerical campaign to vacate the machine.
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(prefix="native-bench-") as directory:
            temp = Path(directory)
            new = prepare_guests(modes, temp, 256, MEASURE)
            old = build_old(names, temp)
            for name in names:
                commands = {"old": old[name], "new": (new[name], None, 40)}
                def run(v):
                    return measure(*commands[v], args.cpu, args.count, args.start)
                expected_hashes = {v: run(v)[2] for v in ("old", "new")}
                if expected_hashes["old"] != expected_hashes["new"]:
                    raise RuntimeError(f"{name}: логиты старого и нового пути разошлись в прогревочной паре.")
                results = {"old": [], "new": []}
                for pair in range(1, args.pairs + 1):
                    order = ("old", "new") if pair % 2 else ("new", "old")
                    for position, variant in enumerate(order, 1):
                        seconds, count, sha = run(variant)
                        if sha != expected_hashes[variant]:
                            raise RuntimeError(f"{name}: повторный запуск вернул другие логиты.")
                        results[variant].append((seconds, count))
                        rows.append((name, args.cpu, args.start, args.count, pair, position,
                                     variant, count, seconds, sha))
                    write_rows(output / "timing.csv", ("mode", "cpu", "start", "images", "pair", "position",
                               "path", "guest_inst", "seconds", "logits_sha256"), rows)
                old_inst = {inst for _, inst in results["old"]}
                new_inst = {inst for _, inst in results["new"]}
                if len(old_inst) != 1 or len(new_inst) != 1:
                    raise RuntimeError(f"{name}: число инструкций менялось между повторами.")
                ratios = [a[0] / b[0] for a, b in zip(results["old"], results["new"])]
                summary.append((name, args.count, args.pairs, old_inst.pop(), new_inst.pop(),
                                median(v[0] for v in results["old"]), median(v[0] for v in results["new"]),
                                median(ratios), min(ratios), max(ratios)))
                write_rows(output / "timing-summary.csv", ("mode", "images", "pairs", "old_guest_inst",
                           "new_guest_inst", "old_seconds", "new_seconds", "paired_speedup",
                           "min_speedup", "max_speedup"), summary)
                print(f"{name}: медиана парного ускорения {median(ratios):.2f}", flush=True)


if __name__ == "__main__":
    main()
