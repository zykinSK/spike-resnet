#!/usr/bin/env python3
"""Reproduce the 1,000-image CIFAR-10 campaign with the new Spike instructions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / "build"), str(SCRIPTS / "mxfp4")]
from spike_extension import ROOT, SPIKE, build_extension, build_guest, spike_command


OLD = Path("results/resnet-1000")
OUT = Path("results/resnet-1000-native")
WORK = Path("work/native1000")
DATA = Path("work/k1000")
IMAGES = DATA / "images.bin"
NETWORK = "src/guest/network.c"
SAMPLE = OLD / "sample.csv"
BF16_ASM = "src/guest/bf16-network.S"
DEFINES = ("-DRANGE_INPUT", "-Iwork/k1000")
BATCH = 10
ROW_BYTES = 40


@dataclass(frozen=True)
class Mode:
    name: str
    category: str
    reference: str
    strict: bool = True


MODES = [
    Mode("bf16-wide", "bf16", "bf16"),
    Mode("bf16-narrow", "bf16", "bf16", False),
    *(Mode(f"{fmt}-{suffix}", "fp8", prefix + extra, suffix == "wide")
      for fmt, prefix in (("e4m3fn", "fp8"), ("e5m2", "e5m2"))
      for suffix, extra in (("wide", ""), ("narrow", "_acc"), ("block8", "_block8"))),
    *(Mode(f"mx-{mode}", "mx", reference) for mode, reference in (
        ("bf_bf", "bf16"), ("mx_bf", "mx_bf"), ("bf_mx", "bf_mx"), ("mx_mx", "mx_mx"),
        ("first_last", "first_last"), ("budget", "budget"),
    )),
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_inputs():
    frozen = json.loads((OLD / "manifest.json").read_text())["sha256"]
    for path in (SAMPLE, IMAGES, Path("work/build/weights.bin")):
        if digest(path) != frozen[str(path)]:
            raise SystemExit(f"Хеш входных данных изменился: {path}")
    if IMAGES.stat().st_size != 1000 * 3 * 32 * 32 * 4:
        raise SystemExit("Неверный размер массива изображений.")
    with SAMPLE.open(newline="") as file:
        rows = list(csv.DictReader(file))
    indices = [int(row["index"]) for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    if len(set(indices)) != 1000 or len(rows) != 1000 or not np.all(np.bincount(labels) == 100):
        raise SystemExit("Неверные идентификаторы или метки выборки.")
    return labels


def reference_path(mode):
    origin = "spike" if (OLD / "logits/spike" / (mode.reference + ".npy")).exists() else "host"
    return OLD / "logits" / origin / (mode.reference + ".npy")


def version(vlen):
    inputs = [SPIKE, SAMPLE, IMAGES, "work/build/weights.bin", DATA / "dataset.h", DATA / "blobs.S",
              "src/guest/start.S", "src/guest/link.ld", NETWORK, BF16_ASM,
              "results/mxfp4/layers.csv", "results/mxfp4/policy.json", Path(__file__), SCRIPTS / "build/spike_extension.py",
              SCRIPTS / "mxfp4/mxfp4_codec.py", *Path("src").glob("guest/*-network.h"),
              *Path("src").glob("guest/*-operand.h"), *Path("src").glob("guest/*-ops.h"),
              *Path("src").glob("spike/*-extension.cc"), *Path("src").glob("spike/*-encoding.h"),
              *(reference_path(mode) for mode in MODES)]
    versions = {str(Path(path).relative_to(ROOT) if Path(path).is_absolute() else path): digest(path)
                for path in inputs}
    return json.dumps({"vlen": vlen, "batch": BATCH, "sha256": versions}, sort_keys=True, indent=2)


def bf16_guest(mode, temp, vlen, extra):
    narrow = mode.name.endswith("narrow")
    flags = ("-DBF16_ACC",) if narrow else ()
    isa = f"rv64gcv_zicntr_zvfbfwma_zvl{vlen}b" + ("_zvfbfa" if narrow else "")
    elf, test = temp / (mode.name + ".elf"), temp / (mode.name + "-test.elf")
    build_guest(test, [BF16_ASM, "tests/bf16-fma-guest.c"], flags)
    command = spike_command(None, None, isa, test, temp / (mode.name + ".dtb"))
    expected = (0x3f810000, 0x3f820000, 0x3f820000) if narrow else (0x3f818000,) * 3
    actual = subprocess.check_output([*command, test], timeout=30)
    if actual != struct.pack("<4I", *expected, 1):
        raise RuntimeError(f"{mode.name}: результат пограничного FMA-теста {actual.hex()}.")
    build_guest(elf, [BF16_ASM, NETWORK, DATA / "blobs.S"], (*DEFINES, "-DNATIVE_BF16", *flags, *extra))
    return [*command, elf]


def prepare_guests(modes, temp, vlen, extra=()):
    fp8 = runpy.run_path(str(SCRIPTS / "e5m2/run-native-fp8.py"))
    mx = runpy.run_path(str(SCRIPTS / "mxfp4/run-native-mxfp4.py"))
    commands = {}
    if any(mode.category == "fp8" for mode in modes):
        library = temp / "libxfp8.so"
        build_extension(library, "src/spike/fp8-extension.cc")
        fp8_commands = {}
        for fmt, (define, dtype, _) in fp8["FORMATS"].items():
            flags = ("-DNATIVE_FP8", f"-DFP8_FORMAT={define}")
            test = temp / (fmt + "-test.elf")
            build_guest(test, ["tests/fp8-native-guest.c"], flags)
            command = spike_command(library, "xfp8", "rv64gc_zicntr", test, temp / (fmt + ".dtb"))
            fp8["verify"](command, test, fmt, dtype)
            fp8_commands[fmt] = command, flags
    if any(mode.category == "mx" for mode in modes):
        library, test = temp / "libxmxfp4.so", temp / "mx-test.elf"
        build_extension(library, "src/spike/mxfp4-extension.cc")
        build_guest(test, ["tests/mxfp4-native-guest.c"])
        mx_command = spike_command(library, "xmxfp4", "rv64gc_zicntr_zfbfmin", test, temp / "mx.dtb")
        mx["verify"](mx_command, test)
        mx_assets = mx["prepare_weights"](temp)
    for mode in modes:
        elf = temp / (mode.name + ".elf")
        if mode.category == "bf16":
            commands[mode.name] = bf16_guest(mode, temp, vlen, extra)
        elif mode.category == "fp8":
            fmt, reduction = mode.name.split("-")
            command, flags = fp8_commands[fmt]
            build_guest(elf, [NETWORK, DATA / "blobs.S"], (*DEFINES, *flags, *fp8["MODES"][reduction], *extra))
            commands[mode.name] = [*command, elf]
        else:
            kind = mode.name.removeprefix("mx-")
            assembly, mask = mx["mode_assets"](kind, temp, *mx_assets, images=IMAGES)
            build_guest(elf, [NETWORK, assembly], (*DEFINES, "-DNATIVE_MXFP4",
                        f"-DMX_BF16_WEIGHTS={mask}u",
                        f"-DMX_BF16_ACTIVATIONS={int(kind not in ('bf_mx', 'mx_mx'))}", *extra))
            commands[mode.name] = [*mx_command, elf]
    return commands


def atomic_bytes(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def collect(mode, command, cache, start, end, reference):
    path = cache / f"{mode.name}-{start:04d}.bin"
    data = path.read_bytes() if path.exists() else b""
    if len(data) % ROW_BYTES or len(data) > (end - start) * ROW_BYTES:
        raise RuntimeError(f"Повреждена контрольная точка {path}")
    pos = start + len(data) // ROW_BYTES
    if pos == end:
        return
    count = end - pos
    invocation = ["timeout", "-k", "5s", f"{120 + 120 * count}s", *command, str(count), str(pos)]
    with subprocess.Popen(invocation, stdout=subprocess.PIPE) as proc:
        try:
            for i in range(pos, end):
                row = proc.stdout.read(ROW_BYTES)
                if len(row) != ROW_BYTES or not np.isfinite(np.frombuffer(row, "<f4")).all():
                    raise RuntimeError(f"{mode.name}, вход {i}: Spike вернул неполные или нечисловые логиты.")
                if mode.strict and row != reference[i].tobytes():
                    raise RuntimeError(f"{mode.name}, вход {i}: побитовое расхождение с {reference_path(mode)}.")
                data += row
                atomic_bytes(path, data)
            if proc.stdout.read() or proc.wait():
                raise RuntimeError(f"{mode.name}, входы {pos}–{end - 1}: ошибочный выход Spike.")
        finally:
            if proc.poll() is None:
                proc.terminate()
    print(f"{mode.name}: готов диапазон {pos}–{end - 1}", flush=True)


def summarize(modes, cache, labels, references, count):
    rows = []
    for mode in modes:
        actual_parts, index_parts = [], []
        for path in sorted(cache.glob(f"{mode.name}-*.bin")):
            start = int(path.stem.rsplit("-", 1)[1])
            logits = np.frombuffer(path.read_bytes(), "<f4").reshape(-1, 10)
            logits = logits[:max(0, count - start)]
            actual_parts.append(logits)
            index_parts.extend(range(start, start + len(logits)))
        actual = np.concatenate(actual_parts) if actual_parts else np.empty((0, 10), dtype="<f4")
        index = np.array(index_parts, dtype=int)
        reference = references[mode.name][index]
        equal = actual.view("<u4") == reference.view("<u4")
        pred, expected = actual.argmax(1), reference.argmax(1)
        rows.append((mode.name, len(actual), int(equal.sum()), int(equal.all(1).sum()),
                     int((pred == expected).sum()), int((pred == labels[index]).sum()),
                     str(reference_path(mode)), "required" if mode.strict else "measured"))
        if len(actual) == 1000:
            folder = OUT / "logits"
            folder.mkdir(parents=True, exist_ok=True)
            temp = folder / (mode.name + ".tmp.npy")
            np.save(temp, actual)
            temp.replace(folder / (mode.name + ".npy"))
    if count == 1000:
        OUT.mkdir(exist_ok=True)
        path = OUT / ("summary.csv" if len(modes) == len(MODES) and all(row[1] == 1000 for row in rows)
                      else "progress.csv")
    else:
        path = cache / f"progress-{count}.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "images", "bitwise_logits", "bitwise_images", "same_class",
                         "correct", "reference", "bitwise_requirement"])
        writer.writerows(rows)
    temp.replace(path)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--vlen", type=int, default=256, choices=(128, 256, 512))
    parser.add_argument("--mode", action="append", choices=[m.name for m in MODES])
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000 or args.workers < 1:
        parser.error("--count: 1–1000. --workers: положительное значение.")
    os.chdir(ROOT)
    labels = validate_inputs()
    modes = [m for m in MODES if not args.mode or m.name in args.mode]
    references = {m.name: np.load(reference_path(m)).astype("<f4", copy=False) for m in modes}
    manifest = version(args.vlen)
    cache = WORK / sha256(manifest.encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    if args.status:
        for row in summarize(modes, cache, labels, references, args.count):
            print(f"{row[0]} {row[1]}/{args.count}")
        return
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_bytes(cache / "manifest.json", (manifest + "\n").encode())
        print(f"Контрольные точки: {cache}", flush=True)
        with TemporaryDirectory(prefix="native1000-") as directory:
            commands = prepare_guests(modes, Path(directory), args.vlen)
            jobs = ((m, start, min(start + BATCH, args.count))
                    for start in range(0, args.count, BATCH) for m in modes)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                def job(item):
                    m, start, stop = item
                    collect(m, commands[m.name], cache, start, stop, references[m.name])
                for _ in pool.map(job, jobs):
                    pass
        summarize(modes, cache, labels, references, args.count)


if __name__ == "__main__":
    main()
