#!/usr/bin/env python3
"""Run native BF16 RISC-V instructions on the existing CIFAR-10 sample."""

import argparse
import csv
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "work/tools/usr/bin"


def build(dst, sources, defines=(), includes=()):
    subprocess.run(
        [TOOLS / "riscv64-unknown-elf-gcc", "-B" + str(TOOLS.parent / "lib/riscv64-unknown-elf/bin") + "/",
         "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-msmall-data-limit=0", "-mno-relax",
         "-O3", "-ffp-contract=fast", "-ffreestanding", "-nostdlib", "-Isrc/guest",
         "-T", "src/guest/link.ld", *defines, *includes, "src/guest/start.S",
         "src/guest/bf16-network.S", *sources, "-o", dst],
        check=True,
    )


def reference(model, start, count):
    stop = start + count
    if model == 20:
        return np.load("results/resnet-1000/logits/spike/bf16.npy")[start:stop]
    with np.load(f"results/resnet-depth/logits/host/resnet-{model}-bf16.npz") as saved:
        mask = (start <= saved["rows"]) & (saved["rows"] < stop)
        if not np.array_equal(saved["rows"][mask], np.arange(start, stop)):
            raise SystemExit("В сохранённом эталоне BF16 нет всего запрошенного диапазона.")
        return saved["logits"][mask]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=int, choices=(20, 56, 110), default=20)
    parser.add_argument("--accumulator", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--vlen", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--output", type=Path, help="Сохранить логиты в файл .npy")
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.start + args.count > 1000:
        parser.error("Диапазон должен входить в выборку из 1 000 изображений.")
    if args.output is not None:
        args.output = args.output.resolve()
    os.chdir(ROOT)

    data = Path("work/k1000" if args.model == 20 else f"work/depth/{args.model}")
    if not (data / "blobs.S").is_file():
        raise SystemExit("Сначала выполните make k1000-prepare, для 56 и 110 также make depth-prepare.")
    spike = Path("work/trends/vector/spike")
    if not spike.is_file():
        raise SystemExit("Сначала запустите scripts/vectorization/build-vector.sh.")
    isa = f"rv64gcv_zvfbfwma_zvl{args.vlen}b"
    narrow = args.accumulator == "bf16"
    defines = ["-DBF16_ACC"] if narrow else []
    if narrow:
        isa += "_zvfbfa"
    env = dict(os.environ, PATH=f"{TOOLS}:{os.environ['PATH']}")

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        dtb, test, guest = (tmp / name for name in ("spike.dtb", "test.elf", "network.elf"))
        build(test, ["tests/bf16-fma-guest.c"], defines)
        command = [spike, "--isa=" + isa, "-m32"]
        dts = subprocess.check_output([*command, "--dump-dts", test], env=env)
        subprocess.run([TOOLS / "dtc", "-q", "-I", "dts", "-O", "dtb", "-o", dtb],
                       check=True, input=dts)
        command += ["--dtb=" + str(dtb)]
        actual = subprocess.check_output([*command, test], env=env, timeout=30)
        expected = (0x3f810000, 0x3f820000, 0x3f820000) if narrow else (0x3f818000,) * 3
        if actual != struct.pack("<4I", *expected, 1):
            raise SystemExit(f"Проверка FMA и fflags дала неожиданный результат {actual.hex()}.")
        blocks = (args.model - 2) // 6
        build(guest, ["src/guest/network.c", data / "blobs.S"],
              [*defines, "-DNATIVE_BF16", "-DRANGE_INPUT", f"-DBLOCKS_PER_STAGE={blocks}"],
              ["-I" + str(data)])
        started = perf_counter()
        actual = subprocess.check_output([*command, guest, str(args.count), str(args.start)],
                                         env=env, timeout=300 * args.count)
        elapsed = perf_counter() - started
    logits = np.frombuffer(actual, dtype="<f4").reshape(args.count, 10)
    if not np.isfinite(logits).all():
        raise SystemExit("Логиты содержат NaN или бесконечность.")

    baseline = reference(args.model, args.start, args.count)
    matches = np.all(logits.view("u4") == baseline.view("u4"), axis=1).sum()
    if not narrow and matches != args.count:
        raise SystemExit(f"Побитовое совпадение с эталоном только на {matches}/{args.count} входах.")
    with Path("results/resnet-1000/sample.csv").open(newline="") as sample:
        labels = [int(row["label"]) for row in csv.DictReader(sample)]
    predicted = logits.argmax(1)
    same_class = np.count_nonzero(predicted == baseline.argmax(1))
    correct = np.count_nonzero(predicted == labels[args.start:args.start + args.count])
    print(f"ResNet-{args.model}, BF16 × BF16, сумма {args.accumulator.upper()}, VLEN {args.vlen}")
    print(f"Побитовых совпадений с эталоном BF16 с суммой FP32 {matches}/{args.count}, "
          f"совпадений классов {same_class}/{args.count}.")
    print(f"Верных классов {correct}/{args.count}. Время процесса Spike {elapsed:.2f} с.")
    if args.output is not None:
        np.save(args.output, logits)


if __name__ == "__main__":
    main()
