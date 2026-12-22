"""One Spike revision, one CPU, identical inputs. Run from repository root."""
import csv, hashlib, json, os, random, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from spike_extension import SPIKE, SOURCE, TOOLS, build_extension, build_guest, spike_command

W = Path("work/spike-isa")
OUT = Path("results/spike-isa")
ARCH = Path("results/acc-width/selection.npz")
SO = W / "xfp8.so"
OP = {"stock": None, "hook": None, "legacy": 2, "e4m7": 5, "f16": 6, "bf16": 7, "f32": 8}
REF = {
    "stock": "0-8-23-20",
    "hook": "4-8-23-20",
    "legacy": "4-8-23-20",
    "e4m7": "4-4-7-20",
    "f16": "4-5-10-20",
    "bf16": "4-8-7-20",
    "f32": "4-8-23-20",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def elf(mode):
    return W / ((mode if OP[mode] else "scalar") + ".elf")


def dump_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def build():
    W.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    subprocess.run(["bash", "scripts/spike-isa/build-hook.sh"], check=True)
    build_extension(SO, "src/spike/fp8-extension.cc")
    for mode, op in OP.items():
        if mode == "hook":
            continue
        flags = ["-Iwork/k1000", "-DRANGE_INPUT", "-Wl,--wrap=main"]
        if op:
            flags += ["-DNATIVE_FP8", "-DFP8_FORMAT=FP8_E4"]
            if op != 2:
                flags += [f"-DFP8_WIDE_OP={op}"]
        build_guest(
            elf(mode),
            ["src/guest/network.c", "work/k1000/blobs.S", "src/guest/measure-network.c"],
            flags,
        )
    spike_command(SO, "xfp8", "rv64gc_zicntr", elf("stock"), W / "run.dtb")


def command(mode):
    # Load the same plugin even for the stock and hooked scalar guests.
    return [
        W / "spike-hook" if mode == "hook" else SPIKE,
        "--isa=rv64gc_zicntr",
        "-m32",
        "--extlib=" + str(SO),
        "--extension=xfp8",
        "--dtb=" + str(W / "run.dtb"),
    ]


def schedule():
    # Warm all paths on an excluded timing row. First seven orders form a
    # Latin square. Three further seeded orders cover the remaining classes.
    rng = random.Random(20261220)
    order = list(OP)
    rng.shuffle(order)
    yield 10, order.copy()
    shifts = list(range(7))
    rng.shuffle(shifts)
    for i, k in enumerate(shifts):
        yield i, order[k:] + order[:k]
    for i in range(7, 10):
        rng.shuffle(order)
        yield i, order.copy()


def main():
    if "--built" not in sys.argv:
        build()
    cpu = int(os.environ.get("CPU", min(os.sched_getaffinity(0))))
    os.sched_setaffinity(0, {cpu})
    env = dict(os.environ, SPIKE_APPROX_FMA="fp8", PATH=f"{TOOLS}:{os.environ['PATH']}")
    with np.load(ARCH) as data:
        refs = {m: data[key] for m, key in REF.items()}
        labels, ids = data["labels"], data["indices"]
    assert np.array_equal(labels[:10], np.arange(10))
    saved = json.loads(Path("results/acc-width/manifest.json").read_text())["sha256"]
    for f in (ARCH, Path("work/build/weights.bin"), Path("work/k1000/images.bin")):
        assert sha(f) == saved[str(f)], f
    files = [
        SPIKE,
        W / "spike-hook",
        W / "run.dtb",
        SO,
        *set(map(elf, OP)),
        ARCH,
        Path("src/spike/fp8-extension.cc"),
        Path("src/spike/fp8-accumulator.h"),
        Path("src/guest/fp8-network.h"),
        Path("src/spike/fp8-encoding.h"),
    ]
    manifest = dict(
        revision=subprocess.check_output(
            ["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True
        ).strip(),
        cpu=cpu,
        cpu_model=next(
            s.split(":")[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        sha256={
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): sha(p) for p in sorted(files)
        },
        seed=20261220,
        warmup_row=10,
        measured_rows=list(range(10)),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for i, order in schedule():
        for position, mode in enumerate(order):
            cmd = ["taskset", "-c", str(cpu), *command(mode), elf(mode), "1", str(i)]
            start = time.perf_counter_ns()
            data = subprocess.check_output(cmd, env=env, timeout=240)
            ns = time.perf_counter_ns() - start
            assert len(data) == 48, (mode, len(data))
            v = np.frombuffer(data[:40], "<f4")
            inst = struct.unpack("<Q", data[40:])[0]
            assert data[:40] == refs[mode][i].tobytes(), (mode, i, v, refs[mode][i])
            assert inst > 0
            rows.append(
                dict(
                    row=i,
                    warmup=int(i == 10),
                    index=ids[i],
                    label=labels[i],
                    position=position,
                    mode=mode,
                    cpu=cpu,
                    inst=inst,
                    elapsed_ns=ns,
                    pred=int(v.argmax()),
                    logits_hex=data[:40].hex(),
                )
            )
            dump_csv(OUT / "runs.csv", rows)
            print(i, mode, round(ns / 1e9, 3), inst, "OK", flush=True)


if __name__ == "__main__":
    main()
