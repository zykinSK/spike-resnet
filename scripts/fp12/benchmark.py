"""One Spike revision, paired images, one CPU, identical arithmetic control."""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, "scripts/build")
from spike_extension import SPIKE, SOURCE, build_guest, build_extension, spike_command

W = Path("work/fp12/study")
OUT = Path("results/fp12")
MODES = ("old", "matched", "packed")
CPU = int(os.environ.get("CPU", min(os.sched_getaffinity(0))))
DTB = W / "network.dtb"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def elf(d, mode):
    return W / f"{mode}-{d}.elf"


def build():
    for name in ("fp8", "fp12"):
        build_extension(W / f"x{name}.so", f"src/spike/{name}-extension.cc")
    files = [SPIKE, W / "xfp8.so", W / "xfp12.so"]
    for d in (20, 56, 110):
        folder = Path("work/k1000") if d == 20 else Path(f"work/depth/{d}")
        blob = folder / "blobs.S"
        for mode in MODES if d == 20 else ("packed",):
            data = blob
            if mode == "matched":
                data = W / "matched.S"
                source = blob.read_text()
                assert source.count("work/build/weights.bin") == 1
                data.write_text(source.replace("work/build/weights.bin", str(W / "rounded-20.bin")))
            flags = [f"-I{folder}", "-DNATIVE_FP8", "-DRANGE_INPUT", "-Wl,--wrap=main",
                     f"-DBLOCKS_PER_STAGE={(d-2)//6}"]
            flags += ["-DPACKED_E4M7"] if mode == "packed" else ["-DFP8_FORMAT=FP8_E4", "-DFP8_WIDE_OP=5"]
            build_guest(elf(d, mode), ["src/guest/network.c", data, "src/guest/measure-network.c"], flags)
            files.append(elf(d, mode))
    spike_command(W / "xfp12.so", "xfp12", "rv64gc_zicntr", elf(20, "packed"), DTB)
    files.extend([DTB, W / "rounded-20.bin", Path("src/guest/network.c"), Path("src/guest/fp12-network.h"),
                  Path("src/spike/fp12-fma.h"), Path("src/spike/fp12-extension.cc"),
                  Path("src/spike/fp8-extension.cc"), Path("src/spike/fp12-encoding.h")])
    meta = dict(cpu=CPU, revision=subprocess.check_output(["git","-C",SOURCE,"rev-parse","HEAD"],text=True).strip(),
                cpu_model=next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                               if s.startswith("model name")),
                sha256={str(p.relative_to(Path.cwd()) if p.is_absolute() else p):sha(p) for p in files})
    (OUT / "benchmark.json").write_text(json.dumps(meta, indent=2)+"\n")


def sample():
    ac = next(Path("/sys/class/power_supply").glob("*/online"), None)
    freq = Path(f"/sys/devices/system/cpu/cpu{CPU}/cpufreq/scaling_cur_freq")
    return (ac.read_text().strip() if ac else "", freq.read_text().strip() if freq.exists() else "")


def measure():
    os.sched_setaffinity(0,{CPU})
    with np.load(OUT / "selection.npz") as packed, np.load("results/acc-width/selection.npz") as old:
        refs = {d: packed[str(d)] for d in (20,56,110)}
        prior = old["4-4-7-20"]
        ids, labels = packed["indices"], packed["labels"]
        assert np.array_equal(ids, old["indices"]) and np.array_equal(labels[:10],np.arange(10))
    # Reverse each adjacent triple to balance the order of every pair.
    plan = [(20,10,MODES)]
    for i in range(10):
        k = (i//2) % 3
        order = MODES[k:] + MODES[:k]
        plan.append((20,i,order[::-1] if i%2 else order))
    plan.extend([(56,0,("packed",)),(110,0,("packed",))])
    with (OUT / "runs.csv").open("w") as stream:
        writer = None
        for d,i,order in plan:
            for pos,mode in enumerate(order):
                ext = "xfp12" if mode == "packed" else "xfp8"
                cmd = [SPIKE, "--isa=rv64gc_zicntr", "-m32", f"--extlib={W}/{ext}.so",
                       f"--extension={ext}", f"--dtb={DTB}", elf(d,mode), "1", str(i)]
                ac, khz = sample()
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                t = time.perf_counter_ns()
                data = subprocess.check_output(cmd, timeout=600)
                elapsed = time.perf_counter_ns()-t
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu_ns = round(1e9*(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime))
                end_ac, end_khz = sample()
                expected = prior[i] if mode=="old" else refs[d][i]
                assert len(data)==48 and data[:40]==expected.tobytes(), (d,i,mode,data.hex(),expected)
                row = dict(depth=d,row=i,index=ids[i],label=labels[i],position=pos,mode=mode,
                           warmup=int(i==10),cpu=CPU,ac=ac,end_ac=end_ac,khz=khz,end_khz=end_khz,
                           wall_ns=elapsed,cpu_ns=cpu_ns,inst=int.from_bytes(data[40:],"little"),
                           logits_hex=data[:40].hex())
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=row,lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(d,i,mode,round(elapsed/1e9,3),round(cpu_ns/1e9,3),ac,khz,"OK",flush=True)


if __name__ == "__main__":
    if "--built" not in sys.argv:
        build()
    if "--build-only" not in sys.argv:
        measure()
