"""Measure standard RV64GC fmadd.s vs packed xfp12 on 10 paired ResNet-20 inputs.
Run from the root after preparing work/k1000 and the vector Spike build.
"""
import csv, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/build")
from spike_extension import SPIKE, SOURCE, TOOLS, build_guest, build_extension, spike_command

W = Path("work/fp12/vs-fp32")
OUT = Path("results/fp12/vs-fp32")
W.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
cpu = int(os.environ.get("CPU", min(os.sched_getaffinity(0))))
modes = ("fp32", "xfp12")
dtb = W/"network.dtb"
lib = W/"xfp12.so"
isa = "rv64gc_zicntr"
flags = ["-Iwork/k1000","-DRANGE_INPUT","-Wl,--wrap=main","-DBLOCKS_PER_STAGE=3"]
sources = ["src/guest/network.c","work/k1000/blobs.S","src/guest/measure-network.c"]
build_guest(W/"fp32.elf",sources,flags)
build_guest(W/"xfp12.elf",sources,flags+["-DNATIVE_FP8","-DPACKED_E4M7"])
build_extension(lib,"src/spike/fp12-extension.cc")
spike_command(None,None,isa,W/"fp32.elf",dtb)
for mode in modes:
    asm = subprocess.check_output([TOOLS/"riscv64-unknown-elf-objdump","-d",W/f"{mode}.elf"])
    (W/f"{mode}.asm").write_bytes(asm)
    print(mode,asm.count(b"fmadd.s"),"fmadd.s sites",flush=True)
    if mode=="fp32": assert b"fmadd.s" in asm
files = [SPIKE,lib,dtb,W/"fp32.elf",W/"xfp12.elf",*map(Path,sources),Path("src/spike/fp12-fma.h"),Path("src/spike/fp12-extension.cc")]
meta = dict(cpu=cpu,revision=subprocess.check_output(["git","-C",SOURCE,"rev-parse","HEAD"],text=True).strip(),
    model=next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),
    sha256={str(p.relative_to(Path.cwd()) if p.is_absolute() else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(OUT/"build.json").write_text(json.dumps(meta,indent=2)+"\n")
os.sched_setaffinity(0,{cpu})
with np.load("results/acc-width/selection.npz") as a, np.load("results/fp12/selection.npz") as b:
    refs={"fp32":a["0-8-23-20"],"xfp12":b["20"]}
    ids,labels=b["indices"],b["labels"]
    assert np.array_equal(a["indices"],ids) and np.array_equal(labels[:10],np.arange(10))
with (OUT/"runs.csv").open("w") as stream:
    writer=None
    for i in [10,*range(10)]:
        for pos,mode in enumerate(modes[::-1] if i%2 else modes):
            opt=[] if mode=="fp32" else [f"--extlib={lib}","--extension=xfp12"]
            cmd=[SPIKE,f"--isa={isa}","-m32",*opt,f"--dtb={dtb}",W/f"{mode}.elf","1",str(i)]
            before=resource.getrusage(resource.RUSAGE_CHILDREN)
            t=time.perf_counter_ns()
            data=subprocess.check_output(cmd,timeout=600)
            elapsed=time.perf_counter_ns()-t
            after=resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu_ns=round(1e9*(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime))
            assert len(data)==48 and data[:40]==refs[mode][i].tobytes(),(i,mode,data.hex(),refs[mode][i])
            row=dict(row=i,index=ids[i],label=labels[i],position=pos,mode=mode,warmup=int(i==10),cpu=cpu,
                     wall_ns=elapsed,cpu_ns=cpu_ns,inst=int.from_bytes(data[40:],"little"),logits_hex=data[:40].hex())
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=row,lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(i,mode,round(elapsed/1e9,3),row["inst"],"OK",flush=True)
