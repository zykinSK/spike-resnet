"""Run after vs_fp32.py. Synthetic guest loops include process startup and loop overhead."""
import csv,os,resource,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,"scripts/build")
from spike_extension import SPIKE, build_guest

W=Path("work/fp12/vs-fp32")
out=Path("results/fp12/vs-fp32")
os.sched_setaffinity(0,{int(os.environ.get("CPU",min(os.sched_getaffinity(0))))})
modes=("fp32","xfp12")
kinds=("fma","load")
for op in kinds:
    for mode in modes:
        flags=["-DPACKED"] if mode=="xfp12" else []
        if op=="load": flags+=["-DLOADS"]
        build_guest(W/f"{op}-{mode}.elf",["tests/fp32-vs-fp12.S"],flags)
base=[SPIKE,"--isa=rv64gc_zicntr","-m32",f"--dtb={W}/network.dtb",f"--extlib={W}/xfp12.so","--extension=xfp12"]
with (out/"loops.csv").open("w") as stream:
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(["round","kind","mode","operations","wall_ns","cpu_ns"])
    for i in range(11):
        for op in (kinds if i%2 else kinds[::-1]):
            for mode in (modes if i%2 else modes[::-1]):
                cmd=[*base,W/f"{op}-{mode}.elf"]
                before=resource.getrusage(resource.RUSAGE_CHILDREN)
                t=time.perf_counter_ns()
                subprocess.run(cmd,check=True,timeout=60)
                wall=time.perf_counter_ns()-t
                after=resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu=round(1e9*(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime))
                writer.writerow([i,op,mode,3200000,wall,cpu])
                stream.flush()
