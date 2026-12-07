"""Benchmark one real convolution on stock Spike; compare identical outputs after one, two or eight uses."""
import csv
import os
import struct
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parents[2]
work=root/"work/mxfp4"
env=dict(os.environ,PATH=f"{root}/work/tools/usr/bin:{os.environ['PATH']}")
assembly=work/"fixtures.S"
with assembly.open("w") as f:
    for name in ("packed","bias","patches"):
        f.write(f'.section .rodata\n.balign 64\n.global {name}\n{name}:\n.incbin "work/mxfp4/{name}.bin"\n')
expected=(work/"expected.bin").read_bytes()
assert len(expected)==16*1024*4 and (work/"packed.bin").stat().st_size==1360
for uses in (1,2,8):
    for mode in ("pre","packed"):
        subprocess.run(["riscv64-unknown-elf-gcc","-B"+str(root/"work/tools/usr/lib/riscv64-unknown-elf/bin")+"/",
                        "-march=rv64gc","-mabi=lp64d","-mcmodel=medany","-msmall-data-limit=0","-mno-relax",
                        "-O3","-ffp-contract=fast","-ffreestanding","-nostdlib","-T","src/guest/link.ld",
                        f"-DPREDECODE={int(mode=='pre')}",f"-DREPEATS={uses}","src/guest/start.S","src/guest/mxfp4-conv.c",
                        assembly,"-o",work/f"{mode}-{uses}.elf"],cwd=root,env=env,check=True)
out=root/"results/mxfp4/spike-conv.csv"
with out.open("w",newline="") as f:
    writer=csv.writer(f);writer.writerow(["uses","pair","position","mode","seconds","setup_inst","compute_inst","active_weight_bytes"])
    for uses in (1,2,8):
        for pair in range(5):
            order=("pre","packed") if pair%2==0 else ("packed","pre")
            for pos,mode in enumerate(order,1):
                t=time.perf_counter()
                data=subprocess.check_output([root/"work/build/spike-stock","--isa=rv64gc","-m32",work/f"{mode}-{uses}.elf"],env=env)
                elapsed=time.perf_counter()-t
                if data[16:]!=expected: raise AssertionError(f"wrong output: {mode} x{uses}")
                setup,compute=struct.unpack("<QQ",data[:16])
                if pair:
                    writer.writerow([uses,pair,pos,mode,elapsed,setup,compute,1360+9216*(mode=="pre")]);f.flush()
                print(uses,pair,mode,round(elapsed,3),setup,compute,flush=True)
