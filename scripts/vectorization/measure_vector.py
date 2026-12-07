"""Serial paired timings. Profiles run separately from all wall-clock measurements."""
import argparse
import csv
import gzip
import hashlib
import os
import struct
import subprocess
import time
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--vector-only", action="store_true", help="Leave the separate FP8 timing series unchanged")
args_cli = parser.parse_args()

root=Path(__file__).resolve().parents[2]
os.chdir(root)
work=Path('work/trends')
out=Path('results/bf16-vectorization')
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
spike=work/'vector/spike'
expected=(work/'reference.bin').read_bytes()
assert len(expected)==16384*4
pprof=Path('work/perftools/usr/bin/google-pprof')
profiler=root/'work/perftools/usr/lib/x86_64-linux-gnu/libprofiler.so.0'
cases=[('scalar',128),('expanded',128),('vector',128),('vector',256),('vector',512)]
flags=set()

def run(mode,bits,profile=False):
    reps=8 if profile else 1
    name=f'{mode}-{bits}'
    args=[spike,f'--isa=rv64gcv_zicntr_zvfbfwma_zvl{bits}b','-m32']
    elf=work/f'{mode}-{reps}.elf'
    dtb=work/f'v{bits}.dtb'
    if not dtb.exists():
        source=subprocess.check_output([*args,'--dump-dts',elf],env=env)
        subprocess.run(['dtc','-I','dts','-O','dtb','-o',dtb],input=source,env=env,check=True)
    options=dict(env)
    if profile:
        options.update(CPUPROFILE=str(root/work/(name+'.prof')),CPUPROFILE_FREQUENCY='500',
                       LD_PRELOAD=str(profiler),TCMALLOC_STACKTRACE_METHOD='libunwind')
    start=time.perf_counter()
    data=subprocess.check_output([*args,'--dtb='+str(dtb),elf],env=options,timeout=180)
    elapsed=time.perf_counter()-start
    lanes,inst,fflags=struct.unpack('<QQQ',data[:24])
    assert data[24:]==expected and lanes==(bits//16 if mode=='vector' else 1)
    flags.add(fflags)
    assert len(flags)==1
    if profile:
        stacks=subprocess.check_output([pprof,'--collapsed',spike,work/(name+'.prof')],env=env)
        with gzip.open(out/(name+'-stacks.gz'),'wb') as f:
            f.write(stacks)
    return [lanes,inst,fflags,elapsed,hashlib.sha256(data[24:]).hexdigest()]

with (out/'vector.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['round','position','mode','vlen','lanes','kernel_inst','fflags','seconds','output_sha256'])
    for r in range(6):
        for pos,(mode,bits) in enumerate(cases[r%5:]+cases[:r%5],1):
            values=run(mode,bits)
            if r:
                writer.writerow([r,pos,mode,bits,*values])
                f.flush()
            print(r,mode,bits,values[:4],flush=True)
for mode,bits in cases:
    run(mode,bits,True)

# Preserve the original combined command for existing users.
if not args_cli.vector_only:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "accumulation"))
    from time_sr_guest import measure
    measure()
