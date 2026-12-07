"""Measure matched Spike runs and verify the full output and per-lane exception flags."""
import csv
import gzip
import hashlib
import os
import random
import struct
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
os.chdir(root)
out = Path('results/fma-optimization/main')
out.mkdir(exist_ok=True)
work = Path('work/simulator-study')
work.mkdir(exist_ok=True)
os.environ['PATH'] = str(root/'work/tools/usr/bin') + ':' + os.environ['PATH']
guest = 'work/build/fma-study.elf'
exe = {'stock': 'work/build/spike-stock', 'base': 'work/extensions/spike-baseline',
       'zero': 'work/extensions/spike-zero', **dict.fromkeys(('fp32','bf16','fp8'),'work/build/spike-approx')}
dtb = 'work/extensions/guest.dtb'
rng = random.Random(7731)
seen = {}

def run(mode, zeros, layout, profile=False):
    cmd = [exe[mode], '--isa=rv64gc', '-m32', '--dtb='+dtb, guest, str(zeros), layout]
    env = dict(os.environ, SPIKE_APPROX_FMA=mode)
    if profile:
        env.update(CPUPROFILE=str(root/work/(mode+'.prof')), CPUPROFILE_FREQUENCY='1000',
                   TCMALLOC_STACKTRACE_METHOD='libunwind',
                   LD_PRELOAD=str(root/'work/perftools/usr/lib/x86_64-linux-gnu/libprofiler.so.0'))
    t = time.perf_counter()
    data = subprocess.check_output(cmd, env=env)
    seconds = time.perf_counter()-t
    assert len(data)==8200
    count, = struct.unpack('<Q',data[:8])
    numerical_mode = mode if mode in ('bf16','fp8') else 'fp32'
    key = (zeros,layout,numerical_mode)
    assert seen.setdefault(key,data)==data, (mode,zeros,layout)
    return seconds, count, hashlib.sha256(data[8:]).hexdigest()

with (out/'micro.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['experiment','pair','position','zeros','layout','mode','seconds','loop_inst','result_flags_sha256'])
    for experiment in ('wrapper','zero'):
        points = ([(n,'random') for n in (0,512,1024)] if experiment=='wrapper' else
                  [(round(1024*i/10),layout) for i in range(11) for layout in ('random','block')])
        modes = ['stock','fp32','bf16','fp8'] if experiment=='wrapper' else ['base','zero']
        for pair in range(5):
            rng.shuffle(points)
            for zeros,layout in points:
                order = modes[pair%len(modes):]+modes[:pair%len(modes)]
                for pos,mode in enumerate(order):
                    seconds,count,digest = run(mode,zeros,layout)
                    if pair:
                        w.writerow([experiment,pair,pos+1,zeros,layout,mode,seconds,count,digest])
                f.flush()
            print(experiment,pair,flush=True)

for mode in ('stock','fp32','bf16','fp8','zero'):
    run(mode,512,'random',profile=True)
    env = dict(os.environ)
    raw = subprocess.check_output(['work/perftools/usr/bin/google-pprof','--collapsed',exe[mode],work/(mode+'.prof')],env=env)
    with gzip.open(out/(mode+'-stacks.txt.gz'),'wb') as f:
        f.write(raw)
