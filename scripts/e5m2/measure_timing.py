"""Time full Spike processes in shuffled rounds. Check all ten logits every time."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import random
import subprocess
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "accumulation"))
from time_sr_guest import measure

root = Path(__file__).resolve().parents[2]
os.chdir(root)
out = Path('results/e5m2')
env = dict(os.environ, PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'], SPIKE_SR_SEED='0')
ordered, blocked = 'work/trends/ordered.elf', 'work/e5/block8.elf'
stock, modified = 'work/build/spike-stock', 'work/trends/spike-sr'
cases = [('FP32','stock','fp32',ordered,np.load('results/formats/stock-logits.npy')[0])]
for fmt, prefix, selection, sr in [
    ('E4M3FN','fp8','results/fp8-accumulation/selection-logits.npz','results/stochastic-rounding/sr-logits.npz'),
    ('E5M2','e5m2',out/'selection.npz',out/'sr.npz')]:
    with np.load(selection) as data:
        for mode, suffix in [('wide',''),('narrow','_acc'),('block8','_acc')]:
            cases.append((fmt,mode,prefix+suffix,blocked if mode=='block8' else ordered,data[mode][0]))
    with np.load(sr) as data:
        cases.append((fmt,'sr',prefix+'_sr',ordered,data['seed0'][0]))

def digest(b):
    return hashlib.sha256(b).hexdigest()

seed = 20261205
rng = random.Random(seed)
cpu = next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
           if x.startswith('model name'))
metadata = dict(cpu=cpu,affinity=sorted(os.sched_getaffinity(0)),shuffle_seed=seed,
                input_count=1,sr_seed=0,warmup_round=0,start_utc=time.strftime('%FT%TZ',time.gmtime()),
                sha256={p:digest(Path(p).read_bytes()) for p in (ordered,blocked,stock,modified,'work/build/fma-study.elf')})
assert len(metadata['affinity'])==1, 'Run pinned to one CPU (make e5m2 or taskset)'
(out/'timing.json').write_text(json.dumps(metadata,indent=2)+'\n')
with (out/'timing.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['round','position','format','mode','elf','seconds','logits_sha256'])
    for r in range(4):
        rng.shuffle(cases)
        for pos,(fmt,mode,flag,elf,ref) in enumerate(cases,1):
            cmd=[stock if mode=='stock' else modified,'--isa=rv64gc','-m32',elf,'1']
            runenv=dict(env,SPIKE_APPROX_FMA=flag)
            start=time.perf_counter()
            raw=subprocess.check_output(cmd,env=runenv)
            seconds=time.perf_counter()-start
            assert raw==ref.astype('<f4').tobytes(),(fmt,mode,np.frombuffer(raw,'<f4'),ref)
            w.writerow([r,pos,fmt,mode,elf,seconds,digest(raw)])
            f.flush()
            print(r,pos,fmt,mode,round(seconds,3),flush=True)

for prefix in ('fp8','e5m2'):
    measure(prefix,'e5m2/micro-'+prefix+'.csv')
