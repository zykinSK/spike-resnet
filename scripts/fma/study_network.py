"""Measure the same packed guest on two matched builds, with separate diagnostic runs."""
import csv
import hashlib
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[2]
os.chdir(root)
work=Path('work/simulator-study')
out=Path('results/fma-optimization/main')
ref=np.load('results/mxfp4/selection-logits.npz')
layers=list(csv.DictReader(open('results/mxfp4/layers.csv')))
expected_counts={}
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
executables=dict(base='work/extensions/spike-baseline',zero='work/extensions/spike-zero',layers=work/'spike-layers')
inputs=('bf_bf','first_last')

def run(model,mode,n):
    guest=work/(model+'.elf')
    cmd=[executables[mode],'--isa=rv64gc','-m32','--dtb=work/extensions/guest.dtb',guest,str(n)]
    start=time.perf_counter()
    times=[]
    instructions=[]
    outputs=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env) as proc:
        for i in range(n):
            data=proc.stdout.read(56)
            times.append(time.perf_counter()-start)
            if len(data)!=56:
                raise RuntimeError(f'{mode}/{model}: {data!r} {proc.stderr.read()!r}')
            setup,compute=struct.unpack('<QQ',data[:16])
            assert expected_counts.setdefault((model,i),(setup,compute))==(setup,compute)
            expected=ref[model][i].astype('<f4').tobytes()
            assert data[16:]==expected,(model,mode,i)
            instructions.append(compute)
            outputs.append(data[16:])
        extra,stderr=proc.communicate()
        assert proc.returncode==0 and not extra
    total=time.perf_counter()-start
    if mode=='layers':
        rows=[tuple(map(int,line.split(','))) for line in stderr.decode().splitlines()]
        assert [x[0] for x in rows]==list(range(1,21))
        assert sum(x[1] for x in rows)==n*40551040
        with (out/('layers-'+model+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['layer','images','calls','hits'])
            for (_,calls,hits),layer in zip(rows,layers):
                assert hits<=calls
                w.writerow([layer['layer'],n,calls,hits])
    return [total,times[0],setup,sum(instructions),hashlib.sha256(b''.join(outputs)).hexdigest()]

with (out/'network.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['weights','pair','position','mode','images','seconds','first_output_s',
                     'setup_inst','infer_inst','logits_sha256'])
    for model in inputs:
        for mode in ('base','zero'):
            info=run(model,mode,1)
            print('warmup',model,mode,round(info[0],2),flush=True)
    for pair in (1,2):
        for model in inputs[::1 if pair==1 else -1]:
            order=('base','zero') if (pair==1)==(model==inputs[0]) else ('zero','base')
            for pos,mode in enumerate(order,1):
                info=run(model,mode,8)
                writer.writerow([model,pair,pos,mode,8,*info]);f.flush()
                print('timed',pair,model,mode,round(info[0],2),flush=True)
for model in inputs:
    run(model,'layers',8)
    print('diagnostic',model,flush=True)
