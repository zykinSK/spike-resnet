"""Reproduce guest-order FP8 stochastic accumulation and cross-check against Spike."""
import csv
import ctypes as ct
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[2]
os.chdir(root)
work=Path('work/trends')
out=Path('results/stochastic-rounding')
out.mkdir(exist_ok=True)
api=runpy.run_path('scripts/accumulation/layer_precision.py')
lib=ct.CDLL(str(work/'sr.so'))
array=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
lib.ones.argtypes=[ct.c_uint64,array]
lib.ones.restype=None
lib.accumulate_sr.argtypes=[array,array,array,ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,array]
lib.accumulate_sr.restype=None
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])

def guest(mode,seed,program,*args):
    elf=work/'ordered.elf' if program=='network' else Path(f'work/build/{program}.elf')
    return subprocess.check_output([work/'spike-sr','--isa=rv64gc','-m32',elf,*args],
        env=dict(env,SPIKE_APPROX_FMA=mode,SPIKE_SR_SEED=str(seed)))

steps=np.empty((10000,32),'f4')
for seed,row in enumerate(steps):
    lib.ones(seed,row)
assert guest('fp8_acc',0,'sum-ones')==np.minimum(np.arange(1,33),16).astype('f4').tobytes()
for seed in range(32):
    assert guest('fp8_sr',seed,'sum-ones')==steps[seed].tobytes()
np.savez_compressed(out/'ones.npz',steps=steps)
print('32 guest trajectories verified. Mean and SD:',steps[:,-1].mean(),steps[:,-1].std(),flush=True)

class Replay:
    def __init__(self,seed):
        self.seed=seed
        self.offset=0

    def __call__(self,patches,weights,bias,channels,terms,sites,sums):
        lib.accumulate_sr(patches,weights,bias,channels,terms,sites,self.seed,self.offset,sums)
        self.offset+=channels*terms*sites

labels=api['labels'][:30]
baseline=np.load('results/formats/fp8_acc-logits.npy')[:30]
assert guest('fp8_acc',0,'network','1')==baseline[:1].tobytes()
predictions={}
for seed in range(5):
    replay=Replay(seed)
    rows=[]
    for i,img in enumerate(api['images'][:30]):
        answer=api['network'](img[None],True,custom_accumulate=replay)[0]
        assert replay.offset==(i+1)*40551040 and np.isfinite(answer).all()
        rows.append(answer)
        if i==0 and seed in (0,1):
            data=guest('fp8_sr',seed,'network','1')
            assert data==answer.tobytes(),(seed,np.frombuffer(data,'f4'),answer)
            if seed==0:
                assert guest('fp8_sr',seed,'network','1')==data
            print('Spike matches first image, seed',seed,flush=True)
        if i==1 and seed==0:
            assert guest('fp8_sr',seed,'network','2')==np.concatenate(rows).tobytes()
    logits=np.concatenate(rows)
    predictions['seed'+str(seed)]=logits
    np.savez_compressed(out/'sr-logits.npz',indices=api['indices'][:30],labels=labels,rne=baseline,**predictions)
    print(seed,int(sum(logits.argmax(1)==labels)),flush=True)
with (out/'sr-accuracy.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['mode','correct','changed_vs_rne','fixed','broken'])
    before=baseline.argmax(1)==labels
    for mode,logits in [('rne',baseline),*predictions.items()]:
        pred=logits.argmax(1)
        ok=pred==labels
        writer.writerow([mode,sum(ok),sum(pred!=baseline.argmax(1)),sum(ok&~before),sum(before&~ok)])
