"""Check stored outputs, independently replay the PRNG example, and retain guest evidence."""
import os
import subprocess
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[1]
os.chdir(root)
out=Path('results/stochastic-rounding')
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
data=np.load(out/'sr-logits.npz')
steps=np.load(out/'ones.npz')['steps']
mask=(1<<64)-1

def word(seed,i):
    z=(seed+0x9e3779b97f4a7c15*(i+1))&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return (z^(z>>31))>>32

# Independent integer arithmetic for stochastic addition on the E4M3 grid.
for seed,path in enumerate(steps):
    total=0
    for i,actual in enumerate(path):
        exact=total+1
        spacing=1<<max(0,exact.bit_length()-4)
        lower,remainder=divmod(exact,spacing)
        total=(lower+(word(seed,i)*spacing<remainder*(1<<32)))*spacing
        assert total==actual
assert np.array_equal(data['rne'].view('u4'),np.load('results/formats/fp8_acc-logits.npy').view('u4'))
assert all(np.isfinite(data['seed'+str(s)]).all() for s in range(5))
guest={}
for mode,seed,n in [('fp8_acc',0,1),('fp8_sr',0,2),('fp8_sr',1,1)]:
    key='rne' if mode=='fp8_acc' else 'seed'+str(seed)
    raw=subprocess.check_output(['work/trends/spike-sr','--isa=rv64gc','-m32','work/trends/ordered.elf',str(n)],
                                env=dict(env,SPIKE_APPROX_FMA=mode,SPIKE_SR_SEED=str(seed)))
    assert raw==data[key][:n].tobytes()
    guest[key]=np.frombuffer(raw,'<f4').reshape(n,10)
np.savez_compressed(out/'guest-logits.npz',**guest)
print('Verified all 320,000 additions and guest logit bits.')
