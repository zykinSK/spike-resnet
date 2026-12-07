"""Check real guest output, reduction tails, and stochastic trajectories."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import ml_dtypes as ml
import numpy as np

root = Path(__file__).resolve().parents[1]
os.chdir(root)
out = Path('results/e5m2')
env = dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])

def run(elf,mode,seed=0):
    spike='work/build/spike-stock' if mode=='stock' else 'work/trends/spike-sr'
    data=subprocess.check_output([spike,'--isa=rv64gc','-m32','work/build/'+elf+'.elf'],
        env=dict(env,SPIKE_APPROX_FMA=mode,SPIKE_SR_SEED=str(seed)))
    return np.frombuffer(data,'<f4')

def same(x,y):
    np.testing.assert_array_equal(np.asarray(x,'<f4').view('u4'),np.asarray(y,'<f4').view('u4'))

def save(name,fields,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

def word(seed,i):
    mask=(1<<64)-1
    z=(seed+0x9e3779b97f4a7c15*(i+1))&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return (z^(z>>31))>>32

def terms(i,cast):
    return float(cast(((i*31)%97-48)/64))*float(cast(((i*17)%53-26)/32))

def micro():
    lengths=[1,16,128,2048]
    stock=run('dot','stock')
    dots=[]
    blocks=[]
    paths=[]
    for fmt,prefix,cast in [('E4M3FN','fp8',ml.float8_e4m3fn),('E5M2','e5m2',ml.float8_e5m2)]:
        wide=run('dot',prefix)
        for mode,quant in [('wide',np.float32),('narrow',cast)]:
            actual=wide if mode=='wide' else run('dot',prefix+'_acc')
            s=0.
            for i in range(2048):
                product=terms(i,cast) if i else float(cast(1.00390625))
                s=float(quant(np.float32(s+product)))
                if i+1 in lengths:
                    j=lengths.index(i+1)
                    same(s,actual[j])
                    dots.append((fmt,mode,i+1,float(stock[j]),s,abs(s-stock[j]),abs(s-wide[j])))
        actual=run('block-check',prefix+'_acc')
        for j,k in enumerate([4,8,16,32]):
            total=np.float32(.1171875)
            for start in range(0,35,k):
                partial=0.
                for i in range(start,min(start+k,35)):
                    partial=float(cast(np.float32(terms(i,cast)+partial)))
                total+=np.float32(partial)
            same(total,actual[j])
            blocks.append((fmt,k,35,float(actual[j]),float(total)))
        path=run('sum-ones',prefix+'_acc')
        same(path,np.minimum(np.arange(1,33),16 if prefix=='fp8' else 8))
        paths.append(path)
    exact=run('sum-ones','stock')
    same(exact,np.arange(1,33))
    save('nearest-steps.csv',['step','FP32','E4M3FN','E5M2'],zip(range(1,33),exact,*paths))
    save('dot.csv',['format','mode','n','fp32','result','abs_vs_fp32','abs_vs_same_wide'],dots)
    save('block-check.csv',['format','k','terms','spike','reference'],blocks)

def verify():
    sel=np.load(out/'selection.npz')
    hold=np.load(out/'holdout.npz')
    sr=np.load(out/'sr.npz')
    for data,old in [(sel,'fp8-accumulation/selection-logits'),(hold,'fp8-accumulation/holdout-logits'),(sr,'stochastic-rounding/sr-logits')]:
        ref=np.load('results/'+old+'.npz')
        for key in ['indices','labels']:
            np.testing.assert_array_equal(data[key],ref[key])
    assert not np.intersect1d(sel['indices'],hold['indices']).size
    guest={}
    for key,ref,n in [('e5m2',sel['wide'],30),('e5m2_acc',sel['narrow'],30)]+[
            ('seed'+str(i),sr['seed'+str(i)],2 if i==0 else 1) for i in range(5)]:
        guest[key]=np.fromfile('work/e5/'+key+'.bin','<f4').reshape(n,10)
        same(guest[key],ref[:n])
    np.savez_compressed(out/'guest.npz',**guest)
    steps=np.load(out/'ones.npz')['steps']
    assert steps.shape==(10000,32)
    traces=[]
    for seed,path in enumerate(steps):
        total=0
        for i,value in enumerate(path):
            exact=total+1
            spacing=1<<max(0,exact.bit_length()-3)
            lo,rem=divmod(exact,spacing)
            total=(lo+(word(seed,i)*spacing<rem*(1<<32)))*spacing
            assert total==value
        if seed<32:
            traces.append(run('sum-ones','e5m2_sr',seed))
            same(traces[-1],path)
    np.save(out/'guest-steps.npy',np.stack(traces))
    print('Matched 660 E5M2 network logits, 32 Spike trajectories and 320000 independent steps.')

if __name__=='__main__':
    micro()
    if '--micro-only' not in sys.argv:
        verify()
