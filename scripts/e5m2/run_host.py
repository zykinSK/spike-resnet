"""Replay E5M2 with the original sample IDs, fixed reduction order and block policy."""
from collections import Counter
import csv
import ctypes as ct
import io
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

root = Path(__file__).resolve().parents[2]
os.chdir(root)
out = Path('results/e5m2')
work = Path('work/e5')
for p in (out,work):
    p.mkdir(parents=True,exist_ok=True)
api = runpy.run_path('scripts/accumulation/layer_precision.py',init_globals={'USE_E5M2':True})
net = api['network']
images,ids,labels = (api[k] for k in ('images','indices','labels'))

def save_rows(name, rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def sweep(split,x,idx,y,names):
    scores={}
    rows=[]
    for name in names:
        k=int(name[5:]) if name.startswith('block') else None
        group=int(name[-1]) if name.startswith('group') else None
        counts=Counter()
        chunks=[]
        for start in range(0,len(x),5):
            logits=net(x[start:start+5],name!='wide',group,k,counts if not start else None)
            chunks.append(logits[int(name!='wide')])
        v=scores[name]=np.concatenate(chunks)
        assert np.isfinite(v).all() and sum(counts[g] for g in range(5))==40551040
        rows.append(dict(split=split,mode=name,n=len(y),correct=int(sum(v.argmax(1)==y)),
                         changed_vs_wide=int(sum(v.argmax(1)!=scores['wide'].argmax(1))),
                         wide_fmas=40551040 if name=='wide' else counts[group] if group else 0,
                         joins=counts['joins']))
        print(rows[-1],flush=True)
        np.savez_compressed(out/(split+'.npz'),indices=idx,labels=y,**scores)
    return rows

selection=sweep('selection',images,ids,labels,
                ['wide','narrow','block4','block8','block16','block32','group1','group2','group3'])
def pick(prefix,cost):
    return min((r for r in selection if r['mode'].startswith(prefix)),
               key=lambda r:(-r['correct'],r[cost],r['mode']))['mode']
block,group=pick('block','joins'),pick('group','wide_fmas')
(out/'selected.txt').write_text(block+' '+group+'\n')
prior=np.load('results/fp8-accumulation/holdout-logits.npz')
idx=prior['indices']
assert len(np.unique(idx))==200 and not np.intersect1d(idx,ids).size
table=pq.read_table('work/data/test.parquet')
y=np.asarray(table['label'])[idx]
np.testing.assert_array_equal(y,prior['labels'])
raw=[np.asarray(Image.open(io.BytesIO(table['img'][int(i)].as_py()['bytes'])).convert('RGB')).transpose(2,0,1) for i in idx]
mean=np.array([.485,.456,.406],dtype='f4').reshape(3,1,1)
std=np.array([.229,.224,.225],dtype='f4').reshape(3,1,1)
x=np.ascontiguousarray((np.array(raw,dtype='f4')/255-mean)/std)
hold=sweep('holdout',x,idx,y,list(dict.fromkeys(['wide','narrow','block8',block,'group3',group])))
save_rows('precision.csv',selection+hold)

subprocess.run(['g++','-std=c++11','-O3','-march=native','-DUSE_E5M2','-shared','-fPIC',
                'src/host/stochastic.cpp','-o',work/'sr.so'],check=True)
lib=ct.CDLL(str((work/'sr.so').resolve()))
arr=np.ctypeslib.ndpointer(dtype='f4',flags='C_CONTIGUOUS')
lib.ones.argtypes=[ct.c_uint64,arr]
lib.ones.restype=None
lib.accumulate_sr.argtypes=[arr,arr,arr,ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,arr]
lib.accumulate_sr.restype=None
steps=np.empty((10000,32),'f4')
for seed,row in enumerate(steps):
    lib.ones(seed,row)
np.savez_compressed(out/'ones.npz',steps=steps)
print('SR mean, sd',steps[:,-1].mean(dtype='f8'),steps[:,-1].std(dtype='f8'),flush=True)

class Replay:
    def __init__(self,seed):
        self.seed,self.offset=seed,0
    def __call__(self,x,w,b,c,k,n,sums):
        lib.accumulate_sr(x,w,b,c,k,n,self.seed,self.offset,sums)
        self.offset+=c*k*n

sr={}
for seed in range(5):
    replay=Replay(seed)
    v=np.concatenate([net(img[None],True,custom_accumulate=replay)[0] for img in images[:30]])
    assert replay.offset==40551040*30 and np.isfinite(v).all()
    sr['seed'+str(seed)]=v
    np.savez_compressed(out/'sr.npz',indices=ids[:30],labels=labels[:30],**sr)
    print('seed',seed,'correct',int(sum(v.argmax(1)==labels[:30])),flush=True)
