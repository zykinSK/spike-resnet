"""Recompute reported counts and bitwise agreement using only archived outputs."""
import csv,hashlib,json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'results/resnet-depth'
base=root/'results/resnet-1000'
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))
ids,y=np.loadtxt(base/'sample.csv',delimiter=',',skiprows=1,dtype=int).T
assert len(set(ids))==1000 and np.all(np.bincount(y)==100)
meta=json.loads((out/'manifest.json').read_text())
assert hashlib.sha256((base/'sample.csv').read_bytes()).hexdigest()==meta['files']['results/resnet-1000/sample.csv']
def data(engine,d,m):
    p=out/'logits'/{'h':'host','g':'spike'}[engine]/f'resnet-{d}-{m}.npz'
    if not p.exists():
        return np.empty(0,int),np.empty((0,10),'<f4')
    with np.load(p) as a:
        ix,v=a['rows'],a['logits']
        assert np.array_equal(ids[ix],a['indices']) and np.array_equal(y[ix],a['labels'])
        assert len(np.unique(ix))==len(ix) and v.shape==(len(ix),10) and np.isfinite(v).all()
        return ix,v
nh=ng=0
for r in rows(out/'accuracy.csv'):
    d,m=r['depth'],r['mode']
    if d=='20' or m=='torch':
        continue
    ix,v=data('h',d,m)
    assert len(ix)==int(r['n'])
    nh+=len(ix)
    if len(ix)==1000:
        assert sum(v.argmax(1)==y[ix])==int(r['correct'])
    else:
        assert not r['correct']
for r in rows(out/'checks.csv'):
    d,m=r['depth'],r['mode']
    ix,v=data('g',d,m)
    hx,h=data('h',d,'stock' if m=='fp32' else m)
    _,a,b=np.intersect1d(ix,hx,return_indices=True)
    assert len(ix)==int(r['completed']) and len(a)==int(r['compared'])==int(r['matched'])
    assert v[a].tobytes()==h[b].tobytes()
    assert sum(v.argmax(1)==y[ix])==int(r['correct_on_completed'])
    ng+=len(ix)
if (out/'status.txt').read_text().strip()=='ok':
    modes = {'stock','bf16','fp8','e5m2','fp8_acc','e5m2_acc','fp8_block8','e5m2_block8'}
    for d in ('56','110'):
        assert {r['mode'] for r in rows(out/'accuracy.csv') if r['depth']==d} == modes | {'torch'}
        checks = [r for r in rows(out/'checks.csv') if r['depth']==d]
        assert {r['mode'] for r in checks} == modes | {'fp32'}
        assert all(int(r['matched'])==int(r['target']) for r in checks)
    assert (nh,ng)==(16000,1420)
print('Verified',nh,'host predictions,',ng,'Spike predictions.')
