"""Freeze an independent balanced CIFAR-10 sample and build the guest outside work/build."""
import csv, hashlib, io, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch

root=Path(__file__).resolve().parents[2]
os.chdir(root)
w=Path('work/k1000')
out=Path('results/resnet-1000')
for p in (w,out/"logits"):
    p.mkdir(exist_ok=True,parents=True)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert digest('work/data/test.parquet')=='841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'
previous=np.concatenate([np.load('results/'+p+'.npz')['indices'] for p in
    ['fp8-accumulation/selection-logits','fp8-accumulation/holdout-logits','mxfp4/holdout-logits']])
assert len(np.unique(previous))==500
t=pq.read_table('work/data/test.parquet')
labels=np.asarray(t['label'])
available=~np.isin(np.arange(len(labels)),previous)
seed=20261205
rng=np.random.default_rng(seed)
ids=np.stack([rng.choice(np.flatnonzero(available & (labels==c)),100,replace=False)
              for c in range(10)]).T.ravel()
y=labels[ids]
assert len(np.unique(ids))==1000 and available[ids].all() and np.all(np.bincount(y)==100)
sample='index,label\n'+''.join(f'{i},{c}\n' for i,c in zip(ids,y))
if (out/'sample.csv').exists():
    assert (out/'sample.csv').read_text()==sample
(out/'sample.csv').write_text(sample)
x=np.stack([np.asarray(Image.open(io.BytesIO(t['img'][int(i)].as_py()['bytes'])).convert('RGB')).transpose(2,0,1) for i in ids])
x=np.ascontiguousarray((x.astype('f4')/255-np.array([.485,.456,.406],'f4')[:,None,None])/np.array([.229,.224,.225],'f4')[:,None,None])
x.tofile(w/'images.bin')
sys.path.insert(0,str(root/'work/data'))
from resnet import resnet20
torch.set_num_threads(1)
model=resnet20().eval()
params=torch.load('work/data/resnet20.th',map_location='cpu',weights_only=True)['state_dict']
model.load_state_dict({k.removeprefix('module.'):v for k,v in params.items()})
with torch.no_grad():
    ref=np.concatenate([model(b).numpy() for b in torch.from_numpy(x).split(25)])
np.save(out/'logits/pytorch.npy',ref)
print('PyTorch',sum(ref.argmax(1)==y),'/ 1000',flush=True)
(w/'dataset.h').write_text('#define IMAGE_COUNT 1000\n')
(w/'blobs.S').write_text(Path('work/build/blobs.S').read_text().replace('work/build/images.bin','work/k1000/images.bin'))
os.environ['PATH']=str(root/'work/tools/usr/bin')+':'+os.environ['PATH']
for name,opts in [('network',[]),('ordered',['-DORDERED_FMA']),('block8',['-DORDERED_FMA','-DBLOCK_SIZE=8'])]:
    subprocess.run(['riscv64-unknown-elf-gcc','-B'+str(root/'work/tools/usr/lib/riscv64-unknown-elf/bin')+'/',
        '-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax','-O3',
        '-ffp-contract=fast','-ffreestanding','-nostdlib','-DRANGE_INPUT',*opts,'-Iwork/k1000','-T','src/guest/link.ld',
        'src/guest/start.S','src/guest/network.c',w/'blobs.S','-o',w/(name+'.elf')],check=True)
files=['work/build/spike-stock','work/build/spike-approx','work/build/weights.bin','work/data/test.parquet',
       'work/data/resnet20.th','results/resnet-1000/sample.csv','work/k1000/images.bin']+['work/k1000/'+k+'.elf' for k in ('network','ordered','block8')]
meta=dict(seed=seed,excluded=len(previous),sha256={p:digest(p) for p in files})
(out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
