"""Independent CPU replay. Keep frozen block sizes and mixed-precision policies."""
import argparse, ctypes as ct, fcntl, hashlib, json, multiprocessing as mp, os, runpy, subprocess, time
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mxfp4"))
from mxfp4_codec import pack,unpack,bf16

root=Path(__file__).resolve().parents[2]
os.chdir(root)
out=Path('results/resnet-1000')
w=Path('work/k1000')
names=['stem']+[f'group{g}.block{b}.conv{c}' for g in (1,2,3) for b in (1,2,3) for c in (1,2)]+['classifier']
chosen=json.loads(Path('results/mxfp4/policy.json').read_text())['selected']
weights={'bf16':set(range(20)),'mx_bf':set(),'first_last':{0,19},
         'budget':{names.index(k) for k in chosen},'bf_mx':set(range(20)),'mx_mx':set()}
normal=['stock','bf16','fp8','e5m2','fp8_acc','e5m2_acc','fp8_block8','e5m2_block8']
modes=normal+['first_last','mx_bf','budget','fp8_group3','e5m2_group2','e5m2_group3']+[
    fmt+'_sr'+str(s) for s in range(5) for fmt in ('fp8','e5m2')]+['bf_mx','mx_mx']
cached={}
class Prepare:
    def __init__(self,mode):
        self.mode=mode
    def prepare(self,i,k,x):
        if self.mode=='stock':
            return np.ascontiguousarray(k),np.ascontiguousarray(x)
        if i not in cached:
            cached[i]=(unpack(pack(k),k.shape[1]),bf16(k))
        if self.mode in ('bf_mx','mx_mx'):
            x=unpack(pack(np.ascontiguousarray(x.T)),x.shape[0]).T
        else:
            x=bf16(x)
        return cached[i][int(i in weights[self.mode])],x

class Replay:
    def __init__(self,fmt,seed,start):
        self.acc=libs[fmt].accumulate_sr
        self.seed=seed
        self.offset=start*40551040
    def __call__(self,x,k,b,c,t,n,sums):
        self.acc(x,k,b,c,t,n,self.seed,self.offset,sums)
        self.offset+=c*t*n

def compute(mode,x,start):
    net=apis[mode.startswith('e5m2')]['network']
    if mode=='stock' or mode in weights:
        return net(x,False,formats=Prepare(mode))[0]
    if '_sr' in mode:
        fmt,seed=mode.split('_sr')
        sr=Replay(fmt,int(seed),start)
        v=np.concatenate([net(img[None],True,custom_accumulate=sr)[0] for img in x])
        assert sr.offset==(start+len(x))*40551040
        return v
    group=int(mode[-1]) if '_group' in mode else None
    block=8 if mode.endswith('block8') else None
    narrow='_' in mode
    return net(x,narrow,group,block)[int(narrow)]

def job(arg):
    mode,start=arg
    path=cache/f'{mode}-{start:04d}.npy'
    if not path.exists():
        v=compute(mode,images[start:start+10],start)
        assert v.shape==(10,10) and np.isfinite(v).all(),(mode,start)
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,v)
        tmp.replace(path)
    return mode,start

def main():
    global apis,libs,images,cache
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    lock=(w/'host.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=['scripts/resnet-1000/run_host.py','scripts/accumulation/layer_precision.py','scripts/mxfp4/mxfp4_codec.py','src/host/layer-precision.cpp',
           'src/host/stochastic.cpp','src/spike/rounding.h','src/spike/stochastic.h','results/mxfp4/policy.json',
           'work/build/weights.bin','work/k1000/images.bin','results/resnet-1000/sample.csv']
    key=hashlib.sha256(b''.join(hashlib.sha256(Path(p).read_bytes()).digest() for p in files)).hexdigest()
    cache=w/('host-'+key[:16])
    cache.mkdir(exist_ok=True)
    (w/'host-cache.txt').write_text(cache.name)
    images=np.fromfile(w/'images.bin','<f4').reshape(1000,3,32,32)
    labels=np.loadtxt(out/'sample.csv',delimiter=',',skiprows=1,dtype=int)[:,1]
    apis=[runpy.run_path('scripts/accumulation/layer_precision.py',init_globals={'USE_E5M2':e}) for e in (False,True)]
    libs={}
    arr=np.ctypeslib.ndpointer(dtype='f4',flags='C_CONTIGUOUS')
    for fmt in ('fp8','e5m2'):
        so=w/(fmt+'.so')
        subprocess.run(['g++','-O3','-march=native','-std=c++11','-shared','-fPIC',*(['-DUSE_E5M2'] if fmt=='e5m2' else []),'src/host/stochastic.cpp','-o',so],check=True)
        lib=libs[fmt]=ct.CDLL(str(so.resolve()))
        lib.accumulate_sr.argtypes=[arr,arr,arr,ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,arr]
        lib.accumulate_sr.restype=None
    # Replay a previously verified image, including the exact stochastic stream.
    x=apis[0]['images'][:1]
    for mode in normal+['fp8_sr0','e5m2_sr0']:
        if '_block' in mode:
            p='e5m2/selection' if mode.startswith('e5') else 'fp8-accumulation/selection-logits'
            ref=np.load('results/'+p+'.npz')['block8']
        elif '_sr' in mode:
            p='e5m2/sr' if mode.startswith('e5') else 'stochastic-rounding/sr-logits'
            ref=np.load('results/'+p+'.npz')['seed0']
        elif mode.startswith('e5'):
            ref=np.load('results/e5m2/guest.npz')[mode]
        else:
            ref=np.load('results/formats/'+mode+'-logits.npy')
        assert compute(mode,x,0).tobytes()==ref[:1].tobytes(),mode
    print('Previous reference matched',flush=True)
    logits = out/'logits/host'
    logits.mkdir(parents=True,exist_ok=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for m,i in pool.imap(job,[(m,i) for m in modes for i in range(0,1000,10)],chunksize=1):
            if i==990:
                v=np.concatenate([np.load(cache/f'{m}-{j:04d}.npy') for j in range(0,1000,10)])
                assert v.shape==(1000,10) and np.isfinite(v).all()
                tmp=w/('host-'+m+'.npy')
                np.save(tmp,v)
                tmp.replace(logits/(m+'.npy'))
                print(time.strftime('%F %T'),m,int(sum(v.argmax(1)==labels)),flush=True)

if __name__=='__main__':
    main()
