"""Run the same guest in seven modes, checkpointing completed images in batches of ten."""
import argparse, concurrent.futures as cf, fcntl, hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
os.chdir(root)
out=Path('results/resnet-1000')
w=Path('work/k1000')
modes=['stock','fp32','bf16','fp8','fp8_acc','e5m2','e5m2_acc']
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def batch(job):
    mode,start=job
    p=cache/f'{mode}-{start:04d}.bin'
    data=p.read_bytes() if p.exists() else b''
    assert len(data)%40==0 and len(data)<=400
    n=len(data)//40
    if n<10:
        exe='work/build/spike-stock' if mode=='stock' else 'work/build/spike-approx'
        cmd=[exe,'--isa=rv64gc','-m32',w/'network.elf',str(10-n),str(start+n)]
        with subprocess.Popen(cmd,env=dict(env,SPIKE_APPROX_FMA=mode),stdout=subprocess.PIPE) as proc:
            for i in range(n,10):
                row=proc.stdout.read(40)
                assert len(row)==40 and np.isfinite(np.frombuffer(row,'<f4')).all(),(mode,start+i)
                data+=row
                tmp=p.with_suffix('.tmp')
                tmp.write_bytes(data)
                tmp.replace(p)
            assert not proc.stdout.read() and proc.wait()==0
        print(time.strftime('%F %T'),mode,start+10,flush=True)
    return mode

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    lock=(w/'guest.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta=json.loads((out/'manifest.json').read_text())
    for p,h in meta['sha256'].items():
        assert digest(p)==h,p
    cache=w/('guest-'+digest(out/'manifest.json')[:16])
    cache.mkdir(exist_ok=True)
    jobs=[(m,i) for i in range(0,1000,10) for m in modes]
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for mode in pool.map(batch,jobs):
            pass
    logits = out/'logits/spike'
    logits.mkdir(parents=True,exist_ok=True)
    for m in modes:
        raw=b''.join((cache/f'{m}-{i:04d}.bin').read_bytes() for i in range(0,1000,10))
        v=np.frombuffer(raw,'<f4').reshape(1000,10)
        assert np.isfinite(v).all()
        tmp=w/('spike-'+m+'.npy')
        np.save(tmp,v)
        tmp.replace(logits/(m+'.npy'))
    assert np.load(logits/'stock.npy').tobytes()==np.load(logits/'fp32.npy').tobytes()
    print('7000 Spike classifications complete',flush=True)
