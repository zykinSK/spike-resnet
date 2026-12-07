"""Run the priority experiments in stages. Complete batches survive interruptions."""
import concurrent.futures as cf
import csv,hashlib,json,multiprocessing as mp,os,random,runpy,subprocess,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mxfp4"))
from mxfp4_codec import pack,unpack,bf16

root=Path(__file__).resolve().parents[2]
os.chdir(root)
w=Path('work/depth')
out=Path('results/resnet-depth')
depths=(56,110)
modes=('stock','bf16','fp8','e5m2','mx_bf','first_last','fp8_acc','e5m2_acc','fp8_block8','e5m2_block8')
guest=('stock','bf16','fp8','e5m2','fp8_acc','e5m2_acc','fp32')
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
deadline=int((w/'deadline').read_text()) if (w/'deadline').exists() else 0
def remaining():
    return deadline-time.time()-90
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(p)
def say(*args):
    print(time.strftime('%F %T'),*args,flush=True)
cache={}
class Formats:
    def __init__(self,d,m):
        self.d,self.m=d,m
    def prepare(self,i,k,x):
        if self.m=='stock':
            return np.ascontiguousarray(k),np.ascontiguousarray(x)
        if (self.d,i) not in cache:
            cache[self.d,i]=(unpack(pack(k),k.shape[1]),bf16(k))
        wide=self.m=='bf16' or (self.m=='first_last' and i in (0,self.d-1))
        return cache[self.d,i][int(wide)],bf16(x)

def host_task(job):
    d,m,i=job
    p=w/f'h-{d}-{m}-{i:04d}.bin'
    if p.exists() or remaining()<=0:
        return
    api=apis[m.startswith('e5')]
    special=m in ('stock','bf16','mx_bf','first_last')
    narrow=m.endswith(('_acc','_block8'))
    counts=dict.fromkeys([0,1,2,3,4,"joins"],0)
    v=api['network'](images[i:i+10],narrow,block_size=8 if m.endswith('_block8') else None,
        formats=Formats(d,m) if special else None,blocks_per_stage=(d-2)//6,parameters=params[d],counts=counts)[int(narrow)]
    assert sum(counts[g] for g in range(5))==meta['models'][str(d)]['fma']
    assert v.shape==(10,10) and np.isfinite(v).all(),job
    atomic(p,v.astype('<f4').tobytes())

def host():
    global apis,images,params,meta
    meta=json.loads((out/'manifest.json').read_text())
    images=np.fromfile('work/k1000/images.bin','<f4').reshape(1000,3,32,32)
    params={d:np.fromfile(w/str(d)/'weights.bin','<f4') for d in depths}
    apis=[runpy.run_path('scripts/accumulation/layer_precision.py',init_globals={'USE_E5M2':e,'LIB_DIR':w}) for e in (False,True)]
    # First produce independent references for all guest smoke tests.
    jobs=[(d,m,0) for m in modes for d in depths]+[(d,m,i) for m in modes for i in range(10,1000,10) for d in depths]
    with mp.get_context('fork').Pool(4) as pool:
        for j,_ in enumerate(pool.imap(host_task,jobs),1):
            if j%50==0:
                say('host batches',j,len(jobs))
            if remaining()<=0:
                break

def command(d,m,start,count,exe=None):
    base=Path('work/k1000') if d==20 else w/str(d)
    elf=base/('block8.elf' if m.endswith('_block8') else 'network.elf')
    exe=exe or 'work/build/spike-'+('stock' if m=='stock' else 'approx')
    flag=m.replace('_block8','_acc')
    return [exe,'--isa=rv64gc','-m32',elf,str(count),str(start)],dict(env,SPIKE_APPROX_FMA=flag)
def reference(d,m,i):
    m='stock' if m=='fp32' else m
    if d==20:
        return np.load('results/resnet-1000/logits/host/stock.npy')[i].tobytes()
    p=w/f'h-{d}-{m}-{i//10*10:04d}.bin'
    return p.read_bytes()[40*(i%10):40*(i%10+1)] if p.exists() else None

def guest_task(job):
    d,m,i,count=job
    p=w/f'g-{d}-{m}-{i:04d}.bin'
    raw=p.read_bytes() if p.exists() else b''
    assert len(raw)%40==0 and len(raw)<=count*40
    n=len(raw)//40
    if n==count or remaining()<=0:
        return
    cmd,runenv=command(d,m,i+n,count-n)
    with subprocess.Popen(cmd,env=runenv,stdout=subprocess.PIPE) as proc:
        for j in range(n,count):
            v=proc.stdout.read(40)
            assert len(v)==40 and np.isfinite(np.frombuffer(v,'<f4')).all(),job
            ref=reference(d,m,i+j)
            assert ref is None or ref==v,(job,j)
            raw+=v
            atomic(p,raw)
        assert not proc.stdout.read() and proc.wait()==0
    say('Spike',d,m,i,count)

def guests(phase):
    if phase=='pilot':
        jobs=[(d,m,0,5) for m in (*guest,'fp8_block8','e5m2_block8') for d in depths]
        workers=2
    else:
        # Complete each balanced 10-image prefix for both models before expanding.
        jobs=[(d,m,i,5) for i in range(5,100,5) for m in guest for d in depths]
        workers=4
    with cf.ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(guest_task,jobs):
            pass

def timing():
    import signal
    resumed=[]
    signal.signal(signal.SIGCONT,lambda *_: resumed.append(True))
    def supply():
        return ','.join(p.read_text().strip() for p in sorted(Path('/sys/class/power_supply').glob('*/online'))) or 'unknown'
    def suspended():
        return time.clock_gettime(time.CLOCK_BOOTTIME)-time.monotonic()
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    rng=random.Random(20261206)
    p=out/'timing.csv'
    prev=list(csv.DictReader(p.open())) if p.exists() else []
    done={(int(r['round']),int(r['depth']),r['build']) for r in prev}
    with p.open('a',newline='') as f:
        writer=csv.writer(f)
        if not prev:
            writer.writerow(['round','depth','build','position','cpu','seconds','sha256','utc','power_online'])
        for r in range(5):
            order=[20,56,110]
            rng.shuffle(order)
            for d in order:
                builds=['baseline','zero']
                if (r+d//2)%2:
                    builds.reverse()
                for pos,b in enumerate(builds):
                    if (r,d,b) in done:
                        continue
                    if remaining()<=0:
                        return
                    cmd,runenv=command(d,'stock',0,1,'work/extensions/spike-'+b)
                    while True:
                        if remaining()<=0:
                            return
                        resumed.clear()
                        power=supply()
                        sleep_before=suspended()
                        start=time.perf_counter()
                        raw=subprocess.check_output(cmd,env=runenv,timeout=max(1,remaining()))
                        elapsed=time.perf_counter()-start
                        if not resumed and abs(suspended()-sleep_before)<0.5 and supply()==power:
                            break
                        say('Discard interrupted timing and retry',r,d,b,elapsed)
                    assert raw==reference(d,'stock',0),(d,b)
                    writer.writerow([r,d,b,pos,cpu,elapsed,hashlib.sha256(raw).hexdigest(),time.strftime('%FT%TZ',time.gmtime()),power])
                    f.flush()
                    say('timing',r,d,b,elapsed)
if __name__=='__main__':
    meta=json.loads((out/'manifest.json').read_text())
    for p,h in meta['files'].items():
        assert sha(p)==h,p
    for d in depths:
        model=meta['models'][str(d)]
        assert sha(w/str(d)/'weights.bin')==model['weights']
        for k,h in model['elf'].items():
            assert sha(w/str(d)/(k+'.elf'))==h
    phase=sys.argv[1]
    assert remaining()>0,'Time limit reached'
    if phase=='host':
        host()
    elif phase=='timing':
        timing()
    elif phase in ('pilot','extend'):
        guests(phase)
    else:
        raise ValueError(phase)
