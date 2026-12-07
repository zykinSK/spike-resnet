"""One local batch with an absolute deadline. Do not change the system sleep policy."""
import fcntl,os,signal,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.chdir(root)
w=Path('work/depth')
out=Path('results/resnet-depth')
lock=(w/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=int((w/'deadline').read_text())
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
python=str(root/'work/venv/bin/python')
def say(*args):
    print(time.strftime('%F %T'),*args,flush=True)
def power():
    for p in Path('/sys/class/power_supply').glob('*'):
        if (p/'capacity').exists() and (p/'status').read_text().strip()=='Discharging' and int((p/'capacity').read_text())<=35:
            return False
    return True
def report():
    if Path('scripts/resnet-depth/report.py').exists():
        rc=subprocess.run([python,'scripts/resnet-depth/report.py']).returncode
        if rc:
            say('Report error',rc)
def state(s):
    (out/'status.txt').write_text(s+'\n')
    say(s)
def batch(phases):
    procs={}
    for phase in phases:
        with (w/(phase+'.log')).open('a') as log:
            procs[phase]=subprocess.Popen([python,'-u','scripts/resnet-depth/run.py',phase],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def signal_all(sig):
        for p in procs.values():
            if p.poll() is None:
                try: os.killpg(p.pid,sig)
                except ProcessLookupError: pass
    paused=False
    last=0
    state(' + '.join(phases))
    while any(p.poll() is None for p in procs.values()):
        if time.time()>=deadline-100:
            signal_all(signal.SIGCONT)
            signal_all(signal.SIGTERM)
            for p in procs.values():
                try: p.wait(timeout=4)
                except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL)
            return 'deadline'
        if power()==paused:
            paused=not paused
            signal_all(signal.SIGSTOP if paused else signal.SIGCONT)
            state('battery pause' if paused else ' + '.join(phases))
        if time.time()-last>=120 and 'timing' not in phases:
            report()
            last=time.time()
        time.sleep(5)
    failed=[k for k,p in procs.items() if p.returncode]
    if failed:
        say('Failed',failed)
        return 'error'
    return 'ok'
result='ok'
for phases in [('host','pilot'),('timing',),('extend',)]:
    if time.time()>=deadline-100:
        result='deadline'
        break
    result=batch(phases)
    report()
    if result!='ok':
        break
state(result)
report()
if result!='error':
    (w/'finished').touch()
    subprocess.run(['make','package'],check=True)
sys.exit(int(result=='error'))
