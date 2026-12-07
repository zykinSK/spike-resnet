"""Capture model outputs separately from serial timing. No cached inputs on a normal rerun."""
import argparse
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[2]
work=root/'work/e5'
work.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])

def collect(mode,seed,n,elf,key):
    print(key,n,flush=True)
    raw=subprocess.check_output([root/'work/trends/spike-sr','--isa=rv64gc','-m32',root/elf,str(n)],
                                env=dict(env,SPIKE_APPROX_FMA=mode,SPIKE_SR_SEED=str(seed)))
    assert len(raw)==40*n
    (work/(key+'.bin')).write_bytes(raw)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['regular','stochastic','all'],default='all',nargs='?')
    part=parser.parse_args().part
    if part!='stochastic':
        for mode in ('e5m2','e5m2_acc'):
            collect(mode,0,30,'work/build/network.elf',mode)
    if part!='regular':
        for seed in range(5):
            collect('e5m2_sr',seed,2 if seed==0 else 1,'work/trends/ordered.elf','seed'+str(seed))
