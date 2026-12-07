"""Recompute 1,024 binary32 results and five RISC-V flags per density, order and mode."""
import csv
import hashlib
from pathlib import Path
import ml_dtypes
import numpy as np

out=Path(__file__).resolve().parents[2]/'results/fma-optimization/main'
state=17651
def word():
    global state
    state ^= (state<<13)&0xffffffff
    state ^= state>>17
    state ^= (state<<5)&0xffffffff
    return state

a=np.empty(1024,'f4')
b=np.empty_like(a)
for i in range(len(a)):
    a[i]=(1025+word()%1700)/1024
    b[i]=(2001+word()%1600)/2048
order=np.arange(1024)
for i in range(1023,0,-1):
    j=word()%(i+1)
    order[i],order[j]=order[j],order[i]
rows=list(csv.DictReader((out/'micro.csv').open()))
cache={}
for row in rows:
    mode=row['mode']
    dtype={'bf16':ml_dtypes.bfloat16,'fp8':ml_dtypes.float8_e4m3fn}.get(mode,np.float32)
    key=(dtype,row['layout'],int(row['zeros']))
    if key not in cache:
        x=a.copy()
        idx=order if key[1]=='random' else np.arange(1024)
        x[idx[:key[2]]]=0
        # These small dyadic input products and the addend fit exactly in binary64.
        exact=x.astype(dtype).astype('f8')*b.astype(dtype).astype('f8')+1.125
        result=exact.astype('<f4')
        flags=(exact!=result.astype('f8')).astype('<u4')  # NX; all other flags clear
        cache[key]=hashlib.sha256(result.tobytes()+flags.tobytes()).hexdigest()
    assert cache[key]==row['result_flags_sha256'],row
assert len(rows)==224 and len({r['loop_inst'] for r in rows})==1
print(f'{len(rows)} runs and {len(cache)} distinct numerical cases matched independent per-lane results and flags.')
