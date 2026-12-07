"""Compare E5M2 to ml_dtypes, including every midpoint and both neighboring FP32 values."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import ml_dtypes as ml
import numpy as np

root=Path(__file__).resolve().parents[1]
os.chdir(root)
Path('work/e5').mkdir(parents=True,exist_ok=True)
out=Path('results/e5m2')
out.mkdir(parents=True,exist_ok=True)
subprocess.run(['g++','-std=c++11','-O2','-shared','-fPIC','tests/e5-rounding.cpp','-o','work/e5/check.so'],check=True)
lib=ct.CDLL(str(root/'work/e5/check.so'))
lib.nearest.argtypes=[np.ctypeslib.ndpointer(dtype='u4',flags='C_CONTIGUOUS'),ct.c_uint]
lib.nearest.restype=None
lib.stochastic.argtypes=[ct.c_uint32,ct.c_uint32]
lib.stochastic.restype=ct.c_uint32
grid=np.arange(124,dtype='u1').view(ml.float8_e5m2).astype('f4')
assert grid[-1]==57344
mid=np.r_[(grid[1:]+grid[:-1])/2,np.float32(61440)].view('u4')
edge=np.r_[grid.view('u4'),mid-1,mid,mid+1,np.array([0x7f800000,0x7fc00001,0x7f800001],dtype='u4')]
upper=np.arange(65536,dtype='u4')<<16
half=upper+0x8000
bits=np.unique(np.concatenate([edge,edge|0x80000000,upper,half-1,half,half+1,
    np.random.default_rng(2026).integers(0,2**32,100000,dtype='u4')])).astype('u4')
got=bits.copy()
lib.nearest(got,len(bits))
with np.errstate(all='ignore'):
    ref=bits.view('f4').astype(ml.float8_e5m2).astype('f4')
np.testing.assert_array_equal(np.isnan(got.view('f4')),np.isnan(ref))
keep=~np.isnan(ref)
np.testing.assert_array_equal(got[keep],ref.view('u4')[keep])
n=0
for sign in (1,-1):
    for lo,hi in zip(grid,grid[1:]):
        for frac in (0,.125,.5,.875,1):
            x=np.float32(sign*(lo+(hi-lo)*frac))
            threshold=int(frac*2**32)
            for word in {0,max(0,threshold-1),min(threshold,2**32-1),2**32-1}:
                expected=np.float32(sign*(hi if word<threshold else lo))
                assert lib.stochastic(x.view('u4').item(),word)==expected.view('u4').item()
                n+=1
    for x in [2**-149,2**-49,2**-48,57344,60000,61440,float('inf'),float('nan')]:
        value=np.float32(sign*x)
        for word in (0,1,2**32-1):
            actual=np.uint32(lib.stochastic(value.view('u4').item(),word)).view('f4')
            if np.isnan(x):
                assert np.isnan(actual)
            elif x>=57344:
                assert actual==sign*(57344 if x<61440 else np.inf)
            else:
                assert actual==sign*(2**-16 if word<int(x*2**48) else 0)
            n+=1
report=dict(nearest_inputs=len(bits),stochastic_checks=n,reference='ml_dtypes '+ml.__version__)
print(report)
(out/'rounding.json').write_text(json.dumps(report,indent=2)+'\n')
