"""Independent grid/probability checks, including exact ties and subnormal inputs."""
import ctypes as ct
from pathlib import Path

import ml_dtypes
import numpy as np

root=Path(__file__).resolve().parents[1]
q=ct.CDLL(str(root/'work/trends/sr.so')).quantize
q.argtypes=[ct.c_uint32,ct.c_uint32]
q.restype=ct.c_uint32
grid=np.arange(127,dtype='u1').view(ml_dtypes.float8_e4m3fn).astype('f4')
checks=0
for sign in (1,-1):
    for lo,hi in zip(grid[:-1],grid[1:]):
        for fraction in (0,.125,.5,.875,1):
            x=np.float32(sign*(lo+(hi-lo)*fraction))
            threshold=int(fraction*2**32)
            for word in {0,2**32-1,max(0,threshold-1),min(2**32-1,threshold)}:
                expected=np.float32(sign*(hi if word<threshold else lo))
                assert q(x.view('u4').item(),word)==expected.view('u4'),(x,word,expected)
                checks+=1
    for x in [2**-149,2**-42,2**-41,448,464,465,float('inf'),float('nan')]:
        v=np.float32(sign*x)
        for word in (0,1,2**32-1):
            actual=np.uint32(q(v.view('u4').item(),word)).view('f4')
            if not np.isfinite(x) or x>464:
                assert np.isnan(actual)
            elif x>=448:
                assert actual==sign*448
            else:
                assert actual==(sign*2**-9 if word<int(x*512*2**32) else 0)
            checks+=1
print(checks,'rounding checks passed')
