import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/mxfp4"))
import numpy as np
from mxfp4_codec import pack,unpack,LEVELS

rng=np.random.default_rng(37)
# Independent nearest-neighbour reference; even code breaks ties.
for k in (1,27,32,33,144,576):
    rows=rng.normal(size=(10,k)).astype('f4')
    rows[0]=0; rows[1]*=np.float32(2**-40)
    packed=pack(rows)
    for i,row in enumerate(rows):
        for j in range(0,k,32):
            chunk=row[j:j+32].astype('f8')
            maximum=max(abs(chunk))
            e=max(-127,min(127,int(np.floor(np.log2(maximum)))-2)) if maximum else -127
            block=packed[i,j//32]
            assert int(block[0])==e+127
            for t,v in enumerate(chunk):
                normalized=abs(v)/(2.**e)
                code=min(range(8),key=lambda c:(abs(float(LEVELS[c])-normalized),c%2))
                if np.signbit(v): code+=8
                assert (int(block[1+t//2])>>(4*(t%2)))&15 ==code
            for t in range(len(chunk),32):
                assert ((int(block[1+t//2])>>(4*(t%2)))&15)==0
a=np.zeros((1,32),'f4');a[0,:16]=LEVELS
np.testing.assert_array_equal(unpack(pack(a),32).view('u4'),a.view('u4'))
a[0,:8]=[.25,.75,1.25,1.75,2.5,3.5,5,7.9]
np.testing.assert_array_equal(unpack(pack(a),32)[0,:8],[0,1,1,2,2,4,4,6])
print("PASS: scale, all 16 encodings, ties, saturation, signed zero and tails")
