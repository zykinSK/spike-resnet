"""Check the mixed-precision reduction against an independent reference in a real Spike run."""
import csv
import os
import subprocess
from pathlib import Path
import numpy as np
from ml_dtypes import float8_e4m3fn as fp8

root=Path(__file__).resolve().parents[1]
subprocess.run([root/"scripts/build/build-guest.sh","block-check"],check=True)
env=dict(os.environ,PATH=f"{root}/work/tools/usr/bin:{os.environ['PATH']}",SPIKE_APPROX_FMA="fp8_acc")
data=subprocess.check_output([root/"work/build/spike-approx","--isa=rv64gc","-m32",root/"work/build/block-check.elf"],env=env)
got=np.frombuffer(data,dtype="<f4")
expected=[]
for k in (4,8,16,32):
    total=np.float32(0.1171875)
    for start in range(0,35,k):
        partial=np.float32(0)
        for i in range(start,min(35,start+k)):
            a=np.float32(fp8(((i*31)%97-48)/64))
            b=np.float32(fp8(((i*17)%53-26)/32))
            partial=np.float32(fp8(a*b+partial))
        total+=partial
    expected.append(total)
np.testing.assert_array_equal(got.view("u4"),np.array(expected).view("u4"))
with (root/"results/fp8-accumulation/block-guest.csv").open("w",newline="") as f:
    writer=csv.writer(f);writer.writerow(["K","terms","bias","spike","reference"])
    writer.writerows(zip((4,8,16,32),[35]*4,[0.1171875]*4,got,expected))
