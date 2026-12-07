"""Time stochastic and nearest rounding on the same guest loop."""
import csv
import hashlib
import os
import struct
import subprocess
import time
from pathlib import Path


def measure(prefix='fp8', destination='stochastic-rounding/sr-spike-time.csv'):
    root = Path(__file__).resolve().parents[2]
    work = root / "work/trends"
    out = root / "results" / destination
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH=str(root / "work/tools/usr/bin") + ":" + os.environ["PATH"])
    seen = {}
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['pair','mode','seconds','loop_inst','sha256'])
        for pair in range(9):
            order=[prefix+'_acc',prefix+'_sr']
            if pair%2: order.reverse()
            for mode in order:
                start=time.perf_counter()
                data=subprocess.check_output([work/'spike-sr','--isa=rv64gc','-m32',root/'work/build/fma-study.elf','512','random'],
                    env=dict(env,SPIKE_APPROX_FMA=mode,SPIKE_SR_SEED='0'))
                elapsed=time.perf_counter()-start
                assert len(data)==8200 and seen.setdefault(mode,data)==data
                if pair:
                    writer.writerow([pair,mode,elapsed,struct.unpack('<Q',data[:8])[0],hashlib.sha256(data).hexdigest()])


if __name__ == "__main__":
    measure()
