"""Balanced, paired wall-clock measurements on the same ELF and three distinct images."""
import csv
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[2]
out=root/"results/fma-optimization/pilot"
env=dict(os.environ,PATH=f"{root}/work/tools/usr/bin:{os.environ['PATH']}")
guest=root/"work/build/network.elf"
reference=np.load(root/"results/formats/stock-logits.npy")[:3].view("<u4")
order=[("baseline","zero"),("zero","baseline")]*3
random.Random(20261130).shuffle(order)
with (out/"spike-timing.csv").open("w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["pair","position","mode","images","total_seconds","first_image_s","second_image_s","third_image_s"])
    for pair,modes in enumerate([("baseline","zero"),*order]):
        for pos,mode in enumerate(modes,1):
            command=[root/f"work/extensions/spike-{mode}","--isa=rv64gc","-m32",guest,"3"]
            clock=[time.perf_counter()]
            with subprocess.Popen(command,stdout=subprocess.PIPE,env=env) as proc:
                for expected in reference:
                    data=proc.stdout.read(40)
                    clock.append(time.perf_counter())
                    np.testing.assert_array_equal(np.frombuffer(data,"<u4"),expected)
                assert proc.stdout.read()==b"" and proc.wait()==0
            total=time.perf_counter()-clock[0]
            if pair:
                writer.writerow([pair,pos,mode,3,total,*np.diff(clock)])
                f.flush()
            print(pair,mode,total,flush=True)
