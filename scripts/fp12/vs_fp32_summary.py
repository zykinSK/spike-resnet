"""Summarize paired times. No ratios across machines or different test runs."""
import csv
from pathlib import Path
import numpy as np
root=Path("results/fp12/vs-fp32")
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

results=[]
def compare(kind,rows,key,field,scale,unit,n):
    groups={}
    for r in rows:
        pair=groups.setdefault(int(r[key]),{})
        assert r["mode"] not in pair
        pair[r["mode"]]=float(r[field])/scale
    assert len(groups)==n
    x,y=np.array([[p["fp32"],p["xfp12"]] for p in groups.values()]).T
    ratios=x/y
    samples=np.random.default_rng(20261222).choice(ratios,(20000,n),replace=True)
    lo,hi=np.percentile(np.median(samples,axis=1),[2.5,97.5])
    result=dict(test=kind,metric=field,unit=unit,pairs=n,fp32_median=np.median(x),
                xfp12_median=np.median(y),paired_speedup=np.median(ratios),
                low95=lo,high95=hi,xfp12_faster=int(sum(x>y)))
    results.append({k:round(float(v),6) if isinstance(v,np.floating) else v for k,v in result.items()})

runs=[r for r in read("runs.csv") if r["warmup"]=="0"]
assert len(runs)==20
for i in range(10):
    pair=[r for r in runs if int(r["row"])==i]
    assert len(pair)==2 and pair[0]["index"]==pair[1]["index"] and pair[0]["mode"]==("xfp12" if i%2 else "fp32")
for field in ("wall_ns","cpu_ns"):
    compare("resnet20",runs,"row",field,1e9,"s/image",10)
loops=read("loops.csv")
for op in ("fma","load"):
    rows=[r for r in loops if r["kind"]==op and int(r["round"])>0]
    assert all(int(r["operations"])==3200000 for r in rows)
    compare(op,rows,"round","cpu_ns",3200000,"ns/op",10)
arithmetic=read("arithmetic.csv")
assert all(int(r["calls"])==475296 for r in arithmetic)
for mode in ("fp32","xfp12"):
    assert len({r["checksum"] for r in arithmetic if r["mode"]==mode})==1
compare("arithmetic",arithmetic,"round","cpu_ns",475296,"ns/call",20)
with (root/"summary.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=results[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
print((root/"summary.csv").read_text())
for mode in ("fp32","xfp12"):
    print(mode,"median instructions",np.median([int(r["inst"]) for r in runs if r["mode"]==mode]))
