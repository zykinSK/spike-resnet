"""Compare block sizes and residual groups on 100 images, then lock winners for a disjoint test."""
import csv
import io
import runpy
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

api = runpy.run_path(str(Path(__file__).with_name("layer_precision.py")))
root, network = api["root"], api["network"]
out = root / "results/fp8-accumulation"
out.mkdir(exist_ok=True)
original = np.load(root / "results/fp8-accumulation/layer-precision/logits.npz")
# Validate tail, bias, and each partial sum against scalar E4M3FN arithmetic.
import ml_dtypes
rng = np.random.default_rng(530)
x = api["operands"](rng.normal(size=(35,4)).astype("f4"))
w = api["operands"](rng.normal(size=(2,35)).astype("f4"))
bias = np.array([0.117,-0.359],dtype="f4")
for k in (4,8,16,32):
    got = np.empty((2,4),dtype="f4")
    api["blocked"](x,w,bias,2,35,4,k,got)
    check=np.broadcast_to(bias[:,None],got.shape).copy()
    for start in range(0,35,k):
        part=np.zeros_like(check)
        for t in range(start,min(start+k,35)):
            part=api["operands"](w[:,t,None]*x[t]+part)
        check += part
    np.testing.assert_array_equal(got.view("u4"),check.view("u4"))

def evaluate(name, images):
    block = int(name[5:]) if name.startswith("block") else None
    group = int(name[-1]) if name.startswith("group") else None
    wide = name == "wide"
    outputs=[]
    counts=Counter()
    for start in range(0,len(images),5):
        values=network(images[start:start+5],not wide,group,block,counts if start==0 else None)
        outputs.append(values[0 if wide else 1])
    logits=np.concatenate(outputs)
    assert np.isfinite(logits).all()
    return logits,counts

def run(split,images,labels,ids,names):
    logits={}
    rows=[]
    for name in names:
        a,counts=evaluate(name,images)
        logits[name]=a
        if split=="selection" and name in ("wide","narrow"):
            reference=original["wide_wide" if name=="wide" else "narrow_narrow"]
            np.testing.assert_array_equal(a.view("u4"),reference.view("u4"))
            spike_mode = "fp8" if name == "wide" else "fp8_acc"
            spike = np.load(root / f"results/formats/{spike_mode}-logits.npy")
            np.testing.assert_array_equal(a[:len(spike)].view("u4"), spike.view("u4"))
        total=sum(counts[g] for g in range(5))
        wide_fmas = total if name=="wide" else counts[int(name[-1])] if name.startswith("group") else 0
        row=dict(split=split,mode=name,n=len(ids),correct=int(sum(a.argmax(1)==labels)),
                 changed_vs_wide=int(sum(a.argmax(1)!=logits['wide'].argmax(1))),
                 fmas_per_image=total,fp32_acc_fmas=wide_fmas,fp32_block_adds=counts["joins"])
        print(row,flush=True)
        rows.append(row)
    np.savez_compressed(out/f"{split}-logits.npz", indices=ids,labels=labels,**logits)
    return rows

names=["wide","narrow",*[f"block{k}" for k in (4,8,16,32)],*[f"group{i}" for i in (1,2,3)]]
rows=run("selection",api["images"],api["labels"],api["indices"],names)
def choose(prefix,cost):
    candidates=[r for r in rows if r["mode"].startswith(prefix)]
    return min(candidates,key=lambda r:(-r["correct"],r[cost],r["mode"]))["mode"]
winners=[choose("block","fp32_block_adds"),choose("group","fp32_acc_fmas")]
(out/"selected.txt").write_text("Selection rule: highest correct count, then fewer wide operations in the family, then mode name.\n"+" ".join(winners)+"\n")
table=pq.read_table(root/"work/data/test.parquet")
all_labels=np.asarray(table["label"])
available=~np.isin(np.arange(len(all_labels)),api["indices"])
rng=np.random.default_rng(20261130)
ids=np.stack([rng.choice(np.flatnonzero(available & (all_labels==c)),20,replace=False) for c in range(10)]).T.ravel()
assert len(np.unique(ids))==200 and not np.intersect1d(ids,api["indices"]).size
raw=[np.asarray(Image.open(io.BytesIO(table["img"][int(i)].as_py()["bytes"])).convert("RGB")).transpose(2,0,1) for i in ids]
images=np.asarray(raw,dtype="f4")/255
mean=np.array([.485,.456,.406],dtype="f4").reshape(3,1,1)
std=np.array([.229,.224,.225],dtype="f4").reshape(3,1,1)
rows+=run("holdout",np.ascontiguousarray((images-mean)/std),all_labels[ids],ids,["wide","narrow",*winners])
with (out/"precision.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
