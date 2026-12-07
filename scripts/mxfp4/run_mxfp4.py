"""Compare operand formats and select whole BF16 layers with a hard 20%-of-weights budget."""
import csv
import io
import json
import runpy
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from mxfp4_codec import pack, unpack, bf16

root=Path(__file__).resolve().parents[2]
api=runpy.run_path(str(root/"scripts/accumulation/layer_precision.py"))
out=root/"results/mxfp4"
work=root/"work/mxfp4"
out.mkdir(exist_ok=True); work.mkdir(exist_ok=True)
names=["stem"]+[f"group{g}.block{b}.conv{c}" for g in range(1,4) for b in range(1,4) for c in (1,2)]+["classifier"]
all_layers=frozenset(range(len(names)))
cache={}
layer_rows=[]
zero_rows=[]

def csv_out(name,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)

class Formats:
    def __init__(self,wide,activation,collect,capture):
        self.wide=wide; self.activation=activation; self.collect=collect
        self.counts=Counter(); self.capture=capture

    def prepare(self,index,w,x):
        if index not in cache:
            buf=pack(w)
            cache[index]=(unpack(buf,w.shape[1]),bf16(w),buf)
            layer_rows.append(dict(layer=names[index],weights=w.size,bias_values=len(w),
                                   mx_bytes=buf.nbytes,bf_bytes=w.size*2,
                                   weight_nonzero=int(np.count_nonzero(w)),
                                   mx_weight_to_zero=int(np.count_nonzero((w!=0)&(cache[index][0]==0))),
                                   bf_weight_to_zero=int(np.count_nonzero((w!=0)&(cache[index][1]==0)))))
        if self.activation=="bf":
            xq=bf16(x)
        else:
            rows=np.ascontiguousarray(x.T)
            xq=unpack(pack(rows),x.shape[0]).T
        if self.collect:
            self.counts[index,"nonzero"]+=np.count_nonzero(x)
            self.counts[index,"lost"]+=np.count_nonzero((x!=0)&(xq==0))
        weights=cache[index][int(index in self.wide)]
        if self.capture and index==1:
            # First output site dimension is batch-major. Use the first real image.
            sites=32*32; patches=np.ascontiguousarray(xq[:,:sites])
            bias=api["flat"][16*27+16+w.size:16*27+16+w.size+len(w)]
            expected=np.empty((len(w),sites),np.float32)
            api["accumulate"](patches,weights,bias,len(w),w.shape[1],sites,False,expected)
            for label,array in (("packed",cache[index][2]),("patches",patches),("bias",bias),("expected",expected)):
                array.tofile(work/f"{label}.bin")
            self.capture=False
        return weights,xq

def evaluate(images,wide,act,tag,collect=False,capture=False):
    formats=Formats(wide,act,collect,capture)
    results=[api["network"](images[i:i+5],False,formats=formats)[0] for i in range(0,len(images),5)]
    if collect:
        for i in range(20):
            row=layer_rows[i];wformat="bf" if i in wide else "mx"
            zero_rows.append(dict(mode=tag,layer=names[i],nonzero_weights=row["weight_nonzero"],
                                  weights_to_zero=row[wformat+"_weight_to_zero"],
                                  nonzero_activation_operands=formats.counts[i,"nonzero"],
                                  activation_operands_to_zero=formats.counts[i,"lost"]))
    ans=np.concatenate(results)
    assert ans.shape==(len(images),10) and np.isfinite(ans).all()
    return ans

ref=api["ref"]; selection_labels=api["labels"]; images=api["images"]
base=evaluate(images,set(),"bf","mx_bf",capture=True)
base_pred=base.argmax(1)
before=base_pred==selection_labels
trials=[]
for i,name in enumerate(names):
    logits=evaluate(images,{i},"bf",name)
    ok=logits.argmax(1)==selection_labels
    layer=layer_rows[i]
    row=dict(layer=name,weights=layer["weights"],extra_bytes=layer["bf_bytes"]-layer["mx_bytes"],
             fixed=int(sum(ok & ~before)),broken=int(sum(~ok & before)),net=int(ok.sum()-before.sum()))
    trials.append(row);print(name,row["net"],flush=True)
csv_out("sensitivity.csv",trials)
# Additive surrogate from single-layer trials. Validate the joint configuration on both splits.
total=sum(r["weights"] for r in trials);budget=total//5
states={0:(0,())}
for i,r in enumerate(trials):
    for used,(score,choice) in list(states.items()):
        cost=used+r["weights"]; value=score+r["net"]
        if cost<=budget and (cost not in states or value>states[cost][0]):
            states[cost]=(value,choice+(i,))
used=min(states,key=lambda c:(-states[c][0],c))
chosen=frozenset(states[used][1])
(out/"policy.json").write_text(json.dumps(dict(budget=budget,total=total,used=used,selected=[names[i] for i in sorted(chosen)],selection_indices=api["indices"].tolist()),indent=2))
print('Frozen policy:',chosen,used,budget,flush=True)
configs={"bf_bf":(all_layers,"bf"), "mx_bf":(set(),"bf"), "bf_mx":(all_layers,"mx"),
         "mx_mx":(set(),"mx"), "first_last":({0,19},"bf"), "budget":(chosen,"bf")}
# Completely fresh final test, also disjoint from the 200 used for earlier FP8 experiments.
prior=np.load(root/"results/fp8-accumulation/holdout-logits.npz")["indices"]
table=pq.read_table(root/"work/data/test.parquet");labels=np.asarray(table["label"])
available=~np.isin(np.arange(len(labels)),np.r_[prior,api["indices"]])
rng=np.random.default_rng(41132)
ids=np.stack([rng.choice(np.flatnonzero(available&(labels==c)),20,replace=False) for c in range(10)]).T.ravel()
assert np.unique(ids).size==200 and available[ids].all()
raw=[np.asarray(Image.open(io.BytesIO(table["img"][int(i)].as_py()["bytes"])).convert("RGB")).transpose(2,0,1) for i in ids]
mean=np.array([.485,.456,.406],dtype="f4").reshape(3,1,1); std=np.array([.229,.224,.225],dtype="f4").reshape(3,1,1)
hold=np.ascontiguousarray((np.asarray(raw,dtype="f4")/255-mean)/std)
summary=[];bias_bytes=sum(r["bias_values"]*4 for r in layer_rows)
for split,imgs,labs,indices in (("selection",images,selection_labels,api["indices"]),("holdout",hold,labels[ids],ids)):
    scores={}
    for tag,(wide,act) in configs.items():
        a=base if split=="selection" and tag=="mx_bf" else evaluate(imgs,wide,act,tag,collect=split=="holdout")
        scores[tag]=a
        if split=="selection" and tag=="bf_bf":
            np.testing.assert_array_equal(a[:30].view("u4"),np.load(root/"results/formats/bf16-logits.npy").view("u4"))
        path=work/f"model-{tag}.bin"
        with path.open("wb") as f:
            for i,layer in enumerate(layer_rows):
                if i in wide: f.write((cache[i][1].view('u4')>>16).astype('<u2').tobytes())
                else: f.write(cache[i][2].tobytes())
        weight_bytes=path.stat().st_size
        row=dict(split=split,mode=tag,n=len(imgs),correct=int(sum(a.argmax(1)==labs)),
                 changed_vs_bf=int(sum(a.argmax(1)!=scores["bf_bf"].argmax(1))),
                 bf_weights=sum(layer_rows[i]["weights"] for i in wide),weight_bytes=weight_bytes,
                 fp32_bias_bytes=bias_bytes,total_bytes=weight_bytes+bias_bytes)
        summary.append(row)
        print(row,flush=True)
    np.savez_compressed(out/f"{split}-logits.npz",indices=indices,labels=labs,**scores)
csv_out("formats.csv",summary);csv_out("layers.csv",layer_rows);csv_out("zeros.csv",zero_rows)
