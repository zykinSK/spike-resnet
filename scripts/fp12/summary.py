"""Recompute accuracy and paired timings without requiring Spike or OpenCL."""
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import numpy as np

OUT = Path("results/fp12")
BASE = Path("results/acc-width")
sys.path.insert(0, "scripts/acc-width")
ci = runpy.run_path("scripts/acc-width/summary.py")["ci"]
DEPTHS = (20, 56, 110)
SPLITS = {"selection":1000, "holdout":3000, "confirmation":5500}


def save(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = OUT / name
    if "--check" in sys.argv:
        assert path.read_text() == stream.getvalue(), name
    else:
        path.write_text(stream.getvalue())


def load(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream))


def check_inputs():
    files = [OUT/name for name in ("accuracy.json","benchmark.json","runs.csv","micro.csv",
             "selection.npz","holdout.npz","confirmation.npz","exploratory.npz")]
    files += [Path("results/spike-isa/operands.npz"), Path("tests/fp12-exact.cpp"),
              Path("tests/fp12-cost.cpp"), Path("src/spike/fp8-accumulator.h"),
              Path("scripts/acc-width/run.py")]
    files += [Path("scripts/fp12")/name for name in ("accuracy.py","benchmark.py","micro.py","complete.py")]
    digests = {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    path = OUT/"hashes.json"
    if "--check" in sys.argv:
        assert json.loads(path.read_text()) == digests, "source or raw data changed"
    else:
        path.write_text(json.dumps(digests,indent=2)+"\n")


def accuracy():
    meta = json.loads((OUT/"accuracy.json").read_text())
    assert meta["proof"][-1] == "finite=247741440 via_binary32_differences=0"
    for path, digest in meta["inputs"].items():
        if not path.startswith("work/"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    all_ids, rows = [], []
    for split,n in SPLITS.items():
        with np.load(OUT/f"{split}.npz") as data, np.load(BASE/f"{split}.npz") as ref:
            y = data["labels"]
            assert len(y)==n and np.all(np.bincount(y)==n//10)
            for k in ("labels","indices"):
                np.testing.assert_array_equal(data[k],ref[k])
            all_ids.extend(data["indices"])
            for d in DEPTHS:
                v=data[str(d)]
                assert v.shape==(n,10) and v.dtype==np.float32 and np.isfinite(v).all()
                pred=v.argmax(1)
                for mode, key in [("fp32","0-8-23"),("wide","4-8-23"),("old","4-4-7")]:
                    other=ref[f"{key}-{d}"]
                    base=other.argmax(1)
                    delta=(base==y).astype(int)-(pred==y).astype(int)
                    lo,hi,upper=ci(y,delta,20261222+d,(2.5,97.5,100-5/3))
                    rows.append(dict(split=split,depth=d,control=mode,n=n,
                        correct=int(sum(pred==y)),control_correct=int(sum(base==y)),
                        accuracy_pct=round(100*np.mean(pred==y),4),
                        loss_pp=round(100*delta.mean(),4),lo95=round(lo,4),hi95=round(hi,4),
                        upper_bonferroni=round(upper,4),changed=int(sum(pred!=base)),
                        fixed=int(sum(delta==-1)),broken=int(sum(delta==1)),
                        different_logits=int(np.sum(v.view("u4")!=other.view("u4")))))
                print(split,d,rows[-1]["correct"],"loss vs FP32",rows[-3]["loss_pp"],
                      "changed vs old", rows[-1]["changed"])
    assert len(set(all_ids))==9500
    save("accuracy.csv",rows)


def full_test():
    modes={"fp32":"0-8-23","old":"4-4-7","packed":None}
    pred={d:{m:np.full(10000,-1,int) for m in modes} for d in DEPTHS}
    truth=np.full(10000,-1,int)
    for split in [*SPLITS,"exploratory"]:
        with np.load(OUT/f"{split}.npz") as data:
            ids=data["indices"]
            assert (truth[ids]==-1).all()
            truth[ids]=data["labels"]
            for d in DEPTHS:
                for m,key in modes.items():
                    if split=="exploratory":
                        v=data[f"{m}-{d}"]
                    elif key is None:
                        v=data[str(d)]
                    else:
                        with np.load(BASE/f"{split}.npz") as base:
                            v=base[f"{key}-{d}"]
                    assert v.shape==(len(ids),10) and np.isfinite(v).all()
                    pred[d][m][ids]=v.argmax(1)
    assert np.array_equal(np.bincount(truth),np.full(10,1000))
    rows=[]
    for d,values in pred.items():
        counts={m:int(sum(v==truth)) for m,v in values.items()}
        rows.append(dict(depth=d,n=len(truth),**counts,
            loss_pp=(counts["fp32"]-counts["packed"])/100,
            changed_vs_old=int(sum(values["packed"]!=values["old"])),
            changed_vs_fp32=int(sum(values["packed"]!=values["fp32"]))))
    save("full.csv",rows)


def interval(a):
    draws=np.random.default_rng(20261222).choice(a, (20000,len(a)))
    return np.round(np.percentile(np.median(draws,axis=1),[2.5,97.5]),5)


def timing():
    meta=json.loads((OUT/"benchmark.json").read_text())
    for path, digest in meta["sha256"].items():
        if path.startswith("src/"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    runs=load("runs.csv")
    assert len(runs)==35
    modes=("old","matched","packed")
    seen=set()
    with np.load(OUT/"selection.npz") as data, np.load(BASE/"selection.npz") as ref:
        for r in runs:
            d,i,m=int(r["depth"]),int(r["row"]),r["mode"]
            assert int(r["cpu"])==meta["cpu"] and int(r["warmup"])==int(i==10)
            assert int(r["label"])==data["labels"][i] and int(r["index"])==data["indices"][i]
            assert min(int(r[k]) for k in ("wall_ns","cpu_ns","inst"))>0
            expected=ref["4-4-7-20"][i] if m=="old" else data[str(d)][i]
            assert bytes.fromhex(r["logits_hex"])==expected.tobytes()
            seen.add((d,i,m))
    assert seen=={(20,i,m) for i in range(11) for m in modes}|{(56,0,"packed"),(110,0,"packed")}
    measured=[r for r in runs if r["depth"]=="20" and r["warmup"]=="0"]
    for i in range(10):
        order=[r["mode"] for r in measured if int(r["row"])==i]
        assert sorted(order)==sorted(modes)
        if i%2: assert order==prev[::-1]
        prev=order
    def series(mode,field):
        group=sorted((r for r in measured if r["mode"]==mode),key=lambda r:int(r["row"]))
        return np.array([int(r[field]) for r in group])
    rows=[]
    for field in ("wall_ns","cpu_ns"):
        for m in modes:
            t=series(m,field)/1e9
            ratio=t/(series("packed",field)/1e9)
            lo,hi=interval(ratio)
            rows.append(dict(clock=field,mode=m,n=len(t),median_s=round(np.median(t),6),
                min_s=round(min(t),6),max_s=round(max(t),6),inst=np.median(series(m,"inst")),
                mips=round(np.median(series(m,"inst")/t)/1e6,3),
                speedup=round(np.median(ratio),5),lo95=lo,hi95=hi,packed_faster=int(sum(ratio>1))))
    save("timing.csv",rows)
    micro=load("micro.csv")
    assert len(micro)==40
    times={}
    for m in ("matched","packed"):
        group=[r for r in micro if r["mode"]==m]
        assert [int(r["round"]) for r in group]==list(range(1,21))
        assert len({r["checksum"] for r in group})==1 and all(int(r["calls"])==4951*96 for r in group)
        times[m]=np.array([int(r["thread_ns"])/int(r["calls"]) for r in group])
    ratios=times["matched"]/times["packed"]
    lo,hi=interval(ratios)
    save("kernels.csv",[dict(rounds=20,operands=4951,calls_per_round=4951*96,
        matched_ns=round(np.median(times["matched"]),4),packed_ns=round(np.median(times["packed"]),4),
        speedup=round(np.median(ratios),5),lo95=lo,hi95=hi,packed_faster=int(sum(ratios>1)))])
    print("350 Spike logits matched. Timed 10 triplets and 20 paired kernel rounds.")


if __name__=="__main__":
    accuracy()
    if "--accuracy-only" not in sys.argv:
        full_test()
        timing()
        check_inputs()
