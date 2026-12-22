"""Summarize the saved trace. Does not require the dataset or a new inference."""
from collections import Counter
import csv
from math import sqrt
from bit_sweep import out, load, sample
from bit_trace import save
import numpy as np


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def summarize():
    rows = read("layers.csv")
    assert len(rows)==20
    groups = []
    for group, part in zip(("stem","g1","g2","g3","head","all"),
                           (rows[:1],rows[1:7],rows[7:13],rows[13:19],rows[19:],rows)):
        s = Counter()
        for row in part:
            for k, v in row.items():
                if v and k not in ("layer","terms"):
                    s[k] = max(s[k],float(v)) if k.startswith("max_") else s[k]+float(v)
        r = dict(group=group)
        for k in ("steps","nonzero","stuck","wide_stuck","block_stuck","nonzero_to_zero","nonfinite",
                  "midpoint","midpoint_stuck","double_round","stuck_before_cast","outputs","first_rounded",
                  "x_nonzero","x_lost","w_nonzero","w_lost","small_gap_subnormal","relu_off","relu_on"):
            r[k] = int(s[k])
        for k in ("stuck","wide_stuck","block_stuck"):
            r[k+"_pct"] = 100*s[k]/s["nonzero"]
        for k in ("max_abs_product","max_abs_sum"):
            r[k] = s[k]
        r["stuck_abs_product_pct"] = 100*s["stuck_abs_product"]/s["sum_abs_product"]
        r["stuck_abs_error_pct"] = 100*s["stuck_abs_product"]/s["sum_abs_error"]
        for k in ("local","block","propagated"):
            r[k+"_rel_l2_pct"] = 100*sqrt(s[k+"_sse"]/s[k+"_ss_ref"])
            r[k+"_positive_flips_pct"] = 100*s[k+"_positive_flips"]/s["outputs"]
        outputs = s["outputs"] - (int(rows[-1]["outputs"]) if group in ("head","all") else 0)
        r["relu_flip_pct"] = 100*(s["relu_off"]+s["relu_on"])/outputs if outputs else ""
        r["relu_rel_l2_pct"] = 100*sqrt(s["relu_sse"]/s["relu_ss_ref"]) if outputs else ""
        groups.append(r)
    save("groups.csv",groups)
    hist = read("gaps.csv")
    gaps = []
    for gap in dict.fromkeys(r["gap"] for r in hist):
        total, stuck = (sum(int(r[k]) for r in hist if r["gap"]==gap) for k in ("count","stuck"))
        gaps.append(dict(gap=gap, count=total, stuck=stuck, percent=100*stuck/total))
    save("gap-summary.csv",gaps)
    assert groups[-1]["steps"]==811020800
    assert all(r["stuck"]==r["count"] for r in gaps[5:])
    assert sum(r["stuck"] for r in gaps[:3])==groups[-1]["small_gap_subnormal"]
    print("All layers:", groups[-1])
    print("Gaps:", gaps)


def classify():
    labels = np.loadtxt(sample/"sample.csv",delimiter=",",skiprows=1,dtype=int)[:,1]
    raw = np.load(out/"ablation.npz")
    values = dict(raw)
    for mode in ("stock","fp8_acc","e5m2_block8","e5m2_group2","e5m2_group3"):
        values[mode] = load(mode)
    for alias, mode in (("wide","e5m2"),("narrow","e5m2_acc")):
        for engine in ("host","spike"):
            assert values[alias].tobytes() == load(mode,engine).tobytes()
    data = read("ablation.csv")
    assert set(values)=={r["mode"] for r in data}
    wide = values["wide"].argmax(1)
    examples = []
    for r in data:
        mode = r["mode"]
        v = values[mode]
        pred = v.argmax(1)
        assert v.shape==(1000,10) and np.isfinite(v).all()
        assert int(r["correct"]) == (pred==labels).sum()
        assert int(r["changed_vs_wide"]) == (wide!=pred).sum()
        assert int(r["broken"]) == ((wide==labels)&(pred!=labels)).sum()
        assert int(r["fixed"]) == ((wide!=labels)&(pred==labels)).sum()
        examples.append(dict(mode=mode, prediction=int(pred[0]), **{f"class_{i}":float(y) for i,y in enumerate(v[0])}))
    save("image-7929.csv",examples)
    for name in ("stem-flip","stem-0","classifier-0","classifier-3"):
        rows = read(name+".csv")
        assert len(rows)==(27 if name.startswith("stem") else 64)
        total = float(rows[0]["before"])
        for i,r in enumerate(rows):
            assert int(r["i"]) == i+1
            if i:
                assert float(r["before"]) == float(rows[i-1]["after"])
            total += float(r["product"])+float(r["error"])
        assert total==float(rows[-1]["after"])
        if name.startswith("classifier"):
            c = int(name[-1])
            assert total==values["narrow"][0,c]
            assert float(rows[-1]["wide"])==values["narrow_swap_head"][0,c]


if __name__=="__main__":
    summarize()
    classify()
