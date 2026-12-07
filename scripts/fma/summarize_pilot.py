"""Audit raw comparisons and aggregate the three experiments without re-running Spike."""
import csv
import gzip
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "results/fma-optimization/pilot"
work = root / "work/extensions"
accumulation = root / "results/fp8-accumulation"

def read(name):
    with (out/name).open() as file:
        return list(csv.DictReader(file))

counts = Counter()
with gzip.open(out/"stock-stacks.txt.gz", "rt") as f:
    stacks = f.readlines()
for line in stacks:
    stack, weight = line.rsplit(" ",1)
    samples = int(weight)
    frames = [frame.split("<")[0] for frame in stack.split(";")]
    counts["total"] += samples
    if any(frame.startswith("rv64_fmadd_s(") for frame in frames):
        counts["fmadd_instruction"] += samples
        if any(frame.startswith(("softfloat_", "f32_mulAdd")) for frame in frames):
            counts["arithmetic_inside_fmadd"] += samples
assert counts["total"] == int((out/"stock-profile.txt").read_text().split()[1])
stock_bits = np.load(root/"results/formats/stock-logits.npy").view("<u4")
for name in ("profile-logits.bin","counted.bin"):
    np.testing.assert_array_equal(np.fromfile(work/name,"<u4").reshape(2,10),stock_bits[:2])
guest = (work/"fcsr-stock.bin").read_bytes()
assert len(guest) == 1920*8 and all((work/f"fcsr-{m}.bin").read_bytes()==guest for m in ("baseline","zero"))
fma = read("fma-timing.csv")
operation = {}
for pct in ("0","50","90"):
    a = [r for r in fma if r["zero_percent"]==pct]
    for i in range(1,7):
        pair = [r for r in a if r["round"]==str(i)]
        assert len(pair)==2 and len({(r["checksum"],r["flags"]) for r in pair})==1
    operation[pct] = {m: statistics.median(float(r["ns_per_fma"]) for r in a if r["mode"]==m) for m in ("baseline","zero")}
timings = read("spike-timing.csv")
ratios=[]
for i in range(1,7):
    times={r["mode"]:float(r["total_seconds"]) for r in timings if int(r["pair"])==i}
    ratios.append(times["baseline"]/times["zero"])
assert sum(r["mode"]=="zero" and r["position"]=="1" for r in timings)==3
medians={m:statistics.median(float(r["total_seconds"]) for r in timings if r["mode"]==m) for m in ("baseline","zero")}
selection=np.load(accumulation/"selection-logits.npz")
holdout=np.load(accumulation/"holdout-logits.npz")
assert not np.intersect1d(selection["indices"],holdout["indices"]).size
for sample,n in ((selection,10),(holdout,20)):
    np.testing.assert_array_equal(np.bincount(sample["labels"]),np.full(10,n))
    assert len(np.unique(sample["indices"]))==10*n
for m,spike in (("wide","fp8"),("narrow","fp8_acc")):
    np.testing.assert_array_equal(selection[m][:30].view("u4"),np.load(root/f"results/formats/{spike}-logits.npy").view("u4"))
with (accumulation / "precision.csv").open() as file:
    precision = list(csv.DictReader(file))
paired_changes={}
for r in precision:
    a=selection if r["split"]=="selection" else holdout
    baseline=a["narrow"].argmax(1)==a["labels"]
    pred=a[r["mode"]].argmax(1)
    ok=pred==a["labels"]
    assert ok.sum()==int(r["correct"]) and (pred!=a["wide"].argmax(1)).sum()==int(r["changed_vs_wide"])
    if r["split"]=="holdout":
        paired_changes[r["mode"]]={"gained":int(np.sum(ok & ~baseline)),"lost":int(np.sum(~ok & baseline))}
capture=read("zero-coverage.csv")[0]
assert int(capture["calls"])==2*int(precision[0]["fmas_per_image"])
summary=dict(samples=dict(counts),observed_shortcut_fraction=int(capture["shortcuts"])/int(capture["calls"]),
             isolated_ns=operation,triplet_medians_s=medians,paired_speedups=ratios,
             median_paired_speedup=statistics.median(ratios),paired_wins=sum(x>1 for x in ratios),
             holdout_vs_all_narrow=paired_changes,guest_fcsr_checks=1920)
(out/"measurements.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
