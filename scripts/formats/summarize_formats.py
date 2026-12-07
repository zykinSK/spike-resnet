"""Render the measured table and a speed/quality plot from the raw observations."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
r = root / "results/formats"
ref = np.load(root / "work/build/reference.npz")
with (r / "timing.csv").open() as f:
    samples = list(csv.DictReader(f))
modes = ["stock", "fp32", "bf16", "fp8", "fp8_acc"]
names = ["Штатный FP32", "Контроль FP32", "BF16 / FP32", "FP8 / FP32", "FP8 / FP8"]
times = {m: np.array([float(x["seconds_one_image"]) for x in samples if x["mode"] == m]) for m in modes}
baseline = np.load(r / "stock-logits.npy")
n = len(baseline)
labels = ref["labels"][:n]
base_cls = baseline.argmax(1)
stock_time = np.median(times["stock"])

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6,3.8), sharey=True, gridspec_kw={"width_ratios":[1.25,1]})
y = np.arange(len(modes))
with (r / "summary.csv").open("w") as out:
    writer = csv.writer(out)
    writer.writerow(["mode","n","correct","changed_vs_stock","mean_abs_logit_error",
                     "median_seconds","min_seconds","max_seconds","speedup",
                     "accuracy_pct","delta_accuracy_pp","changed_pct"])
    for i, mode in enumerate(modes):
        logits = np.load(r / f"{mode}-logits.npy")
        pred = logits.argmax(1)
        correct = int(np.sum(pred == labels))
        changed = int(np.sum(pred != base_cls))
        t = times[mode]
        median = np.median(t)
        writer.writerow([mode,n,correct,changed,np.abs(logits-baseline).mean(),
                         median,t.min(),t.max(), stock_time/median,
                         100*correct/n, 100*(correct-int(np.sum(base_cls == labels)))/n, 100*changed/n])
        left.plot([t.min(),t.max()], [i,i], color="#486680", lw=2)
        left.scatter(median, i, c="#1c4e78", s=48, zorder=3)
        right.barh(i,correct, color="#337a75", height=.48)
        right.text(correct+.3,i,f"{correct}/{n}",ha="left",va="center",fontsize=10)
left.set_yticks(y,names)
left.invert_yaxis()
left.set_xlabel("Секунды на одно изображение")
left.set_title("Медиана и диапазон повторов",fontsize=11)
left.grid(axis="x",alpha=.25)
right.set_title("Верные предсказания",fontsize=11)
right.set_xlabel("Количество изображений")
right.set_xlim(0,n*1.23)
for ax in (left,right):
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
fig.suptitle("ResNet-20 в Spike · CIFAR-10",fontsize=15,fontweight="bold")
fig.tight_layout()
fig.savefig(r / "comparison.png",dpi=170)
print((r / "summary.csv").read_text())
