"""Paired outcomes on the separate 200-image test set."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/"results/fp8-accumulation"
with (root/"precision.csv").open() as f:
    rows={r["mode"]:r for r in csv.DictReader(f) if r["split"]=="holdout"}
fig,ax=plt.subplots(figsize=(7.7,2.55))
labels=["FP8 на каждом шаге","FP32 в группе 3","Блок по 8","FP32 на каждом шаге"]
modes=["narrow","group3","block8","wide"]
for i,(m,color) in enumerate(zip(modes,["#a76642","#538c8e","#176b65","#436477"])):
    n=int(rows[m]["correct"]);ax.barh(i,n,height=.57,color=color)
    ax.text(n+2,i,f"{n}/200",va="center",fontsize=10)
ax.set_yticks(range(4),labels);ax.invert_yaxis()
ax.set_xlim(0,209);ax.set_xticks([0,50,100,150,200]);ax.set_xlabel("Верные предсказания на новой выборке")
ax.spines[["right","top","left"]].set_visible(False)
ax.tick_params(axis='y',length=0);ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(root/"holdout.png",dpi=200)
