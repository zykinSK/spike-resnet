"""Static research figure from the verified paired observations."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out = Path("results/fp12")
def rows(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))

data=[r for r in rows("accuracy.csv") if r["split"]=="confirmation" and r["control"]=="fp32"]
x,lo,hi=[[float(r[k]) for r in data] for k in ("loss_pp","lo95","hi95")]
timing=[r for r in rows("runs.csv") if r["warmup"]=="0" and r["depth"]=="20"]
def times(mode):
    return np.array([int(r["wall_ns"])/1e9 for r in sorted(timing,key=lambda r:int(r["row"])) if r["mode"]==mode])

a,b=times("matched"),times("packed")
navy,teal,muted,red="#142D44","#00786D","#506479","#B54A30"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":navy,
                     "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":navy})
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={"width_ratios":[1,1.08]})
fig.subplots_adjust(left=.105,right=.98,top=.72,bottom=.22,wspace=.31)
fig.text(.032,.90,"FP8 × FP8 + E4M7   /   точность и время симуляции",fontsize=20,weight="bold")
fig.text(.032,.83,"Прямое округление в E4M7 после каждой FMA. Начальное смещение также округлено до E4M7.",color=muted)
for axis in (ax,bx):
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0,pad=7)
    axis.grid(axis="x",color="#E1E9EB")
    axis.set_axisbelow(True)
ax.set_title("Потеря точности к FP32, п.п.",loc="left",weight="bold",pad=16)
ax.axvline(1,ls="--",color=red)
ax.axvline(0,color=muted,lw=1)
ax.text(.97,2.38,"порог 1 п.п.",ha="right",color=red,fontsize=10)
for j,(v,l,h) in enumerate(zip(x,lo,hi)):
    ax.errorbar(v,2-j,xerr=[[v-l],[h-v]],fmt="o",color=teal,lw=2.2,ms=8,capsize=5)
    ax.text(v,2-j+.19,f"{v:.2f}".replace(".",","),ha="center",weight="bold",color=teal)
ax.set(yticks=[2,1,0],yticklabels=["ResNet-20","ResNet-56","ResNet-110"],ylim=(-.43,2.65),
       xlim=(-.48,1.12),xticks=[-.4,-.2,0,.2,.4,.6,.8,1])
ax.set_xticklabels(["−0,4","−0,2","0","0,2","0,4","0,6","0,8","1"])
bx.set_title("ResNet-20 в Spike, секунды на вход",loc="left",weight="bold",pad=16)
for j,(u,v) in enumerate(zip(a,b)):
    bx.plot([v,u],[j,j],lw=2,color="#BED0D3")
bx.scatter(b,np.arange(10),s=48,color=teal,zorder=3,label="xfp12")
bx.scatter(a,np.arange(10),s=48,color=navy,zorder=3,label="xfp8 с тем же смещением")
bx.set_yticks(range(10),[f"№ {i+1}" for i in range(10)],fontsize=9)
bx.invert_yaxis()
bx.set_xlim(min(min(a),min(b))*.88,max(max(a),max(b))*1.07)
bx.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".",","))
bx.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2,frameon=False,fontsize=10)
fig.text(.032,.067,"5 500 изображений. Отрезки показывают парные 95%-е интервалы.",fontsize=9.5,color=muted)
fig.text(.563,.067,("Медиана ускорения по 10 парам — %.2f×."%np.median(a/b)).replace(".",",",1),fontsize=10,color=teal,weight="bold")
fig.savefig(out/"study.png",dpi=165)
