"""Static scientific figures for the E5M2 report, from the archived CSVs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from bit_summary import out, read

ink, blue, red, green = "#152e42", "#195da5", "#c54023", "#007669"
plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.spines.bottom":False,
                     "axes.labelcolor":ink, "text.color":ink, "xtick.color":ink, "ytick.color":ink,
                     "xtick.major.size":0, "ytick.major.size":0, "axes.titleweight":"bold"})
fmt = FuncFormatter(lambda x, _: f"{x:g}".replace(".",","))


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce4e9",linewidth=.9)
    ax.yaxis.set_major_formatter(fmt)


def trajectory():
    data = read("stem-flip.csv")
    fig, ax = plt.subplots(figsize=(11,4.7))
    fig.subplots_adjust(left=.075,bottom=.15,right=.83,top=.75)
    fig.text(.055,.907,"Одна свёртка, 27 произведений, разные знаки перед ReLU",fontsize=17,weight="bold")
    fig.text(.055,.825,"CIFAR-10 № 7929   /   stem, канал 0, (18, 18)   /   одинаковые множители E5M2",color="#536576")
    style(ax)
    ax.axhline(0,color=ink,lw=1)
    for k,color,label,offset in [("block8_prefix",green,"Блоки по 8",26),("wide",blue,"FP32",4),("after",red,"E5M2", -15)]:
        y = [float(data[0]["before"])]+[float(r[k]) for r in data]
        ax.plot(range(28),y,"o-",ms=4,color=color,lw=1.9)
        ax.annotate(label+"\n"+f"{y[-1]:+.4f}".replace(".",","),(27,y[-1]),xytext=(20,offset),
                    textcoords="offset points",va="center",color=color,fontsize=10,weight="bold",
                    arrowprops=dict(arrowstyle="-",color=color,lw=1))
    ax.set(xlim=(-.2,27.2),ylim=(-.2,1.48),xticks=[0,2,4,6,8,10,12,14,16,18,20,22,24,27],
           xlabel="Номер FMA  ·  0 соответствует исходному смещению",ylabel="Частичная сумма")
    fig.savefig(out/"trajectory.png",dpi=165)
    plt.close(fig)


def fraction():
    data = {r["mode"]:int(r["correct"])/10 for r in read("ablation.csv")}
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.6))
    fig.subplots_adjust(left=.07,right=.97,bottom=.18,top=.69,wspace=.27)
    fig.text(.05,.902,"Что меняется при расширении накопителя",weight="bold",fontsize=17)
    fig.text(.05,.825,"ResNet-20   /   множители E5M2   /   округление к ближайшему чётному",color="#536576")
    for ax in (a,b):
        style(ax)
        ax.set(ylim=(0,106), yticks=range(0,101,20))
    for ax,xx,yy,colors in [(a,["2","3","4","5","7","23"], [data[m] for m in ("m2","m3","m4","m5","m7","wide")],
                             [red,blue,blue,blue,blue,green]),
                            (b,["≤0","1","2","3","4","5","≥6"],[float(r["percent"]) for r in read("gap-summary.csv")],
                             [blue]*3+[red]*4)]:
        ax.bar(xx,yy,width=.63,color=colors)
        for i,v in enumerate(yy):
            ax.text(i,v+1.6,"≈0" if 0<v<0.001 else f"{v:.1f}".replace(".",",").removesuffix(",0"),ha="center",fontsize=10,weight="bold")
    a.set_title("Верные ответы, %  ·  1 000 входов",loc="left",pad=16,fontsize=12)
    b.set_title("Поглощённые произведения, %  ·  20 входов",loc="left",pad=16,fontsize=12)
    a.set_xlabel("Биты дроби суммы при 8 битах порядка",labelpad=9)
    b.set_xlabel("Порядок суммы минус порядок произведения",labelpad=9)
    fig.savefig(out/"precision.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    trajectory()
    fraction()
