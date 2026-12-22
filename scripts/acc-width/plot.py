"""Static project figures, generated from the paired results."""
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from plan import DEPTHS

out = Path("results/acc-width")
ink = "#102f46"
muted = "#496576"
colors = ["#135a9e", "#00786d", "#96442e"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
    }
)
fmt = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


def number(x):
    return f"{x:.2f}".replace(".", ",").replace("-", "−")


def selection(rows):
    fig, ax = plt.subplots(figsize=(11, 5.25))
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.18, top=0.75)
    fig.text(0.045, 0.903, "Как меняется точность с каждым битом дроби", fontsize=18, weight="bold")
    fig.text(
        0.045,
        0.823,
        "Подбор на 1 000 изображениях   /   множители E4M3FN   /   5 бит порядка   /   потеря к FP32, п.п.",
        color=muted,
    )
    x = np.arange(4, 11)
    ax.axhspan(-0.25, 1, color="#e8f4ec")
    ax.axhline(1, lw=1.2, ls="--", color="#427c51")
    ax.text(10.21, 1.12, "Порог 1 п.п.", color="#376843", ha="right", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e3ea", lw=0.8)
    for d, c, marker in zip(DEPTHS, colors, ["o", "s", "^"]):
        ys = [float(rows[f"4-5-{m}", d]["loss_pp"]) for m in x]
        ax.plot(x, ys, marker=marker, color=c, lw=2, ms=7, label=f"ResNet-{d}")
    ax.set(ylim=(-0.25, 3.98), xlim=(3.8, 10.25), xticks=x, yticks=np.arange(0, 4, 0.5))
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel(
        "Биты дроби накопителя    ·    полная ширина равна 6 + число битов дроби", labelpad=12
    )
    ax.legend(loc="upper right", ncol=3, frameon=False)
    ax.annotate(
        "E5M5  ·  11 бит",
        xy=(5, 0.9),
        xytext=(5.65, 2.4),
        color=ink,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=ink, shrinkB=8),
    )
    fig.savefig(out / "selection.png", dpi=180)
    plt.close(fig)


def validation(rows):
    specs = list(dict.fromkeys(k for k, d in rows if k != "0-8-23"))
    specs.sort(key=lambda k: (int(rows[k, 20]["acc_bits"]), -int(k.split("-")[1])))
    fig, ax = plt.subplots(figsize=(11, 6.65))
    fig.subplots_adjust(left=0.20, right=0.94, bottom=0.15, top=0.76)
    fig.text(
        0.043, 0.923, "Сохраняется ли точность на новых изображениях?", fontsize=18, weight="bold"
    )
    fig.text(
        0.043,
        0.856,
        "Проверка на 3 000 изображениях   /   множители E4M3FN   /   потеря к FP32, п.п.",
        color=muted,
    )
    ys = np.arange(len(specs))[::-1]
    low = min(float(r["ci95_low_pp"]) for r in rows.values())
    high = max(float(r["ci95_high_pp"]) for r in rows.values())
    ax.set_xlim(min(low - 0.15, -0.25), max(high + 0.45, 1.6))
    ax.axvspan(ax.get_xlim()[0], 1, color="#eff7f0")
    ax.axvline(1, lw=1.2, ls="--", color="#3f7957")
    ax.axvline(0, color="#658290", lw=0.9)
    for y in ys[:-1]:
        ax.axhline(y - 0.5, color="#dce6eb", lw=0.95)
    for i, (d, c, marker) in enumerate(zip(DEPTHS, colors, ["o", "s", "^"])):
        for j, (s, y) in enumerate(zip(specs, ys)):
            row = rows[s, d]
            a, b, v = map(float, [row["ci95_low_pp"], row["ci95_high_pp"], row["loss_pp"]])
            yy = y + (1 - i) * 0.235
            ax.plot([a, b], [yy, yy], color=c, lw=1.7)
            ax.plot(v, yy, marker=marker, color=c, ms=6.5, label=f"ResNet-{d}" if j == 0 else None)
            ax.text(high + 0.20, yy, number(v), color=c, fontsize=9, va="center")
    ax.set_yticks(
        ys,
        [
            rows[s, 20]["arithmetic"].split(" / ")[1]
            + "   ·   "
            + str(rows[s, 20]["acc_bits"])
            + " бит"
            for s in specs
        ],
    )
    ax.set_ylim(-0.52, len(ys) - 0.45)
    ax.xaxis.set_major_formatter(fmt)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.005), frameon=False, ncol=3, borderaxespad=0
    )
    fig.text(0.931, 0.785, "Порог 1 п.п.", ha="right", color="#376843", weight="bold")
    fig.text(
        0.043,
        0.044,
        "Точка — измеренная потеря. Отрезок — 95%-й парный бутстрэп-интервал для одной сети.",
        color=muted,
    )
    fig.savefig(out / "holdout.png", dpi=180)
    plt.close(fig)


def confirmation(rows):
    fig, ax = plt.subplots(figsize=(11, 4.7))
    fig.subplots_adjust(left=0.17, right=0.91, bottom=0.245, top=0.705)
    fig.text(
        0.045,
        0.882,
        "12-битный накопитель уложился в порог на трёх сетях",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.045,
        0.79,
        "5 500 новых изображений CIFAR-10   /   E4M3FN × E4M3FN → E4M7   /   потеря к полной FP32, п.п.",
        color=muted,
    )
    ax.set_xlim(-0.48, 1.14)
    ax.set_ylim(-0.5, 2.52)
    ax.set_xticks(np.arange(-0.4, 1.11, 0.2))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if abs(x) < 1e-6 else f"{x:.1f}".replace(".", ","))
    )
    ax.set_yticks([2, 1, 0], [f"ResNet-{d}" for d in DEPTHS], fontsize=12)
    ax.axvspan(-0.48, 1, color="#eff7f0")
    ax.axvline(1, lw=1.6, ls="--", color="#39734d")
    ax.axvline(0, color="#6b8494", lw=1)
    ax.text(1.025, 2.25, "Порог", ha="left", color="#376843", fontsize=10)
    for i, d in enumerate(DEPTHS):
        row = rows["4-4-7", d]
        lo, hi, v = map(float, [row["ci95_low_pp"], row["ci95_high_pp"], row["loss_pp"]])
        y = 2 - i
        ax.plot([lo, hi], [y, y], color=colors[i], lw=2.2, marker="|", ms=9)
        ax.plot(v, y, "o", color=colors[i], ms=9)
        ax.text(
            v,
            y + 0.18,
            number(v),
            color=colors[i],
            weight="bold",
            va="bottom",
            ha="center",
            fontsize=12,
        )
    fig.text(
        0.045,
        0.068,
        "Точка — измеренная потеря. Отрезок — 95%-й парный бутстрэп-интервал для одной сети.",
        color=muted,
    )
    fig.savefig(out / "confirmation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with (out / "summary.csv").open() as stream:
        data = list(csv.DictReader(stream))
    for split, draw in [
        ("selection", selection),
        ("holdout", validation),
        ("confirmation", confirmation),
    ]:
        draw({(r["format"], int(r["depth"])): r for r in data if r["split"] == split})
