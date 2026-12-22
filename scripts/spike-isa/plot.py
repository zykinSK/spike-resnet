"""Plot the measured costs and the per-image paired comparison."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from summary import read, OUT
import numpy as np

ink = "#16324b"
muted = "#506578"
green = "#00776a"
blue = "#1e5c9e"
fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def num(v):
    return f"{float(v):.2f}".replace(".", ",")


plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
    }
)
names = {
    "stock": "Штатный FP32",
    "hook": "Перехват fmadd.s",
    "legacy": "Прежняя xfp8",
    "f32": "Новая · FP32",
    "bf16": "Новая · BF16",
    "f16": "Новая · FP16",
    "e4m7": "Новая · E4M7",
}


def render():
    runs = read("runs.csv")
    summary = {r["mode"]: r for r in read("summary.csv")}
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.22, right=0.87, top=0.75, bottom=0.18)
    fig.text(0.045, 0.897, "Время симуляции ResNet-20 в Spike", fontsize=18, weight="bold")
    fig.text(
        0.045,
        0.819,
        "10 одинаковых для всех режимов входов CIFAR-10  /  секунды на изображение  /  меньше — быстрее",
        color=muted,
    )
    ax.set_yticks(range(7), list(names.values()))
    ax.set_ylim(6.6, -0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d9e3ea", lw=0.8)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlim(0, max(float(r["max_s"]) for r in summary.values()) * 1.07)
    for i, m in enumerate(names):
        x = [int(r["elapsed_ns"]) / 1e9 for r in runs if r["mode"] == m and r["warmup"] == "0"]
        color = green if m == "e4m7" else blue if m in ("f32", "bf16", "f16") else muted
        ax.plot([min(x), max(x)], [i, i], color=color, lw=1.5, alpha=0.7)
        ax.scatter(x, [i] * 10, color=color, s=22, alpha=0.55)
        ax.scatter(np.median(x), i, color=color, marker="D", s=69, zorder=3)
        ax.text(
            1.05,
            i,
            num(np.median(x)),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=color,
            weight="bold",
        )
    fig.text(0.904, 0.765, "Медиана, с", ha="center", fontsize=9, color=muted)
    fig.text(
        0.045,
        0.057,
        "Ромб — медиана. Точки — отдельные запуски. Во всех режимах, кроме штатного FP32, множители E4M3FN.",
        color=muted,
        fontsize=10,
    )
    fig.savefig(OUT / "timing.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.9))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.72, bottom=0.18)
    fig.text(
        0.045, 0.89, "Сколько времени занимает обработчик одной FMA", fontsize=17, weight="bold"
    )
    fig.text(
        0.045,
        0.794,
        "Операнды ResNet-20  /  время CPU одного потока, нс на вызов  /  11 повторов",
        color=muted,
    )
    stats = {(r["stage"], r["mode"]): float(r["median_ns"]) for r in read("components.csv")}
    modes = ["legacy", "f32", "bf16", "f16", "e4m7"]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e3ea", lw=0.8)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xticks(range(len(modes)), [names[m] for m in modes])
    for i, m in enumerate(modes):
        v = stats["handler", m]
        col = green if m == "e4m7" else muted if m == "legacy" else blue
        ax.bar(i, v, width=0.54, color=col)
        ax.annotate(
            num(v),
            (i, v),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=col,
            weight="bold",
        )
    ax.set_ylim(0, 1.18 * max(stats["handler", m] for m in modes))
    fig.text(
        0.045,
        0.045,
        "Включены подготовка регистров и вызов обработчика. Декодирование инструкции измерялось отдельно.",
        color=muted,
        fontsize=10,
    )
    fig.savefig(OUT / "handlers.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render()
