"""Audit saved predictions and measurements, then plot storage against holdout accuracy."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "results/mxfp4"


def read(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


formats = read("formats.csv")
hold = np.load(out / "holdout-logits.npz")
selection = np.load(out / "selection-logits.npz")
prior = np.load(root / "results/fp8-accumulation/holdout-logits.npz")
assert np.unique(hold["indices"]).size == 200
assert not np.intersect1d(hold["indices"], np.r_[selection["indices"], prior["indices"]]).size
np.testing.assert_array_equal(np.bincount(hold["labels"]), np.full(10, 20))
policy = json.loads((out / "policy.json").read_text())
assert policy["used"] <= policy["budget"] == policy["total"] // 5
np.testing.assert_array_equal(policy["selection_indices"], selection["indices"])
checks = {}
for row in formats:
    split, mode = row["split"], row["mode"]
    data = hold if split == "holdout" else selection
    pred = data[mode].argmax(1)
    ok = pred == data["labels"]
    assert sum(ok) == int(row["correct"])
    assert sum(pred != data["bf_bf"].argmax(1)) == int(row["changed_vs_bf"])
    assert int(row["total_bytes"]) == int(row["weight_bytes"]) + int(row["fp32_bias_bytes"])
    if split == "holdout":
        baseline = data["mx_bf"].argmax(1) == data["labels"]
        checks[mode] = dict(fixed_vs_mx_bf=int(sum(ok & ~baseline)),
                            broken_vs_mx_bf=int(sum(~ok & baseline)))
zeros = read("zeros.csv")
for mode, metrics in checks.items():
    rows = [row for row in zeros if row["mode"] == mode]
    assert len(rows) == 20
    for num, den, label in (("weights_to_zero", "nonzero_weights", "weight"),
                            ("activation_operands_to_zero", "nonzero_activation_operands", "activation")):
        lost = sum(int(row[num]) for row in rows)
        nonzero = sum(int(row[den]) for row in rows)
        metrics[label] = dict(lost=lost, nonzero=nonzero, percent=100 * lost / nonzero)

timings = []
raw = read("spike-conv.csv")
for uses in sorted({int(row["uses"]) for row in raw}):
    for mode in ("packed", "pre"):
        runs = [r for r in raw if int(r["uses"]) == uses and r["mode"] == mode]
        assert len(runs) == 4 and {int(r["pair"]) for r in runs} == {1, 2, 3, 4}
        assert sum(int(r["position"]) == 1 for r in runs) == 2
        values = [float(r["seconds"]) for r in runs]
        metrics = {}
        for key in ("setup_inst", "compute_inst", "active_weight_bytes"):
            unique = {int(r[key]) for r in runs}
            assert len(unique) == 1
            metrics[key] = unique.pop()
        timings.append(dict(uses=uses, mode=mode, median_s=median(values), min_s=min(values),
                            max_s=max(values), **metrics))
(out / "measurements.json").write_text(json.dumps(dict(holdout=checks, spike=timings), indent=2) + "\n")

fig, ax = plt.subplots(figsize=(7.6, 3.2), constrained_layout=True)
labels = {"mx_bf": ("Все веса MXFP4", (9, -1)), "budget": ("Пять слоёв BF16", (9, 0)),
          "first_last": ("Первый и последний BF16", (9, -4)), "bf_bf": ("Все веса BF16", (-8, -12))}
ax.set(xlim=(118, 550), ylim=(91.9, 95.1), xlabel="Веса и смещения, КиБ", ylabel="Верных ответов, %")
ax.grid(alpha=.23)
for row in formats:
    mode = row["mode"]
    if row["split"] == "holdout" and mode in labels:
        x, y = int(row["total_bytes"]) / 1024, int(row["correct"]) / 2
        label, offset = labels[mode]
        ax.scatter(x, y, s=50, color="#126f67", zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", va="center", fontsize=9)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
fig.savefig(out / "size-accuracy.png", dpi=180)
