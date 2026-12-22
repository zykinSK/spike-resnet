"""Recompute paired metrics and the locked shortlist using only archived logits."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from plan import BASE, GRID, DEPTHS, CONFIRM, code, name, finalists
from inputs import saved as archived

out = Path("results/acc-width")
sample = Path("results/resnet-1000")
deep = Path("results/resnet-depth")


def ci(y, delta, seed, percentiles=(2.5, 97.5)):
    # Equivalent to resampling the paired inputs within each class.
    rng = np.random.default_rng(seed)
    sums = np.zeros(20000, int)
    for c in range(10):
        v = delta[y == c]
        probs = np.bincount(v + 1, minlength=3) / len(v)
        draws = rng.multinomial(len(v), probs, size=len(sums))
        sums += draws[:, 2] - draws[:, 0]
    return np.percentile(sums, percentiles) * 100 / len(y)


def analyze(split, specs, cpu=None):
    data = out / f"{split}.npz"
    test = split != "selection"
    source = out / f"{split}.csv" if test else sample / "sample.csv"
    ids, y = np.loadtxt(source, delimiter=",", dtype=int, skiprows=1).T
    n = len(ids)
    assert (
        len(np.unique(ids))
        == n
        == {"selection": 1000, "holdout": 3000, "confirmation": 5500}[split]
    )
    assert np.all(np.bincount(y) == n // 10)
    if test:
        old = np.loadtxt(sample / "sample.csv", delimiter=",", dtype=int, skiprows=1)[:, 0]
        used = np.concatenate(
            [old]
            + [
                np.load("results/" + p + ".npz")["indices"]
                for p in [
                    "fp8-accumulation/selection-logits",
                    "fp8-accumulation/holdout-logits",
                    "resnet-1000/excluded",
                ]
            ]
        )
        assert len(np.unique(used)) == 1500 and not np.intersect1d(ids, used).size
        if split == "confirmation":
            valid = np.loadtxt(out / "holdout.csv", delimiter=",", dtype=int, skiprows=1)[:, 0]
            assert np.array_equal(np.sort(np.r_[ids, valid, used]), np.arange(10000))
    with np.load(data) as raw:
        assert np.array_equal(raw["labels"], y) and np.array_equal(raw["indices"], ids)
        assert set(raw.files) == {"labels", "indices"} | {
            f"{code(s)}-{d}" for s in specs for d in DEPTHS
        }
        arrays = {k: raw[k] for k in raw.files}
    rows = []
    losses = {}
    for s in specs:
        f, e, m = s
        diffs = []
        for d in DEPTHS:
            k = f"{code(s)}-{d}"
            v = arrays[k]
            assert v.dtype == np.float32 and v.shape == (n, 10) and np.isfinite(v).all()
            if cpu is not None:
                assert v[0].tobytes() == cpu[k][int(test)].tobytes(), (split, k)
            if not test:
                ref = {
                    BASE: "stock",
                    (4, 8, 23): "fp8",
                    (5, 8, 23): "e5m2",
                    (4, 4, 3): "fp8_acc",
                    (5, 5, 2): "e5m2_acc",
                }.get(s)
                if ref:
                    assert archived(d, ref).tobytes() == v.tobytes(), (ref, d)
            stock = arrays[f"{code(BASE)}-{d}"]
            pred = v.argmax(1)
            base = stock.argmax(1)
            delta = (base == y).astype(int) - (pred == y).astype(int)
            loss = int(delta.sum())
            diffs.append(loss)
            lo, hi = ci(y, delta, 20261220 + d) if test else ("", "")

            def pct(value):
                return round(100 * int(value) / n, 4)

            rows.append(
                dict(
                    split=split,
                    format=code(s),
                    arithmetic=name(s),
                    acc_bits=1 + e + m,
                    depth=d,
                    n=n,
                    correct=int((pred == y).sum()),
                    accuracy_pct=pct((pred == y).sum()),
                    loss_pp=pct(loss),
                    changed=int((pred != base).sum()),
                    broken=int((delta == 1).sum()),
                    fixed=int((delta == -1).sum()),
                    top_ties=int(((v == v.max(1, keepdims=True)).sum(1) > 1).sum()),
                    ci95_low_pp=round(lo, 4) if test else "",
                    ci95_high_pp=round(hi, 4) if test else "",
                    mae_logits=round(float(np.abs(v.astype("f8") - stock).mean()), 7),
                )
            )
        losses[s] = max(diffs)
        for r in rows[-3:]:
            r["worst_loss_pp"] = pct(losses[s])
            r["pass_1pp"] = int(100 * losses[s] <= n)
    return rows, losses


def paired_confirmation():
    rows = []
    with np.load(out / "confirmation.npz") as data:
        y = data["labels"]
        for d in DEPTHS:
            pred = data[f"4-4-7-{d}"].argmax(1)
            for ref in (BASE, (4, 8, 23)):
                alt = data[f"{code(ref)}-{d}"].argmax(1)
                delta = (alt == y).astype(int) - (pred == y).astype(int)
                lo, hi, upper = ci(y, delta, 20261220 + d, [2.5, 97.5, 100 - 5 / 3])
                rows.append(
                    dict(
                        depth=d,
                        reference=name(ref),
                        candidate="E4M3FN / E4M7",
                        n=len(y),
                        changed=int((pred != alt).sum()),
                        broken=int((delta == 1).sum()),
                        fixed=int((delta == -1).sum()),
                        loss_pp=round(delta.mean() * 100, 4),
                        low_95=round(lo, 4),
                        high_95=round(hi, 4),
                        upper_one_sided_bonferroni_3=round(upper, 4),
                    )
                )
    return rows


def csv_result(path, rows, check):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        assert path.read_text() == buf.getvalue(), path
    else:
        path.write_text(buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    info = json.loads((out / "manifest.json").read_text())
    for path, h in info["sha256"].items():
        if not path.startswith("work/"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    with (out / "boundaries.csv").open() as stream:
        counts = {
            (int(r["exponent"]), int(r["fraction"])): int(r["matched"])
            for r in csv.DictReader(stream)
        }
    assert counts == {(e, m): 8 * ((1 << e) - 1) * (1 << m) for _, e, m in GRID if m != 23}
    with np.load(out / "cpu.npz") as cpu:
        selection, loss = analyze("selection", GRID, cpu)
        specs = finalists(loss)
        assert (
            list(map(tuple, info["selection"])) == GRID
            and list(map(tuple, info["holdout"])) == specs
        )
        test, _ = analyze("holdout", specs, cpu)
    assert list(map(tuple, info["confirmation"])) == CONFIRM
    final, _ = analyze("confirmation", CONFIRM)
    with np.load(out / "selection.npz") as raw:
        for path, modes in [("spike.npz", ["5-5", "5-10", "8-7"]), ("spike-e4m7.npz", ["4-7"])]:
            with np.load(out / path) as guest:
                assert set(guest.files) == {f"4-{mode}-{d}" for mode in modes for d in DEPTHS}
                for key in guest.files:
                    assert guest[key].tobytes() == raw[key][0].tobytes(), key
    print("Spike: 120 bitwise matches on the first input")
    csv_result(out / "summary.csv", selection + test + final, args.check)
    csv_result(out / "paired.csv", paired_confirmation(), args.check)
    print("Selection winner:", name(specs[1]))
    for i in range(0, len(test), 3):
        triple = test[i : i + 3]
        print(triple[0]["arithmetic"], [r["correct"] for r in triple], triple[0]["worst_loss_pp"])
    print(
        "Confirmation:", [(r["arithmetic"], r["depth"], r["correct"], r["loss_pp"]) for r in final]
    )
    print("Boundary cases:", sum(counts.values()), "CPU logits:", 10 * (len(selection) + len(test)))


if __name__ == "__main__":
    main()
