"""Offline cross-checks, paired network comparisons and component costs."""
import argparse, csv, io, json
from statistics import median
import numpy as np
from network import OP, REF, OUT, ARCH, sha, schedule


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows, check):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if check:
        assert (OUT / name).read_text() == buf.getvalue(), name
    else:
        (OUT / name).write_text(buf.getvalue())


def networks(check):
    info = json.loads((OUT / "manifest.json").read_text())
    for path, digest in info["sha256"].items():
        if not path.startswith("work/"):
            assert sha(path) == digest, path
    assert info["revision"] == "5d6a5a45bbd7f1065737ae48fda93f6a7dbf8381"
    runs = read("runs.csv")
    plan = [(i, pos, m) for i, order in schedule() for pos, m in enumerate(order)]
    assert [(int(r["row"]), int(r["position"]), r["mode"]) for r in runs] == plan
    assert len(runs) == 77 and len({(r["row"], r["mode"]) for r in runs}) == 77
    with np.load(ARCH) as data:
        refs = {m: data[k] for m, k in REF.items()}
        y, ids = data["labels"], data["indices"]
    assert np.array_equal(y[:10], np.arange(10))
    times = {m: [] for m in OP}
    inst = {m: [] for m in OP}
    for r in runs:
        i = int(r["row"])
        m = r["mode"]
        assert int(r["warmup"]) == (i == 10) and int(r["cpu"]) == info["cpu"]
        assert int(r["index"]) == ids[i] and int(r["label"]) == y[i]
        assert int(r["pred"]) == refs[m][i].argmax()
        assert bytes.fromhex(r["logits_hex"]) == refs[m][i].tobytes(), (i, m)
        assert int(r["inst"]) > 0 and int(r["elapsed_ns"]) > 0
        if i != 10:
            times[m].append(int(r["elapsed_ns"]) / 1e9)
            inst[m].append(int(r["inst"]))
    assert all(len(v) == 10 for v in times.values())
    assert all(refs[m].tobytes() == refs["hook"].tobytes() for m in ("legacy", "f32"))
    rows = []
    for m in OP:
        t = times[m]
        throughput = [a / b / 1e6 for a, b in zip(inst[m], t)]
        pred = refs[m].argmax(1)
        row = dict(
            mode=m,
            images=len(t),
            correct10=int((pred[:10] == y[:10]).sum()),
            matched_logits=10 * len(t),
            reference_correct1000=int((pred == y).sum()),
            guest_inst=int(median(inst[m])) if median(inst[m]) % 1 == 0 else median(inst[m]),
            min_inst=min(inst[m]),
            max_inst=max(inst[m]),
            median_s=round(median(t), 6),
            min_s=round(min(t), 6),
            max_s=round(max(t), 6),
            mips=round(median(throughput), 4),
        )
        for base in ("stock", "hook", "legacy", "f32", "e4m7", "bf16", "f16"):
            ratios = [a / b for a, b in zip(times[base], t)]
            for stat, fn in [("median", median), ("min", min), ("max", max)]:
                row[f"{base}_over_mode_{stat}"] = round(fn(ratios), 5)
            row[f"faster_than_{base}"] = sum(r > 1 for r in ratios)
        rows.append(row)
    write("summary.csv", rows, check)
    for r in rows:
        print(
            r["mode"],
            r["median_s"],
            "s",
            r["mips"],
            "MIPS",
            "hook/mode",
            r["hook_over_mode_median"],
        )
    print("700 measured logits and 70 warm-up logits matched their reference.")


def instructions():
    names = ["e4m7", "f16", "bf16", "f32"]
    lines = (OUT / "trace.txt").read_text().splitlines()
    assert len(lines) == 8
    for j, m in enumerate(names):
        assert all("fmacc.e4m3." + m in line for line in lines[j::4])
    cases = read("isa.csv")
    assert [r["mode"] for r in cases] == names
    for r in cases:
        op = OP[r["mode"]]
        assert int(r["funct7"]) == op and int(r["match"], 16) == (op << 25) | 11
        assert int(r["pairs"]) == 65536 and int(r["grid_and_special"]) == 530435
        assert (
            int(r["total"]) == int(r["bitwise"]) == 595971
            and r["fcsr_before"] == r["fcsr_after"] == "105"
        )
    sites = read("sites.csv")
    assert [r["mode"] for r in sites] == list(OP)
    for row in sites:
        op = OP[row["mode"]]
        if op:
            assert (
                int(row["funct7"]) == op
                and int(row["pack_sites"]) > 0
                and int(row["custom_mac_sites"]) > 0
            )
            assert int(row["scalar_fmadd_sites"]) == 0
        else:
            assert int(row["scalar_fmadd_sites"]) > 0 and int(row["custom_mac_sites"]) == 0
    print("Four opcodes, 2,383,884 guest cases and both scalar/native ELF layouts verified.")


def micro(check):
    counts = read("counts.csv")
    assert [int(r["funct7"]) for r in counts] == [0, 5]
    assert int(counts[1]["execute"]) == 40551040
    with np.load(OUT / "operands.npz") as data:
        sizes = [len(data["pack"]), len(data["fma"])]
        assert all((data["fma"][:, 0] & 0xFE00707F) == 0x0A00000B)
        assert data["fma"].shape == (sizes[1], 4)
    for r, n, step in zip(counts, sizes, [127, 8191]):
        assert int(r["sampled"]) == n == (int(r["execute"]) + step - 1) // step
        assert 0 < int(r["decode"]) <= int(r["execute"])
    rows = read("micro.csv")
    modes = {"legacy", "e4m7", "f16", "bf16", "f32"}
    allowed = {
        "handler": modes | {"pack"},
        "decode": modes,
        "round": modes - {"legacy"},
        "loop": {"control"},
        "registers": {"control"},
        "expand_pair": {"e4m3"},
    }
    assert {(r["stage"], r["mode"]) for r in rows} == {
        (k, v) for k, s in allowed.items() for v in s
    }
    assert len(rows) == 198 and len({int(r["cpu"]) for r in rows}) == 1
    summary = []
    for stage, choices in allowed.items():
        for m in sorted(choices):
            group = [r for r in rows if r["stage"] == stage and r["mode"] == m]
            assert sorted(int(r["round"]) for r in group) == list(range(1, 12))
            assert all(int(r["calls"]) == 96 * sizes[0 if m == "pack" else 1] for r in group)
            assert len({r["checksum"] for r in group}) == 1
            ns = [int(r["thread_ns"]) / int(r["calls"]) for r in group]
            assert min(ns) > 0
            summary.append(
                dict(
                    stage=stage,
                    mode=m,
                    rounds=len(ns),
                    median_ns=round(median(ns), 4),
                    min_ns=round(min(ns), 4),
                    max_ns=round(max(ns), 4),
                )
            )
    sums = {(r["stage"], r["mode"]): r["checksum"] for r in rows}
    for m in modes - {"legacy"}:
        assert sums["round", m] == sums["handler", m], m
    assert sums["handler", "legacy"] == sums["handler", "f32"] == sums["loop", "control"]
    write("components.csv", summary, check)
    print("18 microbenchmarks × 11 rounds, consistent checksums.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    instructions()
    networks(args.check)
    micro(args.check)
