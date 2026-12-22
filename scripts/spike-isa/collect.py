"""Dynamic call census on image 0, separate from all speed measurements."""
import subprocess
import numpy as np
from network import W, OUT, ARCH, command, elf, dump_csv


def collect():
    root = W / "count"
    cmd = command("e4m7")
    cmd[0] = root / "spike"
    cmd[3] = "--extlib=" + str(root / "count.so")
    run = subprocess.run(
        [*cmd, elf("e4m7"), "1", "0"], capture_output=True, check=True, timeout=200
    )
    (root / "log.txt").write_bytes(run.stderr)
    with np.load(ARCH) as ref:
        assert len(run.stdout) == 48 and run.stdout[:40] == ref["4-4-7-20"][0].tobytes()
    counts = {"decode": {}, "execute": {}}
    samples = []
    packs = []
    for line in run.stderr.decode().splitlines():
        kind, *fields = line.split(",")
        if kind in counts:
            op, n = map(int, fields)
            counts[kind][op] = n
        elif kind == "sample":
            samples.append(list(map(int, fields)))
        elif kind == "pack":
            packs.append(int(fields[0]))
    assert counts["execute"][5] == 40551040 and set(counts["execute"]) == {0, 5}, counts
    assert len(samples) == (counts["execute"][5] + 8190) // 8191
    assert len(packs) == (counts["execute"][0] + 126) // 127
    np.savez_compressed(
        OUT / "operands.npz", fma=np.asarray(samples, "<u4"), pack=np.asarray(packs, "<u4")
    )
    rows = []
    for op, name in [(0, "fcvt.e4m3.s"), (5, "fmacc.e4m3.e4m7")]:
        rows.append(
            dict(
                name=name,
                funct7=op,
                decode=counts["decode"][op],
                execute=counts["execute"][op],
                sampled=len(samples if op else packs),
            )
        )
    dump_csv(OUT / "counts.csv", rows)
    print(rows)


if __name__ == "__main__":
    collect()
