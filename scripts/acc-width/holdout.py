"""Balanced validation set disjoint from all four earlier samples."""
import io
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from inputs import check_files, work, sample, out


def prepare(final=False):
    check_files()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    table = pq.read_table("work/data/test.parquet")
    y = np.asarray(table["label"])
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
    assert len(used) == len(np.unique(used)) == 1500
    rng = np.random.default_rng(20261220)
    available = ~np.isin(np.arange(len(y)), used)
    ids = np.stack(
        [rng.choice(np.flatnonzero(available & (y == c)), 300, replace=False) for c in range(10)]
    ).T.ravel()
    assert len(np.unique(ids)) == 3000 and available[ids].all()

    def read(indices):
        x = np.stack(
            [
                np.asarray(
                    Image.open(io.BytesIO(table["img"][int(i)].as_py()["bytes"])).convert("RGB")
                ).transpose(2, 0, 1)
                for i in indices
            ]
        )
        return np.ascontiguousarray(
            (x.astype("f4") / 255 - np.array([0.485, 0.456, 0.406], "f4")[:, None, None])
            / np.array([0.229, 0.224, 0.225], "f4")[:, None, None]
        )

    assert read(old[:10]).tobytes() == Path("work/k1000/images.bin").read_bytes()[: 10 * 3072 * 4]
    split = "holdout"
    if final:
        split = "confirmation"
        valid = np.loadtxt(out / "holdout.csv", delimiter=",", dtype=int, skiprows=1)
        assert np.array_equal(valid, np.c_[ids, y[ids]])
        available[ids] = False
        ids = np.flatnonzero(available)
        assert len(ids) == 5500 and np.all(np.bincount(y[ids]) == 550)
    read(ids).tofile(work / f"{split}.bin")
    np.savetxt(
        out / f"{split}.csv",
        np.c_[ids, y[ids]],
        fmt="%d",
        delimiter=",",
        header="index,label",
        comments="",
    )
    print(split, len(ids), "images")


if __name__ == "__main__":
    prepare()
