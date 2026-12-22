"""Descriptive coverage of the 500 earlier exploratory inputs outside the frozen splits."""
import io
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from accuracy import OUT, SPLITS, DEPTHS, cl, compile_kernels, evaluate, packed_model
from inputs import check_files


def main():
    check_files()
    table = pq.read_table("work/data/test.parquet")
    labels = np.asarray(table["label"])
    assert len(labels) == 10000
    seen = np.zeros(len(labels), dtype=bool)
    for split in SPLITS:
        with np.load(OUT / f"{split}.npz") as data:
            idx = data["indices"]
            assert not seen[idx].any() and np.array_equal(data["labels"], labels[idx])
            seen[idx] = True
    idx = np.flatnonzero(~seen)
    assert len(idx)==500 and np.all(np.bincount(labels[idx])==50)
    pixels = np.stack([np.asarray(Image.open(io.BytesIO(table["img"][int(i)].as_py()["bytes"]))
                                 .convert("RGB")).transpose(2,0,1) for i in idx])
    x = (pixels.astype("f4")/255 - np.array([.485,.456,.406],"f4")[:,None,None])
    x = np.ascontiguousarray(x / np.array([.229,.224,.225],"f4")[:,None,None])
    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    arrays = dict(indices=idx, labels=labels[idx])
    for key, spec in [("fp32",(0,8,23)), ("old",(4,4,7)), ("packed",(4,4,7))]:
        kernels = compile_kernels(q, *spec)
        for d in DEPTHS:
            prepared = packed_model(d)[0] if key=="packed" else None
            v = evaluate(d, spec[0], x, kernels, q, prepared=prepared)
            arrays[f"{key}-{d}"] = v
            print("exploratory",key,d,int((v.argmax(1)==labels[idx]).sum()),len(idx),flush=True)
    np.savez_compressed(OUT / "exploratory.npz", **arrays)


if __name__=="__main__":
    main()
