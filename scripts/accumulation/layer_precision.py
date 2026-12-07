"""Test convolution and classifier accumulation independently on the prepared CIFAR sample."""
import csv
import ctypes
import subprocess
from pathlib import Path

import ml_dtypes
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

root = Path(__file__).resolve().parents[2]
build = root / "work/build"
out = root / "results/fp8-accumulation/layer-precision"
out.mkdir(exist_ok=True)
# Existing callers default to E4M3FN. Use a separate library to avoid
# changing any other experiment when replaying E5M2.
e5 = globals().get("USE_E5M2", False)
dtype = ml_dtypes.float8_e5m2 if e5 else ml_dtypes.float8_e4m3fn
lib = Path(globals().get("LIB_DIR", build)) / ("layer-e5m2.so" if e5 else "layer-precision.so")
subprocess.run(["g++", "-std=c++11", "-O3", "-march=native", "-fPIC", "-shared", *(["-DUSE_E5M2"] if e5 else []),
                root / "src/host/layer-precision.cpp", "-o", lib], check=True)
dll = ctypes.CDLL(str(lib))
accumulate = dll.accumulate
array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
accumulate.argtypes = [array, array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_bool, array]
accumulate.restype = None
blocked = dll.accumulate_blocks
blocked.argtypes = [array, array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, array]
blocked.restype = None

def operands(a):
    return np.ascontiguousarray(a.astype(dtype).astype(np.float32))

images = np.fromfile(build / "images.bin", "<f4").reshape(-1, 3, 32, 32)
flat = np.fromfile(build / "weights.bin", "<f4")
ref = np.load(build / "reference.npz")
labels, indices = ref["labels"], ref["indices"]
assert len(images) == len(labels) == len(indices) == 100

def network(batch, conv_narrow, wide_group=None, block_size=None, counts=None, formats=None, custom_accumulate=None, blocks_per_stage=3, parameters=None):
    flat = globals()["flat"] if parameters is None else parameters
    offset = 0
    group = 0
    layer_index = 0
    def compute(patches, channels, narrow):
        nonlocal offset, layer_index
        terms, sites = patches.shape
        end = offset + channels * terms
        if formats is None:
            weights = operands(flat[offset:end])
        else:
            weights, patches = formats.prepare(layer_index, flat[offset:end].reshape(channels, terms), patches)
            layer_index += 1
        bias = flat[end:end+channels]
        offset = end + channels
        sums = np.empty((channels, sites), np.float32)
        if counts is not None:
            outputs_per_image = channels * (sites // len(batch))
            counts[group] += terms * outputs_per_image
            if block_size:
                counts["joins"] += ((terms + block_size - 1) // block_size) * outputs_per_image
        if custom_accumulate is not None:
            custom_accumulate(np.ascontiguousarray(patches),weights,bias,channels,terms,sites,sums)
        elif block_size:
            blocked(np.ascontiguousarray(patches), weights, bias, channels, terms, sites, block_size, sums)
        else:
            accumulate(np.ascontiguousarray(patches), weights, bias, channels, terms, sites, narrow, sums)
        return sums

    def conv(x, channels, stride):
        n = len(x)
        padded = np.pad(x if formats is not None else operands(x), ((0,0), (0,0), (1,1), (1,1)))
        windows = sliding_window_view(padded, (3,3), axis=(2,3))[:, :, ::stride, ::stride]
        side = windows.shape[2]
        patches = windows.transpose(1,4,5,0,2,3).reshape(-1,n*side*side)
        return compute(patches, channels, conv_narrow and group != wide_group).reshape(channels,n,side,side).transpose(1,0,2,3)

    x = np.maximum(conv(batch, 16, 1), 0)
    for group, channels in enumerate((16,32,64), start=1):
        for _ in range(blocks_per_stage):
            stride = 1 if channels == x.shape[1] else 2
            mid = np.maximum(conv(x, channels, stride), 0)
            tail = conv(mid, channels, 1)
            if stride == 2:
                pad = channels // 4
                x = np.pad(x[:,:,::2,::2], ((0,0),(pad,pad),(0,0),(0,0)))
            x = np.maximum(tail + x, 0)
    planes = x.reshape(len(x),64,64)
    pool = np.zeros_like(planes[:,:,0])
    for site in range(64):
        pool += planes[:,:,site]
    patches = (pool / 64 if formats is not None else operands(pool / 64)).T
    group = 4
    head_start = offset
    wide = compute(patches, 10, False).T
    if block_size or formats is not None or custom_accumulate is not None:
        assert offset == len(flat)
        return wide, wide
    counts = None  # The two alternative classifier outputs share the same operation count.
    offset = head_start
    narrow = compute(patches, 10, True).T
    assert offset == len(flat)
    return wide, narrow

if __name__ == "__main__":
    modes = ("wide_wide", "wide_narrow", "narrow_wide", "narrow_narrow")
    outputs = {m: [] for m in modes}
    for start in range(0,len(images),5):
        batch = images[start:start+5]
        wide_wide, wide_narrow = network(batch, False)
        narrow_wide, narrow_narrow = network(batch, True)
        for m, values in zip(modes, (wide_wide,wide_narrow,narrow_wide,narrow_narrow)):
            outputs[m].append(values)
        if start == 0:
            for m, baseline in (("wide_wide","fp8"), ("narrow_narrow","fp8_acc")):
                expected = np.load(root / f"results/formats/{baseline}-logits.npy")[:len(batch)]
                np.testing.assert_array_equal(outputs[m][0].view("u4"),expected.view("u4"))
        print(f"{start+len(batch)}/{len(images)}",flush=True)

    logits = {m: np.concatenate(values) for m,values in outputs.items()}
    for m, baseline in (("wide_wide","fp8"), ("narrow_narrow","fp8_acc")):
        expected = np.load(root / f"results/formats/{baseline}-logits.npy")
        np.testing.assert_array_equal(logits[m][:len(expected)].view("u4"), expected.view("u4"))
    assert all(np.isfinite(a).all() for a in logits.values())
    np.savez_compressed(out / "logits.npz", indices=indices, labels=labels, **logits)
    pred = {m: a.argmax(1) for m,a in logits.items()}
    with (out/"predictions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["cifar_index","label",*modes])
        writer.writerows(zip(indices, labels, *pred.values()))
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["subset","n","conv_acc","classifier_acc","correct","changed_vs_wide_wide"])
        for name, sub in (("original30",slice(0,30)),("additional70",slice(30,100)),("all100",slice(None))):
            for m in modes:
                conv, head = ("FP32" if v=="wide" else "E4M3FN" for v in m.split("_"))
                writer.writerow([name,len(labels[sub]),conv,head,np.sum(pred[m][sub]==labels[sub]),
                                 np.sum(pred[m][sub]!=pred["wide_wide"][sub])])
    print((out/"summary.csv").read_text())
