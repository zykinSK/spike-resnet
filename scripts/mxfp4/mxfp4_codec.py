"""Finite FP32 rows quantized along their last (reduction) dimension, OCP MX 1.0 §6.3."""
import ml_dtypes
import numpy as np

LEVELS = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], dtype=np.float32)

def pack(rows):
    if not np.isfinite(rows).all():
        raise ValueError("The inference codec expects finite model data")
    padding = -rows.shape[-1] % 32
    padded = np.pad(rows, ((0,0),(0,padding))) if padding else rows
    blocks = padded.reshape(len(rows), -1, 32)
    peak = np.abs(blocks).max(axis=-1)
    # frexp gives one more than floor(log2(peak)); the largest E2M1 power of two is four.
    exponent = np.where(peak == 0, -127, np.clip(np.frexp(peak)[1] - 3, -127, 127))
    normalized = np.ldexp(blocks, -exponent[...,None])
    codes = np.clip(normalized,-6,6).astype(ml_dtypes.float4_e2m1fn).view(np.uint8)
    packed = np.empty((*exponent.shape,17), np.uint8)
    packed[...,0] = exponent + 127
    packed[...,1:] = codes[...,::2] | (codes[...,1::2] << 4)
    return packed

def unpack(packed, terms):
    pairs = packed[...,1:]
    codes = np.empty((*pairs.shape[:-1],32),np.uint8)
    codes[...,::2] = pairs & 15
    codes[...,1::2] = pairs >> 4
    exp = packed[...,0].astype(np.int16)-127
    values = np.ldexp(LEVELS[codes],exp[...,None])
    return np.ascontiguousarray(values.reshape(len(packed),-1)[:,:terms])

def bf16(x):
    return np.ascontiguousarray(x.astype(ml_dtypes.bfloat16).astype(np.float32))
