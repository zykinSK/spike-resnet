"""Instrument the first 20 balanced samples, retaining the actual narrow path."""
import csv
import ctypes as ct
import subprocess
import numpy as np
from bit_sweep import setup, out, work, load

names = ["stem"] + [f"g{g}.b{b}.conv{c}" for g in (1,2,3) for b in (1,2,3)
                    for c in (1,2)] + ["classifier"]
metrics = ("steps nonzero stuck wide_stuck block_stuck nonzero_to_zero nonfinite "
           "sum_abs_product stuck_abs_product sum_abs_error stuck_before_cast max_abs_product "
           "max_abs_sum midpoint midpoint_stuck double_round first_rounded small_gap_subnormal example_s example_p result_nan result_inf result_zero accumulator_zero").split()


def save(name, rows):
    with (out/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bits(x):
    return f"{np.float32(x).view('u4'):08x}"


def code(x):
    return f"{np.asarray(x,dtype=api['dtype']).view('u1'):08b}"


def dot(x, w, bias, final):
    # With E5M2 factors the product is exact in FP32, even when subnormal in E5M2.
    s = wide = bias
    total, partial = bias, np.float32(0)
    rows = []
    for i, (a, b) in enumerate(zip(x, w), 1):
        xa, wb = np.array([a, b], dtype=api["dtype"]).astype("f4")
        p = xa*wb
        raw = s+p
        q = np.float32(api["dtype"](raw))
        wide += p
        partial = np.float32(api["dtype"](partial+p))
        subtotal = total+partial
        rows.append(dict(i=i, x32=bits(a), w32=bits(b), x8=code(xa), w8=code(wb),
                         x=float(xa), w=float(wb), product=float(p), before=float(s),
                         before32=bits(s), fma32=bits(raw), raw=float(raw), after8=code(q),
                         after=float(q), error=float(q)-float(s)-float(p), wide=float(wide),
                         block8_prefix=float(subtotal)))
        s = q
        if i%8 == 0:
            total, partial = subtotal, np.float32(0)
    assert np.array([s,wide,subtotal], dtype="f4").tobytes() == final.tobytes()
    return rows


class Inputs:
    def prepare(self, i, w, x):
        self.x, self.w = x, w
        return api["operands"](w), api["operands"](x)


def main():
    global api
    api = setup()
    lib = work/"trace.so"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", "-shared", "-fPIC",
                    "src/host/e5-trace.cpp", "-o", lib], check=True)
    trace = ct.CDLL(str(lib.resolve())).trace
    trace.argtypes = [api["array"]]*3 + [ct.c_int]*3 + [api["array"],
                    np.ctypeslib.ndpointer(np.float64), np.ctypeslib.ndpointer(np.int64)]
    trace.restype = None
    batch = np.fromfile("work/k1000/images.bin", "<f4").reshape(-1,3,32,32)[:20]
    rows, hist, baseline, inputs = [], [], [], Inputs()
    alignment = np.zeros((8, 2), dtype="i8")
    specials = []

    # Reconstruct the two post-ReLU paths from the raw convolution outputs.
    # Odd layers are the first convolutions of residual blocks.
    states = {}
    def post_relu(mode, i, y):
        c = len(y)
        side = int(np.sqrt(y.shape[1]//len(batch)))
        z = y.reshape(c,len(batch),side,side).transpose(1,0,2,3)
        if i and i%2==0:
            skip = states[mode]
            if skip.shape[1] != c:
                skip = np.pad(skip[:,:,::2,::2], ((0,0),(c//4,c//4),(0,0),(0,0)))
            z = z + skip
        z = np.maximum(z,0)
        if i%2==0:
            states[mode] = z
        return z

    def wide_layer(x,w,b,c,t,n,y):
        api["accumulate"](x,w,b,c,t,n,False,y)
        baseline.append(y.copy())

    def instrument(x,w,b,c,t,n,y):
        i = len(rows)
        stats = np.zeros(len(metrics))
        gaps = np.zeros_like(alignment)
        results = np.empty((3,c,n), dtype="f4")
        trace(x,w,b,c,t,n,results,stats,gaps)
        y[:], wide, block = results
        assert np.isfinite(results).all() and stats[0] == c*t*n
        assert len(baseline) == 20
        row = dict(layer=names[i], terms=t, outputs=c*n)
        row.update(zip(metrics[:20], stats[:20]))
        specials.append(dict(layer=names[i], steps=int(stats[0]),
                             product_zero=int(stats[0]-stats[1]),
                             **dict(zip(metrics[20:], map(int, stats[20:])))))
        assert stats[20] + stats[21] == stats[6]
        row.update(x_nonzero=np.count_nonzero(inputs.x), x_lost=np.count_nonzero(inputs.x)-np.count_nonzero(x),
                   w_nonzero=np.count_nonzero(inputs.w), w_lost=np.count_nonzero(inputs.w)-np.count_nonzero(w))
        for name, a, ref in [("local",y,wide), ("block",block,wide), ("propagated",y,baseline[i])]:
            row[name+"_sse"] = np.square(a.astype(float)-ref).sum()
            row[name+"_ss_ref"] = np.square(ref.astype(float)).sum()
            row[name+"_positive_flips"] = ((a>0)!=(ref>0)).sum()
        if i<19:
            lhs, rhs = post_relu("narrow",i,y), post_relu("wide",i,baseline[i])
            row.update(relu_off=np.count_nonzero((lhs==0)&(rhs>0)),
                       relu_on=np.count_nonzero((lhs>0)&(rhs==0)),
                       relu_sse=np.square(lhs.astype(float)-rhs).sum(),
                       relu_ss_ref=np.square(rhs.astype(float)).sum())
        rows.append(row)
        alignment[:] += gaps
        # Keep the original <=0 bucket for the existing per-layer report.
        gaps[1] += gaps[0]
        for k, (count, stuck) in enumerate(gaps[1:]):
            hist.append(dict(layer=names[i], gap=["<=0",1,2,3,4,5,">=6"][k],
                             count=count, stuck=stuck))
        if i==19:
            for mode in ("wide","narrow"):
                planes = states[mode].reshape(len(batch),64,64)
                pool = np.zeros_like(planes[:,:,0])
                for j in range(64):
                    pool += planes[:,:,j]
                if mode=="narrow":
                    assert np.array_equal((pool/64).T,inputs.x)
                else:
                    ref = np.empty_like(y)
                    api["accumulate"](np.ascontiguousarray(api["operands"](pool/64).T),
                                      w,b,c,t,n,False,ref)
                    assert np.array_equal(ref,baseline[i])
        if i in (0,19):
            for ch, j in ([(0,33)] if i==0 else [(0,0),(3,0)]):
                save(f"{names[i]}-{ch}.csv", dot(inputs.x[:,j], inputs.w[ch], b[ch], results[:,ch,j]))
        if i==0:
            # First interior site in channel order with a strictly opposite sign.
            mask = (y[:,:1024]*wide[:,:1024]<0).reshape(c,32,32)
            ch, r, col = np.argwhere(mask[:,1:-1,1:-1])[0]+[0,1,1]
            j = r*32+col
            print("stem flip", ch,r,col, results[:,ch,j], flush=True)
            save("stem-flip.csv", dot(inputs.x[:,j],inputs.w[ch],b[ch],results[:,ch,j]))
        print(names[i], round(100*stats[2]/stats[1],2), flush=True)

    for mode, cb, fmt in [("e5m2",wide_layer,None), ("e5m2_acc",instrument,inputs)]:
        logits = api["network"](batch,True,formats=fmt,custom_accumulate=cb)[0]
        assert logits.tobytes() == load(mode,"spike")[:len(batch)].tobytes()
    assert sum(r["steps"] for r in rows) == 40551040*len(batch)
    save("layers.csv", rows)
    save("gaps.csv", hist)
    save("special-values.csv", specials)
    save("alignment.csv", [dict(gap=k, count=n, stuck=u) for k,(n,u) in
                           zip(["<0",0,1,2,3,4,5,">=6"], alignment)])


if __name__ == "__main__":
    main()
