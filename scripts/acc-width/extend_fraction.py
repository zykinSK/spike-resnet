"""Supplement the fixed selection run with E4M8 through E4M10 on the same inputs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from inputs import check_files, out, sample, weights
from plan import DEPTHS


def measure():
    from run import cl, compile_kernels, evaluate
    check_files()
    hashes = json.loads((out / 'manifest.json').read_text())['sha256']
    image_path = Path('work/k1000/images.bin')
    for p in (image_path, sample / 'sample.csv', Path('src/host/acc-width.cl'),
              out / 'selection.npz', *map(weights, DEPTHS)):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)], p
    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)
    print(q.device.name, flush=True)
    imgs = np.fromfile(image_path, '<f4').reshape(1000, 3, 32, 32)
    with np.load(out / 'selection.npz') as prev:
        extra = {k: prev[k] for k in ('indices', 'labels')}
        for m in (7, 8, 9, 10):
            kernels = compile_kernels(q, 4, 4, m)
            for d in DEPTHS:
                key = f'4-4-{m}-{d}'
                v = evaluate(d, 4, imgs, kernels, q)
                assert v.shape == (1000, 10) and np.isfinite(v).all()
                if m == 7:
                    assert v.tobytes() == prev[key].tobytes(), key
                else:
                    extra[key] = v
                print(key, int((v.argmax(1) == prev['labels']).sum()), flush=True)
    np.savez_compressed(out / 'extra-fraction.npz', **extra)


def summarize():
    rows = []
    ids, labels = np.loadtxt(sample / 'sample.csv', delimiter=',', dtype=int, skiprows=1).T
    with np.load(out / 'selection.npz') as prev, np.load(out / 'extra-fraction.npz') as extra:
        for bundle in (prev, extra):
            assert np.array_equal(bundle['indices'], ids) and np.array_equal(bundle['labels'], labels)
        for m in range(3, 11):
            for d in DEPTHS:
                pred = (prev if m <= 7 else extra)[f'4-4-{m}-{d}']
                assert pred.shape == (1000, 10) and np.isfinite(pred).all()
                correct = int((pred.argmax(1) == labels).sum())
                base = int((prev[f'0-8-23-{d}'].argmax(1) == labels).sum())
                rows.append([d, m, len(labels), correct, correct / 10, (base - correct) / 10])
    with (out / 'fraction-sweep.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['depth', 'fraction_bits', 'n', 'correct', 'accuracy_pct', 'loss_pp'])
        writer.writerows(rows)


if __name__ == '__main__':
    measure()
    summarize()
