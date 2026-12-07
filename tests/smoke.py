"""Run the small RISC-V program without writing to results/."""
import csv
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
build = root / 'work/build'
guest = build / 'dot.elf'
tools = root / 'work/tools/usr/bin'
for path in (guest, build / 'spike-stock', build / 'spike-approx', tools / 'dtc'):
    if not path.is_file():
        raise SystemExit(f'Нет {path}. Сначала выполните make setup.')

with (root / 'results/formats/dot.csv').open() as f:
    expected = {row['mode']: struct.pack('<4f', *(float(row[k]) for k in
                ('1', '16', '128', '2048'))) for row in csv.DictReader(f)}

with (root / 'results/e5m2/dot.csv').open() as f:
    rows = list(csv.DictReader(f))
    for name, mode in [('e5m2', 'wide'), ('e5m2_acc', 'narrow')]:
        values = {int(r['n']): float(r['result']) for r in rows
                  if r['format'] == 'E5M2' and r['mode'] == mode}
        expected[name] = struct.pack('<4f', *(values[n] for n in (1,16,128,2048)))

# Run away from the project so a simulator or profiler cannot overwrite files.
with tempfile.TemporaryDirectory() as tmp:
    for mode in ('stock', 'fp32', 'bf16', 'fp8', 'fp8_acc', 'e5m2', 'e5m2_acc'):
        exe = build / ('spike-stock' if mode == 'stock' else 'spike-approx')
        env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", SPIKE_APPROX_FMA=mode)
        actual = subprocess.check_output([exe, '--isa=rv64gc', '-m32', guest],
                                         env=env, cwd=tmp, timeout=30)
        if actual != expected[mode]:
            raise SystemExit(f'{mode}: выход отличается от results/formats/dot.csv')
        print(f'{mode:8}  OK  {struct.unpack("<4f", actual)}')
