"""Export the xfp12 sources, tests and frozen references without local builds."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'experiments/fp12/kit'
OUT = ROOT / 'spike-xfp12'
PATTERNS = """
docs/fp12.md docs/spike-isa.md docs/accumulator-width.md docs/fp12-alignment.md
experiments/fp12/run.mk experiments/spike-isa/run.mk
src/spike/*.h src/spike/*.cc src/guest/*.h src/guest/start.S src/guest/link.ld
src/guest/network.c src/guest/measure-network.c src/guest/dot.c
src/host/layer-precision.cpp src/host/acc-width.cl src/host/fp12-alignment.cpp
scripts/build/*.sh scripts/build/*.py scripts/spike-isa/*.py scripts/spike-isa/*.sh
scripts/fp12/*.py scripts/accumulation/layer_precision.py scripts/e5m2/run-native-fp8.py
scripts/acc-width/run.py scripts/acc-width/plan.py scripts/acc-width/inputs.py
scripts/acc-width/holdout.py scripts/acc-width/summary.py
scripts/resnet-1000/prepare.py scripts/resnet-depth/prepare.py
tests/fp12-* tests/fp32-vs-fp12.* tests/spike-isa-* tests/fp8-native-guest.c
tests/check_rounding.py tests/rounding.cpp
results/fp12/**/* results/spike-isa/* results/acc-width/*
results/resnet-1000/sample.csv results/resnet-1000/manifest.json results/resnet-1000/excluded.npz
results/resnet-depth/manifest.json results/fp8-accumulation/*-logits.npz
results/e5m2/selection.npz results/e5m2/bits/alignment.csv results/formats/predictions.csv
""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder):
    for pattern in PATTERNS:
        files = [p for p in ROOT.glob(pattern) if p.is_file() and not p.is_symlink()]
        if not files:
            raise FileNotFoundError(pattern)
        for src in files:
            dest = folder / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    for name in ('Makefile', 'example.cpp', 'trace.txt', 'README.md.in'):
        shutil.copy2(KIT / name, folder / name.removesuffix('.in'))

    # Keep local links portable. Only links to the larger study need GitHub.
    for doc in folder.rglob('*.md'):
        def link(match):
            raw = match[1]
            url = urlsplit(raw)
            if url.scheme or not url.path or (doc.parent / url.path).exists():
                return match[0]
            target = (doc.parent / url.path).resolve().relative_to(folder)
            if not (ROOT / target).exists() or doc == folder / 'README.md':
                raise FileNotFoundError(f'{doc.name}: {raw}')
            page = 'tree' if (ROOT / target).is_dir() else 'blob'
            suffix = '#' + url.fragment if url.fragment else ''
            return f'](https://github.com/zykinSK/spike-resnet/{page}/master/{target}{suffix})'

        doc.write_text(re.sub(r'\]\(([^)]+)\)', link, doc.read_text(encoding='utf-8')), encoding='utf-8')


def install(folder):
    manifest = OUT / '.bundle.json'
    if OUT.is_symlink() or manifest.is_symlink():
        raise SystemExit('Ожидался обычный каталог комплекта.')
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    current = {str(p.relative_to(folder)): digest(p) for p in folder.rglob('*') if p.is_file()}
    # A user may have compiled the example or edited a file in the exported copy.
    for name in current:
        p = OUT / name
        if not p.resolve().is_relative_to(OUT) or p.is_symlink():
            raise SystemExit(f'Недопустимый путь в комплекте: {p}')
        if p.exists() and digest(p) not in (previous.get(name), current[name]):
            raise SystemExit(f'Локальные изменения в {p}. Сохраните их перед обновлением.')
    shutil.copytree(folder, OUT, dirs_exist_ok=True)
    manifest.write_text(json.dumps(current, indent=2, sort_keys=True) + '\n')
    print(f'{OUT} — {len(current)} файлов')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        export(Path(temp))
        install(Path(temp))
