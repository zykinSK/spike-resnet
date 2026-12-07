"""Build portable archives from project files, excluding local builds and old deliveries."""
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[2]
dist = root / 'dist'
dist.mkdir(exist_ok=True)
slides = root / 'presentation/current'


def files(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file() and not p.is_symlink()
                  and not any(s.startswith('.') or s == '__pycache__' for s in p.relative_to(folder).parts)
                  and p.suffix not in ('.pyc', '.pyo', '.zip', '.tmp', '.bak'))


def build(name, entries):
    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        archive = Path(tmp) / name
        with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
            for path, target in entries:
                z.write(path, target)
        with ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f'Ошибка записи {bad}')
            print(f'{name}: {len(z.namelist())} файлов, {archive.stat().st_size / 2**20:.2f} МиБ')
        archive.replace(dist / name)


project = [root / f for f in ('README.md','Makefile','.gitignore','run.py','Запуск.desktop')]
for folder in ('docs','experiments','presentation','results','scripts','src','tests'):
    project.extend(files(root / folder))
build('spike-project.zip', ((p, Path('sim') / p.relative_to(root)) for p in project))
build('spike-conference.zip', ((p, p.relative_to(slides)) for p in files(slides)))
