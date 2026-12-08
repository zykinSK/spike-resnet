"""Offline consistency checks for the saved experiment bundle. Standard library only."""
import csv
import json
import math
from pathlib import Path
import re
from statistics import median
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
import zipfile

root = Path(__file__).resolve().parents[1]
results = root / 'results'


def require(condition, message):
    if not condition:
        raise SystemExit(f'Ошибка проверки: {message}')


def rows(name):
    with (results / name).open(encoding='utf-8', newline='') as f:
        data = list(csv.DictReader(f))
    require(data, f'пустой файл {name}')
    return data


def load(name):
    return json.loads((results / name).read_text(encoding='utf-8'))


def check_links():
    files = list(root.glob('*.md'))
    for folder in ('docs', 'experiments', 'scripts', 'src',
                   'tests', 'results', 'presentation'):
        files.extend((root / folder).rglob('*.md'))
    missing = []
    for doc in files:
        for raw in re.findall(r'\]\(([^)]+)\)', doc.read_text(encoding='utf-8')):
            link = urlsplit(raw.strip('<>'))
            if link.scheme or link.netloc or not link.path:
                continue
            target = (doc.parent / unquote(link.path)).resolve()
            if not target.is_relative_to(root) or not target.exists():
                missing.append(f'{doc.relative_to(root)} → {raw}')
    require(not missing, '\n'.join(missing))
    sections = sorted((root / 'experiments').glob('[0-9][0-9]-*'))
    require([p.name[:2] for p in sections] == [f'{i:02}' for i in range(1, 7)],
            'ожидалось шесть разделов')
    campaigns = [root / 'experiments' / folder for folder in ('resnet-1000', 'resnet-depth')]
    for section in sections + campaigns:
        require((section / 'README.md').is_file(), section)
        recipe = (section / 'run.mk').read_text()
        for path in re.findall(r'(?:scripts|tests)/(?:[\w.-]+/)*[\w.-]+', recipe):
            require((root / path).is_file(), path)
    print(f'Документация и команды основной и расширенных серий проверены ({len(files)} Markdown-файлов).')


def check_fp8():
    pred = rows('e5m2/predictions.csv')
    scores = rows('e5m2/classification.csv')
    require(len(pred) == 30 and len(scores) == 15, 'объём сравнения FP8')
    for r in scores:
        key = r['format'] + '_' + r['mode']
        require(sum(p[key] == p['label'] for p in pred) == int(r['correct']) and
                sum(p[key] != p['FP32_stock'] for p in pred) == int(r['changed_vs_stock']), key)
    tests = rows('e5m2/precision.csv')
    block, group = (results / 'e5m2/selected.txt').read_text().split()
    for choice, prefix, cost in [(block, 'block', 'joins'), (group, 'group', 'wide_fmas')]:
        options = [r for r in tests if r['split'] == 'selection' and r['mode'].startswith(prefix)]
        best = min(options, key=lambda r: (-int(r['correct']), int(r[cost]), r['mode']))
        require(best['mode'] == choice, 'подбор ' + prefix)
    hold = {r['mode'] for r in tests if r['split'] == 'holdout' and r['n'] == '200'}
    require({'wide','narrow',block,group} <= hold, 'проверка E5M2')
    times = rows('e5m2/timing.csv')
    stats = rows('e5m2/time-summary.csv')
    require(len(times) == 36 and len(stats) == 9, 'число замеров двух FP8')
    for r in stats:
        batch = [a for a in times if (a['format'],a['mode']) == (r['format'],r['mode'])]
        require(sorted(a['round'] for a in batch) == list('0123') and
                len({a['logits_sha256'] for a in batch}) == 1, 'повторы ' + r['mode'])
        seconds = [float(a['seconds']) for a in batch if a['round'] != '0']
        require([median(seconds),min(seconds),max(seconds)] ==
                [float(r[k]) for k in ('median','min','max')], 'время ' + r['mode'])
    for prefix in ['fp8','e5m2']:
        micro = rows('e5m2/micro-' + prefix + '.csv')
        require(len(micro) == 16 and len({r['loop_inst'] for r in micro}) == 1,
                'микротест ' + prefix)
    require(all(r['spike'] == r['reference'] for r in rows('e5m2/block-check.csv')),
            'неполные блоки')
    print('E4M3FN и E5M2. Проверены классы, выбор блока, повторы и медианы Spike.')


def check_k1000():
    sample = rows('resnet-1000/sample.csv')
    pred = rows('resnet-1000/predictions.csv')
    scores = rows('resnet-1000/accuracy.csv')
    progress = rows('resnet-1000/progress.csv')
    require(len(sample) == len(pred) == len({p['index'] for p in sample}) == 1000,
            'размер независимой выборки')
    require(all(sum(p['label'] == str(c) for p in sample) == 100 for c in range(10)),
            'баланс классов')
    require(all((a['index'],a['label']) == (b['index'],b['label']) for a,b in zip(sample,pred)),
            'порядок входов')
    for r in scores:
        key = r['engine'] + '_' + r['mode']
        correct = sum(p[key] == p['label'] for p in pred)
        require(int(r['n']) == 1000 and int(r['correct']) == correct and
                math.isclose(float(r['accuracy_pct']), correct / 10), key)
        if r['changed_vs_fp32']:
            require(int(r['changed_vs_fp32']) == sum(p[key] != p['host_stock'] for p in pred),key)
    require(len(progress) == 7, 'режимы расширенного прогона Spike')
    for r in progress:
        require(0 <= int(r['bitwise_equal_images']) == int(r['compared_to_host']) <=
                int(r['completed']) <= 1000, r['mode'])
    print('Независимая выборка из 1 000 входов. Проверены баланс, предсказания и объём сверки.')


def check_results():
    pred, times = rows('formats/predictions.csv'), rows('formats/timing.csv')
    summary = {r['mode']: r for r in rows('formats/summary.csv')}
    require(set(summary) == {'stock', 'fp32', 'bf16', 'fp8', 'fp8_acc'}, 'режимы FMA')
    for mode, row in summary.items():
        correct = sum(r[mode] == r['label'] for r in pred)
        changed = sum(r[mode] != r['stock'] for r in pred)
        require((len(pred), correct, changed) == tuple(int(row[k]) for k in
                ('n', 'correct', 'changed_vs_stock')), f'предсказания {mode}')
        seconds = [float(r['seconds_one_image']) for r in times if r['mode'] == mode]
        require(seconds and math.isclose(median(seconds), float(row['median_seconds'])),
                f'время {mode}')
    print(f'1. Предсказания и медианы времени в пяти режимах, входов {len(pred)}.')

    precision = {r['mode']: r for r in rows('fp8-accumulation/precision.csv') if r['split'] == 'holdout'}
    ext = load('fma-optimization/pilot/measurements.json')
    for mode, change in ext['holdout_vs_all_narrow'].items():
        delta = int(precision[mode]['correct']) - int(precision['narrow']['correct'])
        require(delta == change['gained'] - change['lost'], f'изменения классов {mode}')
    trends = load('bf16-vectorization/summary.json')
    sr = rows('stochastic-rounding/sr-accuracy.csv')
    require([int(r['correct']) for r in sr if r['mode'].startswith('seed')] == trends['correct'],
            'стохастическое округление')
    print('2. Блочное накопление и пять запусков со случайным округлением.')

    formats = rows('mxfp4/formats.csv')
    for row in formats:
        require(int(row['total_bytes']) == int(row['weight_bytes']) + int(row['fp32_bias_bytes']),
                f"размер {row['mode']}")
    hold = {r['mode']: r for r in formats if r['split'] == 'holdout'}
    ratio = int(hold['bf_bf']['total_bytes']) / int(hold['first_last']['total_bytes'])
    print(f'3. Размеры параметров MXFP4 и BF16. Отношение размеров {ratio:.2f}.')

    profile = ext['samples']
    require(0 < profile['arithmetic_inside_fmadd'] <= profile['fmadd_instruction'] <= profile['total'],
            'доли профиля FMA')
    conv = rows('mxfp4/spike-conv.csv')
    for uses in ('1', '2', '8'):
        sample = [r for r in conv if r['uses'] == uses]
        require(sorted((r['pair'], r['mode']) for r in sample) ==
                [(str(i), mode) for i in range(1, 5) for mode in ('packed', 'pre')],
                f'парные замеры распаковки, вызовов {uses}')
    print('4. Профиль FMA и пары замеров распаковки.')

    network = rows('fma-optimization/main/network.csv')
    for item in load('fma-optimization/main/network-summary.json'):
        model = item['model']
        runs = [r for r in network if r['weights'] == model]
        require(sorted((r['pair'],r['mode']) for r in runs) ==
                [('1','base'),('1','zero'),('2','base'),('2','zero')], f'пары {model}')
        require(len({(r['logits_sha256'],r['infer_inst'],r['setup_inst']) for r in runs}) == 1,
                f'контрольные суммы или счётчики {model}')
        for mode in ('base', 'zero'):
            t = median(float(r['seconds']) for r in runs if r['mode'] == mode)
            require(math.isclose(t, item['seconds_' + mode]), f'время сети {model}')
        layers = rows(f'fma-optimization/main/layers-{model}.csv')
        for key in ('calls', 'hits'):
            require(sum(int(r[key]) for r in layers) == item[key], f'счётчик {key} у {model}')
    print('5. Парные времена, хеши выходов и послойные счётчики обеих моделей.')

    vector = rows('bf16-vectorization/vector.csv')
    require(len(vector) == 25 and len({(r['output_sha256'],r['fflags']) for r in vector}) == 1,
            'выходы векторной свёртки и флаги')
    base = {r['round']: float(r['seconds']) for r in vector if r['mode'] == 'scalar'}
    for item in trends['vector']:
        runs = [r for r in vector if r['mode'] == item['mode'] and int(r['vlen']) == item['vlen']]
        require(len(runs) == 5 and {r['round'] for r in runs} == set(base), 'раунды свёртки')
        speed = median(base[r['round']] / float(r['seconds']) for r in runs)
        require(math.isclose(speed,item['speedup']) and
                all(int(r['kernel_inst']) == item['inst'] for r in runs), 'векторная сводка')
    print('6. Ускорение свёртки, число инструкций, хеши выходов и флаги.')


def check_native50():
    sample = rows('resnet-50-native/sample.csv')
    require(sample == rows('resnet-1000/sample.csv')[:50], 'выборка новых инструкций')
    native = rows('resnet-50-native/summary.csv')
    require(len(native) == len({row['mode'] for row in native}) == 14 and
            all(int(row['images']) == 50 for row in native), '14 режимов по 50 входов')
    require(all(int(row['bitwise_logits']) == 500 for row in native if row['mode'] != 'bf16-narrow'),
            'побитовая сверка 13 сопоставимых режимов')
    timings = rows('resnet-50-native/timing-summary.csv')
    runs = rows('resnet-50-native/timing.csv')
    require(len(timings) == len({row['mode'] for row in timings}) == 7 and len(runs) == 28,
            'семь серий по две пары')
    for row in timings:
        group = [run for run in runs if run['mode'] == row['mode']]
        require(len(group) == 4 and len({run['cpu'] for run in group}) == 1 and
                len({run['logits_sha256'] for run in group}) == 1, 'парность замеров новых инструкций')
        ratios = []
        for pair in ('1', '2'):
            measured = sorted((run for run in group if run['pair'] == pair), key=lambda run: run['position'])
            order = ['old', 'new'] if pair == '1' else ['new', 'old']
            require([run['path'] for run in measured] == order, 'чередование порядка')
            by_path = {run['path']: run for run in measured}
            ratios.append(float(by_path['old']['seconds']) / float(by_path['new']['seconds']))
        require(math.isclose(median(ratios), float(row['paired_speedup'])), 'медиана парного ускорения')
    print('Новые инструкции. Проверены 50 входов, 14 режимов и семь парных серий.')


def check_presentation():
    folder = root / 'presentation/current'
    namespaces = {
        'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
        'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
        'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    }
    with zipfile.ZipFile(folder / 'spike-resnet-defense.pptx') as deck:
        require(deck.testzip() is None, 'повреждён файл презентации')
        expected = set(range(1, 24))
        slide_numbers = {int(m[1]) for name in deck.namelist()
                         if (m := re.fullmatch(r'ppt/slides/slide(\d+)\.xml', name))}
        require(slide_numbers == expected, 'ожидались 23 слайда')
        summary = ET.fromstring(deck.read('ppt/slides/slide19.xml'))
        require(len(summary.findall('.//c:chart', namespaces)) == 2, 'графики результатов на слайде 19')
        accuracy = ET.fromstring(deck.read('ppt/slides/slide17.xml'))
        require(len(accuracy.findall('.//c:chart', namespaces)) == 2, 'графики точности на слайде 17')
        timing = ET.fromstring(deck.read('ppt/slides/slide18.xml'))
        require(len(timing.findall('.//a:tbl', namespaces)) == 1, 'таблица замеров на слайде 18')
        for speaker, slide_range in [(1, range(1, 9)), (2, range(9, 24))]:
            script = (folder / f'speaker-{speaker}.md').read_text(encoding='utf-8')
            entries = re.split(r'^## Слайд (\d+)\. ', script, flags=re.MULTILINE)
            require(list(map(int, entries[1::2])) == list(slide_range), 'порядок реплик')
            for number, entry in zip(slide_range, entries[2::2]):
                notes = ET.fromstring(deck.read(f'ppt/notesSlides/notesSlide{number}.xml'))
                texts = [node.text for node in notes.findall('.//a:t', namespaces) if node.text]
                require(texts and texts[0] == f'Докладчик {speaker}', f'заметки слайда {number}')
                narrative = texts[1:texts.index('Источники')] if 'Источники' in texts else texts[1:]
                require(narrative and all(line in entry for line in narrative),
                        f'текст докладчика для слайда {number}')
    print('Проверены 23 слайда, исходные графики, новые таблицы, диаграммы и заметки.')


if __name__ == '__main__':
    check_links()
    check_results()
    check_fp8()
    check_k1000()
    check_native50()
    check_presentation()
    print('Проверка сохранённых данных завершена. Новые замеры не запускались.')
