"""Offline consistency checks for the saved experiment bundle. Standard library only."""
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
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
    print(f'Проверены локальные ссылки в {len(files)} файлах Markdown.')


def check_experiments():
    experiments = root / 'experiments'
    sections = sorted(experiments.glob('[0-9][0-9]-*'))
    require([p.name for p in sections] == ['01-formats', '02-accumulation'],
            'нет основных разделов FP8')
    required = {
        'e5m2': {'e5m2', 'fp8-network', 'e5m2-cross', 'e5m2-bits'},
        'acc-width': {'acc-width', 'acc-width-verify'},
        'spike-isa': {'spike-isa', 'spike-isa-demo', 'spike-isa-verify'},
        'fp12': {'fp12-check', 'fp12-demo', 'fp12-study', 'fp12-verify', 'fp12-vs-fp32'},
        'resnet-1000': {'k1000', 'k1000-prepare'},
        'resnet-depth': {'depth-prepare', 'depth-start', 'depth-verify'},
    }
    index = (experiments / 'README.md').read_text(encoding='utf-8')
    folders = {p.parent.name for p in experiments.glob('*/run.mk')}
    folders.update(p.name for p in sections)
    require(required.keys() <= folders, f'нет разделов {sorted(required.keys() - folders)}')
    owners = {}
    for folder in sorted(folders):
        section = experiments / folder
        require(f']({folder}/README.md)' in index, f'нет ссылки на {folder} в карте экспериментов')
        for filename in ('README.md', 'run.mk'):
            require((section / filename).is_file(), section / filename)
        recipe = (section / 'run.mk').read_text(encoding='utf-8')
        targets = re.findall(r'^([\w-]+):(?!=)', recipe, re.MULTILINE)
        require(targets, f'нет команд в {section}/run.mk')
        missing_targets = required.get(folder, set()).difference(targets)
        require(not missing_targets, f'{folder}: нет команд {sorted(missing_targets)}')
        for target in targets:
            require(target not in owners, f'команда {target} повторяется в {owners.get(target)} и {folder}')
            owners[target] = folder
        for path in re.findall(r'(?:scripts|tests)/(?:[\w.-]+/)*[\w.-]+', recipe):
            require((root / path).is_file(), path)
    print(f'Проверены {len(folders)} разделов и {len(owners)} команд экспериментов.')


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
    require(len({r['mode'] for r in scores if r['engine'] == 'host'}) == 22,
            'ожидалось 22 конфигурации на хосте')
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


def check_stem_trace():
    def decode(byte):
        sign = -1 if byte & 128 else 1
        exponent = (byte >> 2) & 31
        fraction = byte & 3
        units = ((4 + fraction) << (exponent - 1)) if exponent else fraction
        return Fraction(sign * units, 65536)

    grid = {code: decode(code) for code in range(256) if (code & 127) < 124}
    trace = rows('e5m2/bits/stem-flip.csv')
    require(len(trace) == 27, 'длина свёртки')
    narrow = exact = Fraction(float(trace[0]['before']))
    error = Fraction(0)
    for step, row in enumerate(trace, 1):
        product = grid[int(row['x8'], 2)] * grid[int(row['w8'], 2)]
        require(product == float(row['product']) and narrow == float(row['before']),
                f'вход FMA на шаге {step}')
        raw = narrow + product
        nearest = min(grid, key=lambda code: (abs(grid[code] - raw), code & 1))
        require(nearest == int(row['after8'], 2) and grid[nearest] == float(row['after']),
                f'округление E5M2 на шаге {step}')
        narrow = grid[nearest]
        exact += product
        error += Fraction(float(row['error']))
        require(error == narrow - exact, f'накопленная ошибка на шаге {step}')
    require(narrow < 0 < exact == float(trace[-1]['wide']), 'смена знака перед ReLU')
    print('Проверены 27 шагов E5M2, сумма ошибок и смена знака перед ReLU.')


def check_fp8_decision():
    pred = rows('resnet-1000/predictions.csv')
    cross = rows('e5m2/bits/cross.csv')
    depth = rows('resnet-depth/predictions.csv')
    require(len(pred) == len(cross) == len(depth) == 1000, 'объём сравнения FP8')
    for base, pair, model in zip(pred, cross, depth):
        require(all(base[key] == pair[key] == model[key] for key in ('index', 'label')),
                'порядок входов при сравнении FP8')
        require(pair['e4_e4'] == base['spike_fp8_acc'] and
                pair['e5_e5'] == base['spike_e5m2_acc'], 'контрольные режимы FP8')
        require(all(0 <= int(pair[key]) < 10 for key in ('e4_e5', 'e5_e4')),
                'класс в перекрёстном опыте FP8')
    counts = {key: sum(row[key] == row['label'] for row in cross)
              for key in ('e4_e4', 'e4_e5', 'e5_e4', 'e5_e5')}
    require(counts == {'e4_e4': 799, 'e4_e5': 343, 'e5_e4': 764, 'e5_e5': 286},
            'результаты перекрёстного опыта FP8 не совпадают с отчётом')
    print('Перекрёстный опыт FP8, верно из 1 000 (множители_сумма):', counts)

    scores = {(row['depth'], row['mode']): int(row['correct'])
              for row in rows('resnet-depth/accuracy.csv')}
    modes = ('fp8', 'e5m2', 'fp8_block8', 'e5m2_block8', 'fp8_acc', 'e5m2_acc')
    losses = {mode: [] for mode in modes}
    for size in ('20', '56', '110'):
        for mode in ('stock', *modes):
            key = f'r{size}_{mode}'
            correct = sum(row[key] == row['label'] for row in depth)
            require(correct == scores[size, mode], f'точность {key}')
            if mode != 'stock':
                losses[mode].append(scores[size, 'stock'] - correct)
    worst = {mode: max(values) for mode, values in losses.items()}
    require([worst[mode] for mode in modes] == [6, 12, 13, 26, 112, 707],
            'изменились худшие потери FP8, пересмотрите вывод отчёта')
    print('Среди шести исходных схем FP8 наименьшая худшая потеря у E4M3FN с FP32 — 0,6 п.п.')


def check_acc_width():
    data = rows('acc-width/summary.csv')
    expected = {'selection': (1000, 26), 'holdout': (3000, 7), 'confirmation': (5500, 3)}
    manifest = load('acc-width/manifest.json')
    require(len(data) == 108, 'число строк серии накопителей')
    eligible = None
    for split, (n, count) in expected.items():
        group = [r for r in data if r['split'] == split]
        formats = {'-'.join(map(str, spec)) for spec in manifest[split]}
        scores = {(r['format'], r['depth']): int(r['correct']) for r in group}
        require(len(formats) == count and len(group) == count * 3 and
                set(scores) == {(f, d) for f in formats for d in ('20', '56', '110')}, split)
        passed = set()
        for fmt in formats:
            parts = [r for r in group if r['format'] == fmt]
            losses = [scores['0-8-23', r['depth']] - int(r['correct']) for r in parts]
            ok = 100 * max(losses) <= n
            for r, loss in zip(parts, losses):
                require(int(r['n']) == n and int(r['broken']) - int(r['fixed']) == loss
                        and int(r['pass_1pp']) == ok and float(r['loss_pp']) == round(100*loss/n, 4),
                        f'{split} {fmt} ResNet-{r["depth"]}')
            if ok and fmt != '0-8-23':
                passed.add(fmt)
        eligible = passed if eligible is None else eligible & passed
        if split == 'holdout':
            require('4-5-5' not in passed and '4-4-7' in eligible, 'проверка E5M5 и E4M7')
        if split == 'confirmation':
            require([scores['0-8-23', d] - scores['4-4-7', d] for d in ('20', '56', '110')]
                    == [6, 11, 20] and '4-4-7' in eligible, 'финальный результат E4M7')
    print('Подбор накопителя. E4M7 прошёл порог 1 п.п. на всех трёх этапах.')


def check_spike_isa():
    modes = {'stock', 'hook', 'legacy', 'f32', 'bf16', 'f16', 'e4m7'}
    runs = rows('spike-isa/runs.csv')
    trials = {(int(r['row']), r['mode']): r for r in runs}
    require(len(runs) == 77 and set(trials) == {(i,m) for i in range(11) for m in modes},
            'полнота раундов Spike')
    for i in range(11):
        require(len({trials[i,m]['logits_hex'] for m in ('hook','legacy','f32')}) == 1,
                f'несовпадение широкой суммы FP32 на входе {i}')
        require(all(int(trials[i,m]['warmup']) == (i == 10) and
                    len(bytes.fromhex(trials[i,m]['logits_hex'])) == 40 for m in modes),
                f'прогрев и длина логитов на входе {i}')
    summary = rows('spike-isa/summary.csv')
    require({s['mode'] for s in summary} == modes, 'семь режимов Spike')
    for s in summary:
        mode = s['mode']
        ns = [int(trials[i,mode]['elapsed_ns']) for i in range(10)]
        ratios = [int(trials[i,'hook']['elapsed_ns']) / t for i,t in enumerate(ns)]
        require(float(s['hook_over_mode_median']) == round(median(ratios),5) and
                float(s['median_s']) == round(median([t / 1e9 for t in ns]),6),
                f'время и парное ускорение {mode}')
    require(sum(int(r['bitwise']) for r in rows('spike-isa/isa.csv')) == 2383884,
            'граничные тесты четырёх инструкций')
    print('Проверены семь режимов Spike, парные ускорения и совпадение трёх реализаций FP32-суммы.')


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
    require({k: (int(v['n']), int(v['correct'])) for k, v in precision.items()} ==
            {'wide': (200, 186), 'narrow': (200, 150), 'block8': (200, 184), 'group3': (200, 157)},
            'точность накопления на контрольной выборке')
    sr = rows('stochastic-rounding/sr-accuracy.csv')
    require([r['mode'] for r in sr] == ['rne'] + [f'seed{i}' for i in range(5)],
            'режимы округления')
    for r in sr:
        require(int(r['correct']) == int(sr[0]['correct']) + int(r['fixed']) - int(r['broken'])
                and int(r['fixed']) + int(r['broken']) <= int(r['changed_vs_rne']), r['mode'])
    print('2. Блочное накопление и пять запусков со случайным округлением.')


def check_presentation():
    folder = root / 'presentation/current'
    for speaker in ('speaker-1.md', 'speaker-2.md'):
        notes = (folder / speaker).read_text(encoding='utf-8')
        for path in re.findall(r'\b(?:results|scripts|tests|src|docs)/[\w/.-]+', notes):
            require((root / path.rstrip('.,')).exists(), f'{speaker} → {path}')
    namespaces = {
        'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
        'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
        'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    }
    with zipfile.ZipFile(folder / 'spike-resnet-defense.pptx') as deck:
        require(deck.testzip() is None, 'повреждён файл презентации')
        expected = set(range(1, 22))
        slide_numbers = {int(m[1]) for name in deck.namelist()
                         if (m := re.fullmatch(r'ppt/slides/slide(\d+)\.xml', name))}
        require(slide_numbers == expected, 'ожидался 21 слайд')
        table_rows = {3: [3, 3], 4: [4], 6: [4], 7: [5], 8: [7, 4], 9: [5, 4], 10: [7, 1],
                      13: [3], 14: [3], 20: [5, 4]}
        chart_slides = {4, 5, 7, 11}
        for number in sorted(expected):
            page = ET.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            require(len(page.findall('.//c:chart', namespaces)) == int(number in chart_slides),
                    f'диаграммы на слайде {number}')
            tables = page.findall('.//a:tbl', namespaces)
            actual_rows = [len(t.findall('a:tr', namespaces)) for t in tables]
            require(actual_rows == table_rows.get(number, []),
                    f'таблицы и число строк на слайде {number}')
        chart_files = [name for name in deck.namelist()
                       if re.search(r'/charts/chart\d+\.xml$', name)]
        require(len(chart_files) == 4, 'графики точности ResNet и сумм свёртки')
        chart_values = {}
        for name in chart_files:
            chart = ET.fromstring(deck.read(name))
            series = [float(node.text) for node in chart.findall('.//c:val//c:pt/c:v', namespaces)]
            chart_values[len(series)] = series
        accuracy = {r['mode']: int(r['correct']) / int(r['n'])
                    for r in rows('resnet-1000/accuracy.csv') if r['engine'] == 'host'}
        formats = ['stock', 'bf16', 'fp8', 'e5m2', 'mx_mx']
        require(chart_values.get(5) == [accuracy[k] for k in formats],
                'точность на слайде 4 не совпадает с результатами ResNet-20')
        cross = rows('e5m2/bits/cross.csv')
        sum_accuracy = [accuracy['fp8'], accuracy['e5m2']]
        for key in ('e4_e4', 'e5_e4', 'e4_e5', 'e5_e5'):
            sum_accuracy.append(sum(r[key] == r['label'] for r in cross) / len(cross))
        require(chart_values.get(6) == sum_accuracy,
                'точность на слайде 5 не совпадает с перекрёстным опытом')
        original = {(int(r['depth']), r['format']): int(r['correct'])
                    for r in rows('acc-width/summary.csv') if r['split'] == 'selection'}
        sweep = rows('acc-width/fraction-sweep.csv')
        by_width = {(int(r['depth']), int(r['fraction_bits'])): r for r in sweep}
        keys = [(d, m) for d in (20, 56, 110) for m in range(3, 11)]
        require(len(sweep) == len(keys) and set(by_width) == set(keys),
                'полнота измерений E4M3–E4M10')
        expected_accuracy = []
        for d, m in keys:
            row = by_width[d, m]
            count = int(row['correct'])
            require(int(row['n']) == 1000 and 0 <= count <= 1000
                    and float(row['accuracy_pct']) == count / 10
                    and float(row['loss_pp']) == (original[d, '0-8-23'] - count) / 10
                    and (m > 7 or count == original[d, f'4-4-{m}']),
                    f'ошибка в измерениях ResNet-{d} с E4M{m}')
            expected_accuracy.append(count / 1000)
        require(chart_values.get(24) == expected_accuracy,
                'точность трёх сетей на слайде 11 расходится с подбором ширины накопителя')
        path = rows('e5m2/bits/stem-flip.csv')
        expected_sums = []
        for field in ('wide', 'after'):
            expected_sums.append(float(path[0]['before']))
            expected_sums.extend(float(step[field]) for step in path)
        actual_sums = chart_values.get(56, [])
        require(len(actual_sums) == len(expected_sums) == 56 and
                all(math.isclose(x, y) for x, y in zip(actual_sums, expected_sums)),
                'траектории сумм на слайде 7 расходятся с трассой свёртки')

        def table_body(number, index=0):
            page = ET.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            table = page.findall('.//a:tbl', namespaces)[index]
            return [[''.join(t.text or '' for t in cell.findall('.//a:t', namespaces))
                     for cell in row.findall('a:tc', namespaces)]
                    for row in table.findall('a:tr', namespaces)[1:]]

        def decimal(value):
            return f'{float(value):.2f}'.replace('.', ',')

        special = rows('e5m2/bits/special-values.csv')
        steps, nan, inf, zeros, product_zeros = (
            sum(int(r[k]) for r in special)
            for k in ('steps', 'result_nan', 'result_inf', 'result_zero', 'product_zero'))
        require(steps == 811020800 and nan == inf == 0 and table_body(8, 1) == [
            ['NaN', '0', '0%'], ['±Inf', '0', '0%'],
            ['±0', f'{zeros:,}'.replace(',', ' '), f'{100 * zeros / steps:.3f}%'.replace('.', ',')]],
            'особые значения результатов FMA на слайде 8')

        gaps = rows('e5m2/bits/alignment.csv')
        pairs = sum(int(r['count']) for r in gaps)
        require([r['gap'] for r in gaps] == ['<0', '0', '1', '2', '3', '4', '5', '>=6'],
                'интервалы разности экспонент')
        groups = [gaps[:1], gaps[1:2], gaps[2:4], gaps[4:5], gaps[5:6], gaps[6:]]
        for row, group in zip(table_body(8), groups):
            count = sum(int(r['count']) for r in group)
            stuck = sum(int(r['stuck']) for r in group)
            ratio = 100 * stuck / count
            unchanged = ('0%' if not stuck else '100%' if stuck == count else
                         '< 0,001%' if ratio < 0.001 else decimal(ratio) + '%')
            require(row[2:] == [decimal(100 * count / pairs) + '%', unchanged],
                    f'доли операций при Δ = {row[0]} на слайде 8')

        packed = {r['gap']: r for r in rows('fp12/alignment/gaps.csv') if r['term'] == 'later'}
        require(all(r['stuck'] == r['count'] for r in gaps[6:]), 'поглощение при Δ ≥ 5 в E5M2')
        for row, keys in zip(table_body(9), [('5', '6', '7'), ('8',), ('9',), ('>=10',)]):
            count = sum(int(packed[k]['pairs']) for k in keys)
            unchanged = sum(int(packed[k]['unchanged']) for k in keys)
            changed = '0%' if count == unchanged else f'{100 * (count - unchanged) / count:.3f}%'
            require(row[1:] == ['0%', changed.replace('.', ',')], f'сдвиг на слайде 9, {row[0]}')
        control = rows('fp12/alignment/accuracy.csv')
        require([r['mode'] for r in control] == ['normal', 'drop_ge_5', 'drop_ge_8']
                and [row[1:] for row in table_body(9, 1)] == [
                    [r['correct'], f"{100 * int(r['correct']) / int(r['n']):.1f}%".replace('.', ',')]
                    for r in control], 'точность при пропуске произведений на слайде 9')

        # R-type fields for fmacc.e4m3.e4m7.p a2, a1, a3 in the Spike trace.
        fields, decoded = table_body(14)
        require(fields == [f'{value:0{width}b}' for value, width in
                           [(9, 7), (13, 5), (11, 5), (0, 3), (12, 5), (0x0b, 7)]]
                and int(''.join(fields), 2) == 0x12D5860B
                and decoded == ['9', 'a3', 'a1', '0', 'a2', 'custom-0'],
                'код инструкции и регистры на слайде 14')

        # Repeat the worked example using exact fractions, independently of Spike.
        x, acc = Fraction(15, 8), Fraction(1, 128)
        # Each of the 16 equal positions represents one hexadecimal digit.
        registers = ET.fromstring(deck.read('ppt/slides/slide13.xml'))
        table = registers.find('.//a:tbl', namespaces)
        for row, name, packed in zip(table.findall('a:tr', namespaces),
                                     ('a2', 'a1', 'a3'), ('040', '3F', '3F')):
            cells = [''.join(t.text or '' for t in cell.findall('.//a:t', namespaces))
                     for cell in row.findall('a:tc', namespaces)]
            require(name in cells[0] and cells[1:-1] == [''] * (16 - len(packed)) + list(packed)
                    and cells[-1].split()[0] == str(4 * len(packed)),
                    'назначение и занятые разряды регистров на слайде 13')
        coeff = int(x * 512)
        product, addend = coeff**2, int(acc * 2**18)
        units = product + addend

        def visible(number):
            page = ET.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            return ' '.join(n.text or '' for n in page.findall('.//a:t', namespaces))

        require(all(f'{n:,}'.replace(',', ' ') in visible(8) for n in (steps, pairs))
                and decimal(100 * product_zeros / steps) + '%' in visible(8),
                'объём выборки и доля нулевых произведений на слайде 8')

        for number, minimum in [(12, 10), (13, 1), (14, 3), (15, 6), (16, 3),
                                (17, 4), (18, 8), (19, 6)]:
            page = ET.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            require(len(page.findall('.//p:cxnSp', namespaces)) >= minimum,
                    f'связи на схеме слайда {number}')
        require(all(item in visible(12) for item in
                    ('__asm__', 'GCC', 'demo.elf', 'xfp12.so', 'Spike', 'execute',
                     'fp12::fma', 'WRITE_RD', '0x462')), 'полный путь вызова FMA на слайде 12')
        require(all(label in visible(18) for label in (
            f'{coeff} × {coeff}', f'{product:,}'.replace(',', ' '),
            f'64 << 5 = {addend:,}'.replace(',', ' '), f'{units:,}'.replace(',', ' '),
            str(float(x * x + acc)).replace('.', ','))),
            'точное произведение и слагаемое в одном масштабе на слайде 18')
        rounded = round((x * x + acc) * 64)
        code = (8 << 7) + rounded - 128
        word = int(''.join(fields), 2)
        require(all(fragment in visible(13) for fragment in
                    ('__asm__', '.insn r 0x0b,0,9,%0,%1,%2', '"+r"(rd)',
                     '.insn r 0x0b,0,9,a2,a1,a3', 'GCC')),
                'ассемблерная вставка и вывод GCC на слайде 13')
        require(all(fragment in visible(14) for fragment in
                    ('fp12-guest.o', 'link.ld', 'demo.elf', f'0x{word:08X}')),
                'ассемблирование и компоновка на слайде 14')
        require(all(fragment in visible(15) for fragment in
                    ('xfp12_t', 'extension_t', 'REGISTER_EXTENSION', 'get_instructions',
                     'get_disasms', 'execute', 'fmacc.e4m3.e4m7.p')),
                'регистрация и дизассемблирование на слайде 15')
        require(all(fragment in visible(16) for fragment in
                    ('--extlib=', '--extension=xfp12', '0xFE00707F', f'0x{word & 0xFE00707F:08X}')),
                'регистрация и загрузка расширения xfp12 на слайде 16')
        require('fp12::fma' in visible(18) and 'WRITE_RD' in visible(17)
                and f'0x{code:03X}' in visible(17), 'вызов FMA и запись результата')
        require(all(fragment in visible(17) for fragment in (
            'const uint32_t a=RS1;', 'result=fp12::fma(a,RS2,READ_REG(insn.rd()));',
            'WRITE_RD(result);', 'return pc+4;')), 'ветвь FMA в execute на слайде 17')
        require(all(fragment in visible(18) for fragment in (
            '0x7C0', '±∞', '−0', '255,5', '2⁻¹³')), 'особые значения E4M7 на слайде 18')
        # Decode the original FP32 inputs, not the precomputed E5M2 columns.
        def fp32(raw):
            return struct.unpack('>f', bytes.fromhex(raw))[0]

        def quantize(value, fraction_bits):
            shift = max(math.frexp(abs(value))[1] - 1, -6) - fraction_bits
            return math.ldexp(round(math.ldexp(value, -shift)), shift)

        total = quantize(fp32(path[0]['before32']), 7)
        require(total == 1.15625, 'округление смещения в E4M7')
        for step in path[:5]:
            prev = total
            act, weight = (quantize(fp32(step[key]), 3) for key in ('x32', 'w32'))
            total = quantize(act * weight + prev, 7)
        require(all(str(v).replace('.', ',').replace('-', '−') in visible(19)
                    for v in (act, weight, prev, total, 1.15625))
                and all(term in visible(19) for term in ('fp8_pack', 'begin_sum', 'add_term',
                                                       'finish_sum', 'padded', 'row', 'FP32')),
                'перевод форматов и пятый шаг свёртки на слайде 19')
        require('Спасибо за внимание!' in visible(21), 'заключительный слайд')
        full = rows('fp12/full.csv')
        require(table_body(20, 1) == [
            ['ResNet-' + r['depth'],
             *(decimal(100 * int(r[key]) / int(r['n'])) + '%' for key in ('fp32', 'packed')),
             decimal(r['loss_pp']) + ' п.п.'] for r in full], 'точность xfp12 на слайде 20')
        # Slide 20 uses standard fmadd.s as the baseline, including the network run.
        timing = {r['test']: r for r in rows('fp12/vs-fp32/summary.csv')
                  if r['test'] != 'resnet20' or r['metric'] == 'wall_ns'}
        expected_times = []
        for key, label, unit in [('arithmetic', 'Арифметика FMA', ' нс'),
                                 ('fma', 'Команда FMA', ' нс'),
                                 ('load', 'Загрузка операнда', ' нс'),
                                 ('resnet20', 'ResNet-20', ' с')]:
            r = timing[key]
            expected_times.append([label, decimal(r['fp32_median']) + unit,
                                   decimal(r['xfp12_median']) + unit,
                                   decimal(r['paired_speedup']) + '×'])
        require(table_body(20) == expected_times, 'сравнение FP32 и xfp12 на слайде 20')
        times = {(r['index'], r['mode']): int(r['wall_ns'])
                 for r in rows('fp12/vs-fp32/runs.csv') if r['warmup'] == '0'}
        ratios = [v / times[i, 'xfp12'] for (i, mode), v in times.items() if mode == 'fp32']
        require(len(times) == 20 and len(ratios) == 10 and min(ratios) > 1
                and decimal(median(ratios)) + ' раза' in visible(20)
                and decimal(median(ratios)) == decimal(timing['resnet20']['paired_speedup']),
                'медиана парного ускорения относительно FP32 на слайде 20')
        for speaker, slide_range in [(1, range(1, 12)), (2, range(12, 22))]:
            script = (folder / f'speaker-{speaker}.md').read_text(encoding='utf-8')
            entries = re.split(r'^## Слайд (\d+)\. ', script, flags=re.MULTILINE)
            require(list(map(int, entries[1::2])) == list(slide_range), 'порядок реплик')
            for number, entry in zip(slide_range, entries[2::2]):
                notes = ET.fromstring(deck.read(f'ppt/notesSlides/notesSlide{number}.xml'))
                texts = [node.text for node in notes.findall('.//a:t', namespaces) if node.text]
                require(texts and texts[0] == f'Докладчик {speaker}', f'заметки слайда {number}')
                if number == 21:
                    require('Спасибо за внимание!' in texts and all(v in entry for v in texts[1:]),
                            'заключительная реплика докладчика')
                    continue
                require('Источники' in texts and texts[-1] != 'Источники',
                        f'источники слайда {number}')
                narrative = texts[1:texts.index('Источники')]
                require(narrative and all(line in entry for line in narrative),
                        f'текст докладчика для слайда {number}')
    print('Проверены 21 слайд, 15 таблиц, 27 шагов свёртки, ассемблерная вставка и вычисление FMA, точность ResNet, ускорение xfp12, заметки и тексты двух докладчиков.')


if __name__ == '__main__':
    check_links()
    check_experiments()
    check_results()
    check_fp8()
    check_k1000()
    check_stem_trace()
    check_fp8_decision()
    check_acc_width()
    check_spike_isa()
    check_presentation()
    print('Проверка сохранённых данных завершена. Новые замеры не запускались.')
