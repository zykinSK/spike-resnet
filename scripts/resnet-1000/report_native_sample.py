#!/usr/bin/env python3
"""Verify the independent 50-image results and build the figures shared by report and slides."""

import csv
import json
from statistics import median

import numpy as np

from run_native import MODES, ROOT, SAMPLE, WORK, atomic_bytes


OUT = ROOT / "results/resnet-50-native"
REPORT = ROOT / "docs/final-report.md"
SECTION = "## Новые инструкции на полной ResNet-20"
NAMES = {
    "bf16-wide": "BF16, сумма FP32",
    "bf16-narrow": "BF16, сумма BF16",
    "e4m3fn-wide": "E4M3FN, сумма FP32",
    "e4m3fn-narrow": "E4M3FN, сумма FP8",
    "e4m3fn-block8": "E4M3FN блоками по 8",
    "e5m2-wide": "E5M2, сумма FP32",
    "e5m2-narrow": "E5M2, сумма FP8",
    "e5m2-block8": "E5M2 блоками по 8",
    "mx-bf_bf": "Веса BF16, активации BF16",
    "mx-mx_bf": "Веса MXFP4, активации BF16",
    "mx-bf_mx": "Веса BF16, активации MXFP4",
    "mx-mx_mx": "Веса MXFP4, активации MXFP4",
    "mx-first_last": "Крайние веса BF16, активации BF16",
    "mx-budget": "Пять слоёв весов BF16, активации BF16",
}


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def fmt(value, digits):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def verify():
    sample = read(OUT / "sample.csv")
    assert len(sample) == 50 and sample == read(ROOT / SAMPLE)[:50]
    labels = [int(row["label"]) for row in sample]
    rows = read(OUT / "summary.csv")
    assert [row["mode"] for row in rows] == [mode.name for mode in MODES]
    for row in rows:
        logits = np.load(OUT / "logits" / f'{row["mode"]}.npy')
        ref = np.load(ROOT / row["reference"])[:50]
        assert logits.shape == ref.shape == (50, 10)
        mask = logits.view("<u4") == ref.view("<u4")
        assert int(mask.sum()) == int(row["bitwise_logits"])
        assert int(mask.all(axis=1).sum()) == int(row["bitwise_images"])
        assert int((logits.argmax(1) == labels).sum()) == int(row["correct"])
        assert int((logits.argmax(1) == ref.argmax(1)).sum()) == int(row["same_class"])
        row["label"] = NAMES[row["mode"]]
    runs = read(OUT / "timing.csv")
    timing = read(OUT / "timing-summary.csv")
    for row in timing:
        pairs = int(row["pairs"])
        grouped = [r for r in runs if r["mode"] == row["mode"]]
        assert len(grouped) == pairs * 2 and len({r["logits_sha256"] for r in grouped}) == 1
        assert len({r["cpu"] for r in grouped}) == 1
        assert {int(r["images"]) for r in grouped} == {int(row["images"])}
        speedups = []
        for i in range(1, pairs + 1):
            pair = sorted((r for r in grouped if int(r["pair"]) == i), key=lambda r: int(r["position"]))
            assert [r["path"] for r in pair] == (["old", "new"] if i % 2 else ["new", "old"])
            by_path = {r["path"]: r for r in pair}
            for path, run in by_path.items():
                assert int(run["guest_inst"]) == int(row[f"{path}_guest_inst"])
            speedups.append(float(by_path["old"]["seconds"]) / float(by_path["new"]["seconds"]))
        assert median(speedups) == float(row["paired_speedup"])
        row["label"] = NAMES[row["mode"]]
    assert len(timing) == 7
    return rows, timing


def main():
    rows, timing = verify()
    narrow = next(row for row in rows if row["mode"] == "bf16-narrow")
    equivalent = [row for row in rows if row is not narrow]
    matched = sum(int(row["bitwise_logits"]) for row in equivalent)
    total = sum(int(row["images"]) * 10 for row in equivalent)
    intro = (
        f"На первых 50 изображениях независимой выборки CIFAR-10 проверили 14 режимов. "
        f"Для 13 режимов с сопоставимыми эталонами побитово совпали {fmt(matched, 0)} из "
        f"{fmt(total, 0)} логитов. При прямом накоплении BF16 совпало "
        f"{narrow['same_class']} из 50 классов с вариантом BF16 с суммой FP32. "
        f"Прямое округление BF16 отдельно сверили на 4 096 операциях с точным целочисленным эталоном."
    )
    run_table = ["| Режим | Верно из 50 | Побитово совпало из 500 |",
                 "|---|---:|---:|",
                 *(f"| {r['label']} | {r['correct']} | {r['bitwise_logits']}"
                   f"{'¹' if r is narrow else ''} |" for r in rows)]
    timing_table = [
        "| Режим | Инструкции, старый путь | Инструкции, новый путь | Старый путь, с | Новый путь, с | Ускорение, медиана (диапазон) |",
        "|---|---:|---:|---:|---:|---:|",
        *(f"| {r['label']} | {fmt(int(r['old_guest_inst']), 0)} | {fmt(int(r['new_guest_inst']), 0)} | "
          f"{fmt(float(r['old_seconds']), 2)} | {fmt(float(r['new_seconds']), 2)} | "
          f"{fmt(float(r['paired_speedup']), 2)}× "
          f"({fmt(float(r['min_speedup']), 2)}–{fmt(float(r['max_speedup']), 2)}) |" for r in timing),
    ]
    timing_method = (
        f"Число входов в каждом запуске — {timing[0]['images']}. На одном закреплённом ядре выполнили "
        f"{timing[0]['pairs']} пары на одинаковых входах с чередующимся порядком после прогрева. "
        "Это предварительная оценка времени. Счётчик `rdinstret` охватывает "
        "всю гостевую программу, включая подготовку данных. Время охватывает весь процесс Spike. "
        "Парное ускорение равно медиане отношений времени старого и нового пути в каждой паре. "
        "Для BF16 и FP8 с суммой FP32 сравнили Spike v1.1.0 с перехватом `fmadd.s` "
        "и Spike `5d6a5a4` с новыми инструкциями. Для схем весов с активациями BF16 оба пути "
        "работали на Spike `5d6a5a4`. Сравнили распаковку в госте с чтением упакованных блоков "
        "через `mxdot`, которая обрабатывает до 32 пар за гостевую команду."
    )
    timing_limits = (
        "Прямое накопление BF16 задаёт отдельную арифметику. В узких и блочных режимах FP8 прежний путь "
        "сначала округлял FMA в FP32. Прежние полносетевые результаты со входами MXFP4 получены на хосте. "
        "Эти режимы представлены в проверке точности."
    )
    section = "\n\n".join((
        SECTION, intro, "\n".join(run_table),
        "¹ Сравнение с BF16 с суммой FP32. Для остальных строк указан эталон соответствующего режима.",
        "### Парные замеры всей сети", timing_method, "\n".join(timing_table), timing_limits,
        "[Выборка](../results/resnet-50-native/sample.csv) · [Сводка и логиты](../results/resnet-50-native/summary.csv) "
        "· [Все пары](../results/resnet-50-native/timing.csv) · [Команды запуска](../experiments/resnet-1000/README.md)",
    ))
    report = REPORT.read_text()
    before, after = report.split("## Проверка комплекта", maxsplit=1)
    before = before.split(SECTION, maxsplit=1)[0].rstrip()
    atomic_bytes(REPORT, (before + "\n\n" + section + "\n\n## Проверка комплекта" + after).encode())
    slide_data = ROOT / WORK / "slides"
    slide_data.mkdir(parents=True, exist_ok=True)
    atomic_bytes(slide_data / "report-data.json", (json.dumps({"rows": rows, "timing": timing,
                 "matched": matched, "total": total}, ensure_ascii=False, indent=2) + "\n").encode())
    print("Сверены 14 массивов логитов и данные семи парных серий.")


if __name__ == "__main__":
    main()
