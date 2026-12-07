# Где искать измерения

[Итоговый отчёт](../docs/final-report.md) · [Шесть исследований](../experiments/README.md) · [Отчёт исходной серии](history/initial-report/spike-report.pdf) · [Среда исходного запуска](environment.txt)

[Сравнение трёх глубин ResNet](resnet-depth/README.md) содержит проверку двух более крупных сетей на той же выборке и отдельные замеры Spike.

[Независимая выборка из 1 000 изображений](resnet-1000/README.md) объединяет проверки форматов, способов накопления и смешанной точности.

| Раздел | Исходные данные | Сводка |
|---|---|---|
| 1. Форматы | [Классы](formats/predictions.csv), [логиты FP32](formats/stock-logits.npy), [время](formats/timing.csv), [скалярное произведение](formats/dot.csv) | [Точность и время](formats/summary.csv) |
| 1–2. Оба FP8 | [Классы](e5m2/predictions.csv), [блоки](e5m2/precision.csv), [ошибки](e5m2/dot.csv), [время](e5m2/timing.csv) | [Сравнение](e5m2/README.md), [рисунок](e5m2/comparison.png) |
| 2. Накопление | [Свёртки и классификатор](fp8-accumulation/layer-precision/summary.csv), [блоки](fp8-accumulation/precision.csv), [округление](stochastic-rounding/sr-accuracy.csv) | [График блоков](fp8-accumulation/holdout.png), [график округления](stochastic-rounding/stochastic.png) |
| 3. Сжатие | [Слои](mxfp4/sensitivity.csv), [выбор формата](mxfp4/policy.json) | [Качество и байты](mxfp4/formats.csv) |
| 4. Затраты | [Распаковка](mxfp4/spike-conv.csv), [профиль](fma-optimization/pilot/stock-profile.txt) | [Обёртки](fma-optimization/main/wrapper-summary.csv) |
| 5. FMA | [Микротест](fma-optimization/main/micro.csv), [полная сеть](fma-optimization/main/network.csv) | [Плотность нулей](fma-optimization/main/density-summary.csv), [прогноз](fma-optimization/main/network-summary.json) |
| 6. Векторизация | [Инструкции и время](bf16-vectorization/vector.csv) | [Сводка](bf16-vectorization/summary.json) |

В таблицах `selection` обозначает подбор настроек, `holdout` — независимую проверку. В `formats.csv` первый компонент режима задаёт формат весов, второй — активаций. Строка `first_last` оставляет крайние слои в BF16.

Каталоги [FP32](history/fp32-baseline/), [обёртки BF16](history/bf16-wrapper/) и [аккумулятора FP8](history/fp8-accumulator/) содержат ранние проверки. В [каталоге первого отчёта](history/initial-report/) лежит отчёт и ранний текст выступления. Действующие сценарии находятся [в материалах защиты](../presentation/README.md). Нумерация этапов журнала отражает историю разработки и отличается от нумерации вопросов доклада.

CSV читаются без специальных библиотек. Массивы NPY и NPZ открываются через `numpy.load`. Файлы `*-stacks*.gz` содержат сжатые профили вызовов.
