# Данные исследования

| Этап | Результаты |
|---|---|
| Эталоны и FP8 | [Точность и время](formats/summary.csv), [сверка с PyTorch](history/fp32-baseline/predictions.csv), [трасса свёртки](history/fp32-baseline/conv-trace.txt) |
| Накопление | [Блоки](fp8-accumulation/precision.csv), [сложение единиц](fp8-accumulation/sum-ones.csv), [стохастическое округление](stochastic-rounding/sr-accuracy.csv) |
| E4M3FN и E5M2 | [Сравнение](e5m2/README.md), [трасса до смены знака](e5m2/bits/stem-flip.csv), [проверка инструкций FP8](fp8-native/summary.csv) |
| Проверка переноса | [ResNet-20](resnet-1000/README.md), [три глубины](resnet-depth/README.md) |
| Выбор E4M7 | [Сводка](acc-width/summary.csv), [методика](../docs/accumulator-width.md) |
| Spike ISA | [Семь режимов](spike-isa/summary.csv) |
| xfp12 | [Точность и время](fp12/README.md), [сравнение с FP32](fp12/vs-fp32/README.md) |

[Индексы 200 ранее использованных изображений](resnet-1000/excluded.npz) сохраняют исходное разделение CIFAR-10. Они исключаются вместе с 100 и 200 примерами из первых опытов FP8. Остальные 9 500 изображений разделены на 1 000, 3 000 и 5 500.

[Карта экспериментов](../experiments/README.md) · [Проверка данных](../tests/README.md)
