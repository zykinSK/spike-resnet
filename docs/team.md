# Распределение работы на защите

[План выступления](../presentation/current/README.md) · [Отчёт](final-report.md)

- [Первый докладчик](../presentation/current/speaker-1.md), слайды 1–11. Сравнение эталонов FP32 и BF16 с FP8, [ошибка накопления](e5m2-bit-analysis.md), смена знака перед ReLU и [выбор E4M7](accumulator-width.md) на трёх сетях.
- [Второй докладчик](../presentation/current/speaker-2.md), со слайда 12. Сборка кода RISC-V, декодирование и исполнение [команд Spike](spike-isa.md), [прямая FMA](fp12.md), проверка точности и измерение времени.

Для репетиции после подготовки окружения используйте `make fp12-demo`. Команда `make verify` сверяет сохранённые результаты.
