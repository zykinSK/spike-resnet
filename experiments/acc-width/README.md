# Ширина накопителя

[Карта экспериментов](../README.md) · [Команды](run.mk) · [Методика](../../docs/accumulator-width.md) · [Сводка](../../results/acc-width/summary.csv)

Какой накопитель сохраняет точность ResNet-20, 56 и 110 в пределах 1 п.п. от FP32? После [исследования ошибки FP8](../e5m2/README.md) сравнили 26 конфигураций на 1 000 входах. На 3 000 новых изображениях E5M5 превысил порог. Для заключительной проверки на 5 500 входах выбрали E4M7 с множителями E4M3FN.

- **Проверка данных.** `make acc-width-verify` использует NumPy и [сохранённые логиты](../../results/acc-width/). OpenCL для проверки не нужен.
- **Новые измерения.** Выполните `make setup k1000-prepare depth-prepare`, установите [зависимости OpenCL](../../docs/reproduction.md#сколько-бит-нужно-накопителю) и запустите `make acc-width`. Команда обновит таблицы, логиты и графики в `results/acc-width/`.

[План](../../scripts/acc-width/plan.py) задаёт конфигурации. [Ядро OpenCL](../../src/host/acc-width.cl) рассчитывает сеть, [эталон CPU](../../scripts/acc-width/reference.py) и [контроль в Spike](../../scripts/acc-width/spike.py) проверяют арифметику. Следующий шаг — [выбор накопителя в коде инструкции](../spike-isa/README.md).
