# Изменения Spike

[Сборка](../../scripts/build/patch_spike.py) копирует обработчик и правила округления в локальные исходники Spike. Правки вносите в файлы этого каталога. Для сравнения исходная сборка создаётся отдельно.

- [approx_fma.cc](approx_fma.cc) выбирает режим `SPIKE_APPROX_FMA` и обрабатывает скалярную инструкцию `fmadd.s`.
- [rounding.h](rounding.h) реализует BF16, E4M3FN и E5M2. [stochastic.h](stochastic.h) реализует случайное округление суммы.
- [zero-fma.h](zero-fma.h) содержит точную оптимизацию нулевого произведения для отдельной сборки.
- [count-zero-fma.h](count-zero-fma.h) и [layer-count.h](layer-count.h) собирают общие и послойные счётчики в диагностических запусках.

[Режимы, версии и команды](../../docs/reproduction.md)
