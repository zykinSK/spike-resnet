# Программы и вычислительные ядра

[Сборка скалярных программ](../scripts/build/build-guest.sh) использует [точку входа](guest/start.S), [компоновку](guest/link.ld) и [вывод](guest/output.h).

| Задача | Реализация |
|---|---|
| Полная сеть | [network.c](guest/network.c), [загрузка упакованных весов](guest/packed-network.h) |
| Скалярное произведение и сумма | [dot.c](guest/dot.c), [sum-ones.c](guest/sum-ones.c), [проверка блоков](guest/block-check.c) |
| Проверка и измерение FMA | [флаги](guest/fma-flags.c), [микротест RISC-V](guest/fma-study.c), [тест функции на хосте](host/handler-density.cpp) |
| Численное воспроизведение на хосте | [суммы по слоям](host/layer-precision.cpp), [стохастика](host/stochastic.cpp), [стоимость округления](host/sr-cost.cpp) |
| Представление весов | [свёртка MXFP4](guest/mxfp4-conv.c) |
| Векторизация | [ядро BF16](guest/bf16-conv.c), [ассемблер RISC-V](guest/bf16-vector.S) |

[Обработка арифметики внутри Spike](spike/README.md).
