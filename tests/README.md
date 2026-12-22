# Проверки

Выполняйте команды из корня проекта.

- `make check` запускает [проверку структуры, ссылок, данных и слайдов](check_project.py) на стандартной библиотеке Python.
- `make verify` дополнительно проверяет [выходы ResNet](verify_resnet_depth.py), ширину накопителя, данные Spike ISA и FP12 в окружении проекта.
- `make smoke` запускает [семь режимов Spike](smoke.py) после `make setup`.
- `make fp12-check` выполняет [полный перебор FMA](fp12-exact.cpp) на CPU.
- `make fp12-demo` запускает [гостевой тест](fp12-guest.c) и ResNet-20.

[Другие проверки округления и накопления](../experiments/02-accumulation/README.md) выполняются при повторении серии.
