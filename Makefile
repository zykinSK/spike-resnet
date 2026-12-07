.DEFAULT_GOAL := help
# Последовательный запуск нужен для замеров времени и общих файлов сборки.
.NOTPARALLEL:
PY := work/venv/bin/python
CPU ?= $(shell python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
PIN = taskset -c $(CPU)
export OPENBLAS_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: help menu check setup smoke package reproduce formats accumulation mxfp4 cost fma vector e5m2
help:
	@echo 'make menu        Открыть меню запуска экспериментов'
	@echo 'make k1000       Независимая проверка на 1 000 входах после setup, длительная серия'
	@echo 'make k1000-status Обновить сводку и сверить готовые выходы'
	@echo 'make check       Проверить файлы и сохранённые результаты без сборки'
	@echo 'make package     Собрать два ZIP в dist/'
	@echo 'make setup       Подготовить зависимости, Spike и гостевую программу'
	@echo 'make smoke       Проверить готовую сборку на скалярном произведении'
	@echo 'make reproduce   Повторить все серии после setup. Обновляет results/'
	@echo 'Отдельные серии в порядке зависимостей: formats accumulation mxfp4 cost fma vector'
	@echo 'make e5m2        Сравнить E4M3FN и E5M2 в разделах 1 и 2 после setup'
	@echo 'make depth-verify Проверить сохранённые логиты и тайминги трёх сетей'
	@echo 'make -n ИМЯ покажет команды. CPU=N задаёт ядро для taskset.'

menu:
	@python3 run.py

check:
	python3 tests/check_project.py

package: check
	python3 scripts/release/package_project.py

setup:
	scripts/build/setup.sh

smoke:
	python3 tests/smoke.py

reproduce: formats accumulation mxfp4 cost fma vector e5m2

include $(sort $(wildcard experiments/*/run.mk))
