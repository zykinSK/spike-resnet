.DEFAULT_GOAL := help
# Последовательный запуск нужен для замеров времени и общих файлов сборки.
.NOTPARALLEL:
PY := work/venv/bin/python
CPU ?= $(shell python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
PIN = taskset -c $(CPU)
export OPENBLAS_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: help menu demo run-all check verify setup smoke package reproduce
.PHONY: formats accumulation
help:
	@echo 'Начало работы'
	@echo '  make menu               Меню запуска'
	@echo '  make check              Ссылки и сохранённые результаты без сборки'
	@echo '  make spike-bundle       Собрать переносимую папку spike-xfp12/'
	@echo '  make package            Проверка и два ZIP в dist/'
	@echo '  make setup              Установить зависимости и собрать Spike'
	@echo '  make smoke              Проверить семь режимов Spike'
	@echo '  make demo               Сравнить stock и BF16 на одном изображении'
	@echo 'Проверка данных в окружении проекта без новых замеров'
	@echo '  make verify             check и все четыре проверки ниже'
	@echo '  make depth-verify       Три глубины ResNet'
	@echo '  make acc-width-verify   Подбор ширины накопителя'
	@echo '  make spike-isa-verify   Семь режимов Spike'
	@echo '  make fp12-verify        Точность и парные времена xfp12'
	@echo 'Инструкции и демонстрации'
	@echo '  make fp12-check         Полный перебор FP8 × FP8 + E4M7 на CPU (C++20)'
	@echo '  make fp12-demo          Проверка xfp12 и ResNet-20 после setup'
	@echo '  make spike-isa-demo     Трасса четырёх команд и ResNet-20 после k1000-prepare'
	@echo '  make fp8-network        ResNet-20 на E4M3FN и E5M2'
	@echo 'Новые измерения обновляют results/'
	@echo '  make reproduce          formats accumulation e5m2'
	@echo '  make e5m2               Сравнить E4M3FN и E5M2'
	@echo '  make e5m2-cross         Сравнить четыре сочетания множителей и суммы'
	@echo '  make e5m2-bits          Проследить округление E5M2 по шагам'
	@echo '  make acc-width          Подобрать накопитель (OpenCL и Spike)'
	@echo '  make spike-isa          Сравнить семь режимов одной версии Spike'
	@echo '  make fp12-study         Сравнить xfp12 и xfp8 (OpenCL и Spike)'
	@echo '  make fp12-vs-fp32       Сравнить xfp12 и штатную fmadd.s'
	@echo 'Длительные серии ResNet'
	@echo '  make k1000              Измерения на 1 000 входах'
	@echo '  make k1000-status       Обновить сводку и сверить выходы'
	@echo '  make run-all            reproduce, k1000 и запуск серии глубины в фоне'
	@echo 'Подготовка для каждой серии описана в experiments/README.md.'
	@echo 'make -n ИМЯ показывает команды. CPU=N задаёт ядро для taskset.'

menu:
	@python3 run.py

demo: smoke
	@python3 run.py --demo
	@echo 'Команды для повторения серии форматов:'
	@$(MAKE) --no-print-directory -n formats

run-all: reproduce k1000 depth-prepare depth-start

check:
	python3 tests/check_project.py

verify: check depth-verify acc-width-verify spike-isa-verify fp12-verify

.PHONY: spike-bundle
spike-bundle:
	python3 scripts/release/spike_bundle.py

package: check
	python3 scripts/release/package_project.py

setup:
	scripts/build/setup.sh

smoke:
	python3 tests/smoke.py

reproduce: formats accumulation e5m2

include $(sort $(wildcard experiments/*/run.mk))
