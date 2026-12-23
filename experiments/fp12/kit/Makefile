.DEFAULT_GOAL := example
.NOTPARALLEL:
PY := $(if $(wildcard work/venv/bin/python),work/venv/bin/python,python3)
CPU ?= $(shell python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
PIN = taskset -c $(CPU)
export OPENBLAS_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: example check verify setup isa demo k1000-prepare depth-prepare
example:
	mkdir -p work/fp12
	$(CXX) -std=c++20 -O2 -Wall -Wextra example.cpp -o work/fp12/example
	work/fp12/example

check: example fp12-check
verify: fp12-verify spike-isa-verify
setup:
	scripts/build/setup.sh
isa:
	scripts/build/build-vector.sh
	$(PY) scripts/spike-isa/fp12.py
demo: fp12-demo
k1000-prepare:
	$(PY) scripts/resnet-1000/prepare.py
depth-prepare:
	$(PY) scripts/resnet-depth/prepare.py

include experiments/fp12/run.mk
include experiments/spike-isa/run.mk
