.PHONY: k1000 k1000-prepare k1000-host k1000-spike k1000-status
K_WORKERS ?= 4
k1000: k1000-prepare k1000-host k1000-spike k1000-status

k1000-prepare:
	$(PY) scripts/resnet-1000/prepare.py

k1000-host:
	$(PY) scripts/resnet-1000/run_host.py --workers $(K_WORKERS)
	$(PY) scripts/resnet-1000/report.py

k1000-spike:
	$(PY) scripts/resnet-1000/run_spike.py --workers $(K_WORKERS)
	$(PY) scripts/resnet-1000/report.py

k1000-status:
	$(PY) scripts/resnet-1000/report.py

.PHONY: k1000-background
k1000-background:
	mkdir -p work/k1000
	systemd-run --user --collect --unit=sim-k1000 --working-directory="$(CURDIR)" -p Nice=10 /bin/bash -c 'exec scripts/resnet-1000/run-background.sh >>work/k1000/background.log 2>&1'

.PHONY: native50 native50-bench native1000 native1000-status
NATIVE_WORKERS ?= 6
native50:
	scripts/vectorization/build-vector.sh
	$(PY) tests/verify_bf16_native.py
	$(PY) scripts/resnet-1000/run_native.py --workers $(NATIVE_WORKERS) --count 50
	$(PY) scripts/resnet-1000/publish_native_sample.py
	$(MAKE) native50-bench

native50-bench:
	$(PY) scripts/resnet-1000/benchmark_native.py --cpu $(CPU)

native1000:
	scripts/vectorization/build-vector.sh
	$(PY) tests/verify_bf16_native.py
	$(PY) scripts/resnet-1000/run_native.py --workers $(NATIVE_WORKERS)

native1000-status:
	$(PY) scripts/resnet-1000/run_native.py --status $(NATIVE_ARGS)
