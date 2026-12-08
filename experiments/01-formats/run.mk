formats:
	$(PY) scripts/formats/run_benchmarks.py --count 30 --workers 3 --repeats 3
	$(PY) scripts/formats/summarize_formats.py
	$(PY) scripts/formats/time_dot.py
	scripts/formats/profile-spike.sh

# Uses archived E4M3FN controls from formats and accumulation.
e5m2:
	scripts/e5m2/build-e5m2.sh
	$(PY) tests/check_e5m2_rounding.py
	$(PY) scripts/e5m2/run_host.py
	$(PY) scripts/e5m2/run_spike.py
	$(PY) tests/verify_e5m2.py
	$(PIN) $(PY) scripts/e5m2/measure_timing.py
	$(PY) scripts/e5m2/write_report.py

.PHONY: fp8-network
fp8-network:
	scripts/vectorization/build-vector.sh
	$(PY) scripts/e5m2/run-native-fp8.py $(FP8_ARGS)
