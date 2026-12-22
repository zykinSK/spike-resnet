.PHONY: e5m2 e5m2-cross e5m2-bits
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
	scripts/build/build-vector.sh
	$(PY) scripts/e5m2/run-native-fp8.py $(FP8_ARGS)

e5m2-cross:
	$(PY) scripts/e5m2/cross_accumulators.py

e5m2-bits:
	mkdir -p work/e5-bits results/e5m2/bits
	$(CXX) -std=c++20 -O3 -march=native tests/e5m2_exact.cpp -o work/e5-bits/exact
	work/e5-bits/exact > results/e5m2/bits/exact.txt
	$(PY) scripts/e5m2/bit_sweep.py
	$(PY) scripts/e5m2/bit_trace.py
	$(PY) scripts/e5m2/bit_summary.py
	$(PY) scripts/e5m2/bit_plot.py
