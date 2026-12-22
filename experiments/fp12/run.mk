.PHONY: fp12-check fp12-demo fp12-study fp12-verify
fp12-check:
	mkdir -p work/fp12
	$(CXX) -std=c++20 -O3 -Wall -Wextra -ffp-contract=off tests/fp12-exact.cpp -o work/fp12/exact
	work/fp12/exact

fp12-demo:
	scripts/build/build-vector.sh
	$(PY) scripts/spike-isa/fp12.py --network

fp12-study:
	mkdir -p work/fp12
	$(CXX) -std=c++20 -O3 -Wall -Wextra -ffp-contract=off tests/fp12-exact.cpp -o work/fp12/exact
	scripts/build/build-vector.sh
	$(PY) scripts/fp12/accuracy.py
	CPU=$(CPU) $(PY) scripts/fp12/benchmark.py
	CPU=$(CPU) $(PY) scripts/fp12/micro.py
	$(PY) scripts/fp12/complete.py
	$(PY) scripts/fp12/summary.py
	$(PY) scripts/fp12/plot.py

fp12-verify:
	$(PY) scripts/fp12/summary.py --check

.PHONY: fp12-vs-fp32
fp12-vs-fp32:
	scripts/build/build-vector.sh
	CPU=$(CPU) $(PY) scripts/fp12/vs_fp32.py
	CPU=$(CPU) $(PY) scripts/fp12/vs_fp32_loops.py
	CPU=$(CPU) $(PY) scripts/fp12/vs_fp32_arithmetic.py
	$(PY) scripts/fp12/vs_fp32_summary.py
