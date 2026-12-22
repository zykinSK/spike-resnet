.PHONY: spike-isa spike-isa-demo spike-isa-verify
spike-isa:
	scripts/build/build-vector.sh
	CPU=$(CPU) $(PY) scripts/spike-isa/network.py
	$(PY) scripts/spike-isa/check_isa.py
	$(PY) scripts/spike-isa/compat.py
	$(PY) scripts/spike-isa/build-diagnostics.py
	$(PIN) $(PY) scripts/spike-isa/collect.py
	CPU=$(CPU) $(PY) scripts/spike-isa/cost.py
	$(PY) scripts/spike-isa/summary.py
	$(PY) scripts/spike-isa/plot.py

spike-isa-demo:
	scripts/build/build-vector.sh
	$(PY) scripts/spike-isa/demo.py

spike-isa-verify:
	$(PY) scripts/spike-isa/summary.py --check
