.PHONY: acc-width acc-width-verify
acc-width:
	$(PY) scripts/acc-width/edges.py
	$(PY) scripts/acc-width/run.py
	$(PY) scripts/acc-width/confirm.py
	$(PY) scripts/acc-width/reference.py
	scripts/build/build-vector.sh
	$(PY) scripts/acc-width/spike.py
	$(PY) scripts/acc-width/spike.py --e4m7
	$(PY) scripts/acc-width/summary.py
	$(PY) scripts/acc-width/plot.py

acc-width-verify:
	$(PY) scripts/acc-width/summary.py --check
