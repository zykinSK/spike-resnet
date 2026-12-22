accumulation:
	$(PY) tests/check_fp8_accumulator.py
	$(PY) scripts/accumulation/layer_precision.py
	$(PY) scripts/accumulation/precision_sweep.py
	$(PY) scripts/accumulation/plot_precision_holdout.py
	$(PY) tests/block_guest.py
	scripts/accumulation/build-sr.sh
	$(PY) tests/stochastic.py
	$(PY) scripts/accumulation/study_sr.py
	$(PY) tests/verify_stochastic_rounding.py
	$(PIN) scripts/accumulation/time-sr.sh
	scripts/build/build-guest.sh fma-study
	$(PIN) $(PY) scripts/accumulation/time_sr_guest.py
	$(PY) scripts/accumulation/plot_stochastic.py
