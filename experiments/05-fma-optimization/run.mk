fma:
	scripts/fma/verify-zero-fma.sh
	$(PY) scripts/fma/time_zero_fma.py
	$(PY) scripts/fma/summarize_pilot.py
	$(PY) scripts/fma/build_study.py
	$(PIN) $(PY) scripts/fma/study_network.py
	$(PY) scripts/fma/summarize_study.py
