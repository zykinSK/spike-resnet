cost:
	$(PY) scripts/mxfp4/bench_mxfp4.py
	$(PY) scripts/mxfp4/analyze_mxfp4.py
	scripts/fma/profile-stock-fma.sh
	scripts/fma/build-zero-fma.sh
	scripts/build/build-guest.sh fma-study
	$(PIN) $(PY) scripts/fma/study_micro.py
	$(PY) scripts/fma/check_study.py
	$(PIN) scripts/fma/study-handler.sh
