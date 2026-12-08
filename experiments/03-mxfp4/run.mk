mxfp4:
	$(PY) tests/mxfp4_format.py
	$(PY) scripts/mxfp4/run_mxfp4.py

.PHONY: mxfp4-network
mxfp4-network:
	scripts/vectorization/build-vector.sh
	$(PY) scripts/mxfp4/run-native-mxfp4.py $(MXFP4_ARGS)
