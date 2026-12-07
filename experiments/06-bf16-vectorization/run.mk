vector:
	scripts/vectorization/build-vector.sh
	$(PY) scripts/vectorization/prepare_vector.py
	$(PIN) $(PY) scripts/vectorization/measure_vector.py --vector-only
	$(PY) scripts/vectorization/summarize_vector_and_rounding.py
