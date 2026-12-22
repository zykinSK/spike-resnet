formats:
	$(PY) scripts/formats/run_benchmarks.py --count 30 --workers 3 --repeats 3
	$(PY) scripts/formats/summarize_formats.py
	$(PY) scripts/formats/time_dot.py
