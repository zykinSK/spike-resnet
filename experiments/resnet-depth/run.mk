.PHONY: depth-prepare depth-start depth-status
depth-prepare:
	$(PY) scripts/resnet-depth/prepare.py

depth-start:
	scripts/resnet-depth/start.sh

depth-status:
	$(PY) scripts/resnet-depth/report.py

.PHONY: depth-verify
depth-verify:
	$(PY) tests/verify_resnet_depth.py
