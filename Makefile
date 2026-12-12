PYTHON ?= python3
.PHONY: check demo bench federal-check federal-bench
check:
	$(PYTHON) -m compileall -q survival tests
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m survival data/demo.jsonl --workers 2 --checkpoint /tmp/adc020-demo.json
bench:
	$(PYTHON) benchmarks/baseline.py
federal-check:
	$(PYTHON) -m survival.benchmark --quick
federal-bench:
	$(PYTHON) -m survival.benchmark
