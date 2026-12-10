PYTHON ?= python3.14
VENV := .venv/bin/python
RUN ?= .work/run-001

.PHONY: setup fetch check run
setup:
	$(PYTHON) -m venv .venv
	$(VENV) -m pip install -r requirements-lock.txt

fetch:
	HF_HUB_DISABLE_TELEMETRY=1 $(VENV) experiment.py fetch

check:
	$(VENV) -m unittest -v

run: check
	$(VENV) experiment.py run "$(RUN)"

PRACTICE_RUN ?= .work/practice-001
OLLAMA_PORT ?= 11434

.PHONY: ollama-smoke practice compare-practice
ollama-smoke:
	python3 ollama_probe.py --port "$(OLLAMA_PORT)"

practice: check
	$(VENV) experiment.py practice "$(PRACTICE_RUN)"
	$(VENV) compare_practice.py "$(PRACTICE_RUN)"

compare-practice:
	$(VENV) compare_practice.py "$(PRACTICE_RUN)"
