# Linux/macOS/CI shortcuts. On Windows, run the commands directly (see README).
PY ?= python
empty :=
space := $(empty) $(empty)
export PYTHONPATH := packages/retail_sim:packages/retail_core:web:$(subst $(space),:,$(wildcard products/*))

.PHONY: setup data pipelines serve test lint scan all

setup:
	$(PY) -m pip install -r requirements-dev.txt
	git config core.hooksPath .githooks

data:
	$(PY) -m retail_sim --out data

pipelines:
	$(PY) tools/run_pipelines.py

serve:
	$(PY) -m uvicorn app.main:app --app-dir web --reload --port 8000

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

scan:
	$(PY) tools/leak_scan.py

all: data pipelines test lint scan
