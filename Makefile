PY=python3
VENV=.venv

.ONESHELL:
setup:
	$(PY) -m venv $(VENV)
	. $(VENV)/bin/activate && pip install -U pip wheel && pip install -e . && pip install pytest

.ONESHELL:
test:
	. $(VENV)/bin/activate && pytest -q

.ONESHELL:
run:
	. $(VENV)/bin/activate && vision live --config configs/default.yaml
