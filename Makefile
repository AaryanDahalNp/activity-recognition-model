# make data | e1 | e2 | e3 | e4 | figures | test | all     (QUICK=1 for a smoke run)
export PYTHONPATH := src
PY ?= python3
Q := $(if $(QUICK),--quick,)

all: test data e1 e3 e4 figures

data:            ## download (skips what exists), cache, sanity-check
	$(PY) data/download.py
	$(PY) scripts/sanity_check.py

test:            ## correctness + leakage tests (run before any training)
	$(PY) -m pytest -q tests

e1:
	$(PY) scripts/run_e1.py $(Q)
e2:              ## E2 needs no new training: it is analysed from the E1 P2 runs
	$(PY) scripts/make_figures.py $(Q)
e3:
	$(PY) scripts/run_e3.py $(Q)
e4:
	$(PY) scripts/run_e4.py $(Q)

figures:         ## every figure and table is rebuilt from results/*.json only
	$(PY) scripts/make_figures.py $(Q)
