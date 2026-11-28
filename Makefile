PY ?= python3
.PHONY: tests results stratum numbers figures all

tests:        ## unit and end-to-end tests (no data needed)
	$(PY) tests/test_estimators.py
	$(PY) tests/test_protocol.py

results:      ## the 120 maps of the validation (ViCoffee-S2 needed; about 50 min)
	$(PY) scripts/run_experiments.py

stratum:      ## post hoc: true accuracy by stratum, buffered frame, worked example
	$(PY) scripts/stratum_accuracy.py

numbers:      ## tables, numbers and figure data from results/ (no data needed)
	$(PY) scripts/analyze_v1.py

figures: numbers  ## TikZ/pgfplots figures (needs pdflatex and pdftoppm)
	$(PY) scripts/build_figures.py

all: tests numbers figures
