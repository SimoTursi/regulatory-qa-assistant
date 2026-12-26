PY := .venv/bin/python

.PHONY: help install test ingest chunk embed evaluate final-test data-overview answers questions app

help:
	@echo "First use:  make install, ingest, chunk, embed, app"
	@echo "Results:    make evaluate, data-overview, final-test, answers"
	@echo "Checks:     make test"

install:  ## environment and pinned packages
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

test:  ## code style and automated tests
	$(PY) -m ruff check src app tests
	$(PY) -m pytest -q

# --- Build the assistant, in this order ---
ingest:  ## 1. download the guidelines and record their fingerprints
	$(PY) -m regqa.prepare.ingest

chunk:  ## 2. extract the text and split it into passages
	$(PY) -m regqa.prepare.chunk

embed:  ## 3. turn each passage into numbers for the search by meaning
	$(PY) -m regqa.prepare.embed

app:  ## 4. open the app on http://localhost:8501
	$(PY) -m streamlit run app/streamlit_app.py

# --- Measure it ---
evaluate:  ## search on the development questions
	$(PY) -m regqa.measure.evaluate

data-overview:  ## SQL description of the data (after evaluate)
	$(PY) -m regqa.measure.data_overview

final-test:  ## search on the questions kept aside: runs once
	$(PY) -m regqa.measure.evaluate --questions test

answers:  ## written answers (paid API calls: shows the cost and asks first)
	$(PY) -m regqa.measure.evaluate_answers

questions:  ## generate the test questions (paid; already in the repository)
	$(PY) -m regqa.measure.question_generator
