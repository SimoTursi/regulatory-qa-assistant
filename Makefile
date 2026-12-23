PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help venv install lint format test ingest verify-data chunk embed index evaluate eval-retrieval eval-bm25 ask eval-answers eval-answers-smoke judge judge-agreement router-data-smoke router-data router-data-report router-eval router-plots router-routing ask-router eval-answers-router figures app all clean

help:
	@echo "make install   create .venv and install pinned dependencies"
	@echo "make lint      ruff check"
	@echo "make format    ruff format"
	@echo "make test      run pytest"
	@echo "make all       run the full pipeline (ingest -> chunk -> index -> evaluate)"
	@echo "make ask Q=\"...\"  answer one question with citations (logs to logs/audit.jsonl)"
	@echo "make app       start the Streamlit demo"

venv:
	python3.11 -m venv .venv

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

lint:
	$(PY) -m ruff check src tests scripts

format:
	$(PY) -m ruff format src tests scripts

test:
	$(PY) -m pytest -q

# --- Pipeline steps (implemented step by step) ---
ingest:
	$(PY) -m regqa.ingest

verify-data:
	$(PY) -m regqa.ingest --verify

chunk:
	$(PY) -m regqa.chunk

# Embeddings: computed once, cached in data/processed/ (BM25 is rebuilt in memory, < 1 s).
embed:
	$(PY) -m regqa.embed

index: embed

evaluate: eval-retrieval

eval-retrieval:
	$(PY) -m regqa.evaluate --retriever all

eval-bm25:
	$(PY) -m regqa.evaluate --retriever bm25

# Answer evaluation (calls the API; asks for confirmation with the estimated cost first)
eval-answers-smoke:
	$(PY) -m regqa.evaluate_answers --limit 3 --repeats 1

eval-answers:
	$(PY) -m regqa.evaluate_answers --repeats 3

# Faithfulness judge on the latest evaluation run, then agreement with the manual review
judge:
	$(PY) -m regqa.judge

judge-agreement:
	$(PY) -m regqa.judge --agreement

# Router question set (step 5a): questions written by the LLM from sampled chunks, then quality checks
router-data-smoke:
	$(PY) -m regqa.router_data generate --limit 2

router-data:
	$(PY) -m regqa.router_data generate

router-data-report:
	$(PY) -m regqa.router_data report

# Router (steps 5b-5c): TF-IDF and embeddings, grouped cross-validation, report in reports/router/, model in models/
router-eval:
	$(PY) -m regqa.router evaluate --model all

# Step 5d: retrieval on the gold dev set without vs with the router (no API, loads bge-small)
router-routing:
	$(PY) -m regqa.routing evaluate

# One question with the router in front of the hybrid search (API call)
ask-router:
	$(PY) -m regqa.ask --router "$(Q)"

# Answer evaluation with the router active (API calls, same questions as eval-answers)
eval-answers-router:
	$(PY) -m regqa.evaluate_answers --repeats 3 --router

# Figures only, from the saved router report (no retraining)
router-plots:
	$(PY) -m regqa.router_plots

# All report figures from saved results (no model, no API), embedded in the reports
figures:
	$(PY) -m regqa.report_figures all
	$(PY) -m regqa.router_plots
	$(PY) -m regqa.readme_gifs

# Optional, once: browser automation to record the app demo (Playwright + Chromium, ~150 MB)
install-demo:
	$(PIP) install -r requirements-demo.txt
	$(PY) -m playwright install chromium

# Record the README demo GIF from the real app (starts it headless; one API call)
demo-gif:
	$(PY) -m regqa.demo_gif

# Animated GIFs for the README, from the saved reports (no model, no API)
readme-gifs:
	$(PY) -m regqa.readme_gifs

# Ask one question: make ask Q="Can we sign GMP records electronically in the EU?"
ask:
	$(PY) -m regqa.ask "$(Q)"

# Streamlit demo app on http://localhost:8501 (loads bge-small once; each question = 1 API call)
app:
	$(PY) -m streamlit run app/streamlit_app.py

all: ingest chunk index evaluate

clean:
	rm -rf data/processed/* .pytest_cache .ruff_cache
	touch data/processed/.gitkeep
