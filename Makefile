PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help venv install lint format test ingest verify-data chunk embed index evaluate eval-retrieval eval-bm25 ask eval-answers eval-answers-smoke judge judge-agreement app all clean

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

# Ask one question: make ask Q="Can we sign GMP records electronically in the EU?"
ask:
	$(PY) -m regqa.ask "$(Q)"

app:
	@echo "TODO (step 6): streamlit run app/streamlit_app.py"

all: ingest chunk index evaluate

clean:
	rm -rf data/processed/* .pytest_cache .ruff_cache
	touch data/processed/.gitkeep
