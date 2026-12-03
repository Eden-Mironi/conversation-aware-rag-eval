.PHONY: install check-env ingest build-index draft-eval review-eval \
        chat eval-smoke eval-full stats app test lint docker-build \
        docker-push clean

PYTHON ?= python3
STRATEGY ?= S2
RESULTS_DIR ?= docs/results

# ── Setup ─────────────────────────────────────────────────────────────────────

install:
	pip install -e ".[dev]"
	pre-commit install

check-env:
	$(PYTHON) scripts/check_env.py

# ── Phase 1: Corpus and ingestion ─────────────────────────────────────────────

ingest-download:
	$(PYTHON) ingestion/download_corpus.py --output data/raw

ingest-export:
	$(PYTHON) ingestion/databricks/export_silver.py

build-index:
	$(PYTHON) -c "from carag.data import build_faiss_index; idx, v = build_faiss_index(); print(f'Index built, Delta version {v}')"

# ── Phase 2: Evaluation dataset ───────────────────────────────────────────────

draft-eval:
	$(PYTHON) -m carag.draft_eval --n-conversations 60

review-eval:
	streamlit run src/carag/review_tool.py

# ── Phase 3: Interactive chat ─────────────────────────────────────────────────

chat:
	$(PYTHON) -m carag.cli chat --strategy $(STRATEGY)

# ── Phase 4: Evaluation ───────────────────────────────────────────────────────

eval-smoke:
	$(PYTHON) -m carag.evaluate --mode smoke --ci

eval-full:
	$(PYTHON) -m carag.evaluate --mode full

# ── Phase 5: Statistics ───────────────────────────────────────────────────────

stats:
	$(PYTHON) -m carag.stats --results-dir $(RESULTS_DIR)

# ── Phase 6: App ──────────────────────────────────────────────────────────────

app:
	docker compose up

app-dev:
	$(PYTHON) -m uvicorn app.api:app --reload --port 8000 &
	streamlit run app/ui.py --server.port 8501

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/ ingestion/ scripts/
	ruff format --check src/ tests/ ingestion/ scripts/

# ── Docker ────────────────────────────────────────────────────────────────────

docker-build:
	docker build -t carag:latest .

docker-run:
	docker run --env-file .env -p 8000:8000 -p 8501:8501 carag:latest

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage
