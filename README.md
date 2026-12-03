# Conversation-aware RAG Evaluation

[![CI](https://github.com/Eden-Mironi/conversation-aware-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/Eden-Mironi/conversation-aware-rag-eval/actions/workflows/ci.yml)

A multi-turn RAG assistant for web accessibility standards, built to compare six query strategies — from a simple baseline to query rewriting, HyDE, multi-query fusion, and summary memory — using RAGAS metrics, retrieval hit rate, paired bootstrap confidence intervals, and Holm-corrected significance tests. Every experiment is tracked in MLflow on Databricks.

---

## Architecture

```mermaid
graph TD
    subgraph Databricks
        A[Raw W3C HTML\ndata/raw] -->|PySpark| B[Bronze Delta table\none row per doc]
        B -->|PySpark| C[Silver Delta table\n500-token chunks]
    end

    subgraph Local / Docker
        C -->|deltalake / delta-rs| D[FAISS index\ntext-embedding-3-small]
        D --> E[RAG Pipeline\nS0–S5 strategies]
        E -->|LangChain + Azure AI Foundry\ngpt-4.1-mini| F[Generated answer]
        F --> G[RAGAS evaluation\nfaithfulness · precision · recall]
        G -->|MLflow| H[Experiment tracking\nDatabricks managed MLflow]
    end

    subgraph CI / CD
        I[GitHub Actions] -->|lint + test + docker build| J[Smoke eval\n20 turns · real Foundry calls]
        J --> H
    end

    subgraph App
        E --> K[FastAPI /chat]
        K --> L[Streamlit UI\nchat + citations]
    end
```

---

## Results

Evaluated on 120 follow-up turns across 60 conversations (W3C accessibility corpus). All strategies vs. S0 baseline; Holm-corrected paired bootstrap significance test at α=0.05.

| Strategy | Faithfulness | Context Precision | Context Recall | Hit Rate |
|----------|:-----------:|:-----------------:|:--------------:|:--------:|
| S0 — baseline | 0.814 | 0.716 | 0.804 | 0.267 |
| S1 — naive concatenation | 0.854 | 0.918 | 0.929 | 0.550 |
| S2 — standalone rewrite | **0.862** | **0.914** | 0.921 | 0.575 |
| S3 — rewrite + HyDE | 0.845 | 0.919 | 0.892 | 0.492 |
| S4 — rewrite + multi-query | 0.855 | 0.908 | 0.921 | **0.583** |
| S5 — best + summary memory | 0.858 | 0.914 | **0.921** | 0.575 |

**Winner: S2** (standalone rewrite) — highest faithfulness (0.862); significantly better than baseline on context_precision (Δ=+0.198, 95% CI [+0.133, +0.265], p<0.001) and retrieval hit rate (Δ=+0.308, 95% CI [+0.200, +0.417], p<0.001) after Holm correction. S5 uses S2 as its retrieval backbone.

![Comparison plot](docs/results/comparison_plot.png)

---

## Strategies

| ID | Name | Description |
|----|------|-------------|
| S0 | Last question only | Retrieve with the latest user message; ignore history (baseline) |
| S1 | Naive concatenation | Retrieve with all human turns joined into one query |
| S2 | Standalone rewrite | LLM rewrites the follow-up into a self-contained question |
| S3 | Rewrite + HyDE | Rewrite + generate a hypothetical answer; retrieve with that |
| S4 | Rewrite + multi-query | Rewrite + 3 paraphrases; retrieve for each; fuse with RRF |
| S5 | Best retrieval + summary memory | Winner of S0–S4 + running conversation summary for generation |

---

## Evaluation set

- **Source:** W3C WCAG 2.2, Understanding WCAG 2.2, WAI-ARIA Authoring Practices Guide
- **Licence:** W3C Document License — reproduction with attribution permitted
- **Corpus size:** ~300–1,000 pages of text, ~500-token chunks
- **Eval conversations:** 60 conversations, 120 verified follow-up turns
- **Human verification:** Eden Mironi Olstein reviewed every turn using the annotation tool (`src/carag/review_tool.py`). Each turn was checked for: (1) the follow-up genuinely needing prior context; (2) the reference answer being supported by the listed chunks; (3) the gold rewrite being self-contained.

---

## How to run

### Prerequisites

- Python 3.11+
- Docker Desktop
- A `.env` file (copy `.env.example` and fill in credentials)

### Setup

```bash
pip install -e ".[dev]"
make check-env          # verify all credentials
```

### Download and ingest corpus

```bash
make ingest-download    # fetches W3C docs into data/raw/
# → Upload data/raw/ to Databricks (see Phase 1 instructions)
# → Run the ingestion notebook in Databricks
make ingest-export      # exports silver Delta table locally
make build-index        # builds the FAISS index
```

### Interactive chat

```bash
make chat STRATEGY=S2
```

### Run evaluation

```bash
make eval-smoke         # 20 turns, 2 strategies (CI mode)
make eval-full          # all turns, all strategies (requires approval)
make stats              # bootstrap CIs + plots
```

### Run app with Docker

```bash
docker compose up
# API:  http://localhost:8000
# UI:   http://localhost:8501
```

---

## Cost

Estimated under $15 total:
- Corpus download: free
- Embedding (one-time): ~$0.10
- Full evaluation (all strategies): ~$3–5 (gpt-4o-mini pricing)
- CI smoke runs (cached): ~$0.01 each

LLM and embedding calls are cached to `.llm_cache/` using LangChain's SQLite cache.

---

## Limitations

- **Small corpus:** ~300–1,000 pages of text. Results may differ on a larger corpus.
- **LLM-judge caveats:** RAGAS uses the same gpt-4o-mini model for generation and judging. This can introduce self-serving bias. We cross-validate with retrieval hit rate (no LLM).
- **Single domain:** Web accessibility standards. The strategy rankings may not generalise to other domains.
- **Databricks Free Edition limits:** compute may time out on large ingestion runs.

---

## Data licences

| Source | Licence |
|--------|---------|
| WCAG 2.2 | [W3C Document License](https://www.w3.org/copyright/document-license-2023/) — reproduction with attribution permitted |
| Understanding WCAG 2.2 | Same |
| WAI-ARIA Authoring Practices Guide 1.2 | Same |

---

## Project structure

```
conversation-aware-rag-eval/
├── src/carag/           # core library (pipeline, strategies, eval, stats)
├── ingestion/           # corpus download + Databricks PySpark job
├── eval_data/           # human-verified evaluation conversations
├── app/                 # FastAPI backend + Streamlit UI
├── tests/               # unit tests (all mocked, free)
├── configs/             # strategy and eval configuration
├── docs/                # DECISIONS.md, results, interview notes
├── .github/workflows/   # CI and full-eval workflows
├── Dockerfile
└── docker-compose.yml
```
