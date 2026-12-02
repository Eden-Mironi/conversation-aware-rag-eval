# Design Decisions

This file explains every major design choice in plain language.
It's written for Eden to review before interviews.

---

## Phase 0: Setup and scaffolding

### Why `pyproject.toml` with pinned versions?

**What:** We use `pyproject.toml` with exact version pins (e.g., `langchain==0.3.25`) instead of version ranges.

**Why:** LangChain, RAGAS and the Azure SDKs break backwards compatibility frequently. If you just write `langchain>=0.3`, the next person who runs this in six months could get a completely different version with different APIs. Pinned versions mean the results are reproducible — you can prove the CI run from three months ago used the same code.

**Alternative:** Use version ranges with `>=`. Easier to maintain but non-reproducible. For a production service you'd use a lock file (`uv.lock`).

**Interview question:** "Why are reproducible environments important for ML experiments?" Answer: so you can re-run an experiment and get the same result, and so you can trust that CI is testing the same code that runs in production.

---

## Phase 1: Corpus and ingestion

### Why PySpark + Delta Lake on Databricks for a small corpus?

**What:** We use a PySpark job on Databricks to ingest ~300–1,000 W3C web pages into Delta tables (bronze for raw HTML, silver for text chunks). The corpus is small enough to process locally in seconds, but we use Databricks anyway.

**Why:** This is about demonstrating pipeline habits, not scale. The two real benefits are:
1. **Delta version history** — every run records which version of the silver table it used. If you retrain or re-evaluate, you can check out exactly the data that produced those results (Delta's time travel).
2. **Separation of concerns** — the ingestion job, the evaluation, and the app all read from the same versioned artifact. Any change to the chunking logic creates a new Delta version, which flows into the MLflow run parameters automatically.

**Alternative:** Just chunk the HTML locally with a Python script. Faster, simpler, but you lose the audit trail.

**Interview question:** "Why use Spark for a dataset that fits in memory?" Answer: pipeline habits, auditability, and Delta version history — not scale. Be honest about this.

---

### Why ~500-token chunks with ~50-token overlap?

**What:** Each W3C document section is split into chunks of about 500 tokens, with 50 tokens of overlap between adjacent chunks.

**Why:** 500 tokens is a sweet spot for `text-embedding-3-small`: long enough to contain a coherent idea (a full success criterion explanation), short enough that the embedding captures the specific topic rather than a vague average. The 50-token overlap prevents cutting a sentence in half and losing context at chunk boundaries.

**Alternative:** Larger chunks (1,000 tokens) reduce fragmentation but make retrieval less precise — the embedding averages over more concepts. Smaller chunks (100 tokens) are precise but often incomplete on their own.

---

## Phase 2: Evaluation dataset

### Why human-verify the evaluation conversations?

**What:** The LLM drafts ~60 conversations, then Eden reviews every follow-up turn (target: ≥150 turns) using the annotation tool. Only verified turns go into `conversations.jsonl`.

**Why:** An evaluation set that was entirely LLM-generated has a known flaw: the same LLM that generates the questions will also score highly when asked to evaluate. This is called "evaluation contamination". Human review breaks the loop — the reference answers are ground truth, not the LLM's opinion of its own output.

**Alternative:** Use a fully automated process. Much faster, but the results are only as good as the LLM's judgment — which is exactly what you're trying to measure.

**Interview question:** "What's the risk of evaluating with the same model that generated your test data?" This is the contamination problem. The model learns to game its own tests.

---

## Phase 3: RAG strategies

### Why six strategies (S0–S5)?

**What:** Six strategies test progressively more sophisticated ways to handle conversation history:
- S0: ignore history (baseline)
- S1: concatenate everything
- S2: LLM rewrites the question to be self-contained
- S3: S2 + generate a hypothetical answer to retrieve with (HyDE)
- S4: S2 + generate paraphrases + reciprocal rank fusion
- S5: winning retrieval strategy + summary memory for the generation prompt

**Why:** The question is not just "which is best?" — it's "where do the wins come from?" Breaking it into these steps lets you separate retrieval quality (S0–S4) from generation context quality (S5). That's a richer story than just comparing two approaches.

**Alternative:** Just compare S0 vs S2 vs S5. Simpler, but you lose visibility into what's driving the improvement.

---

### Why LangChain's SQLite disk cache?

**What:** Every LLM and embedding call is cached to a local SQLite database. If you re-run the same prompt with the same model, the response is returned instantly from disk.

**Why:** This project aims to cost under $15 total. Without caching, running 6 strategies × 150 turns × RAGAS judge calls could easily cost $5–10 per run. With caching, the second run costs ~$0 because every call is a cache hit.

**Alternative:** No caching (expensive on reruns), or a Redis cache (adds infrastructure complexity). SQLite is the right tradeoff for a local experiment.

---

## Phase 4: Evaluation with RAGAS

### Why RAGAS + retrieval hit rate?

**What:** RAGAS computes three LLM-judge metrics: faithfulness (is the answer supported by the context?), context precision (is retrieved content relevant?), and context recall (did we retrieve the chunks that contain the answer?). We also compute retrieval hit rate — the fraction of gold chunk IDs that appear in the retrieved set — which requires no LLM.

**Why:** LLM-judge metrics are noisy. The model can hallucinate a high score. The hit rate provides a cheap, deterministic sanity check: if S2 has better context recall (RAGAS) but worse hit rate (deterministic), that's a red flag that the LLM judge is inconsistent.

**Alternative:** Use only RAGAS (less stable), or only hit rate (doesn't measure answer quality, only retrieval).

**Interview question:** "Where does LLM-as-a-judge fail?" Answer: it can be inconsistent, biased toward longer answers, and prone to awarding high scores to confident-sounding wrong answers. That's why we cross-validate with a judge-free metric.

---

## Phase 5: Statistics

### Why resample whole conversations, not individual turns?

**What:** The bootstrap resamples whole conversations at the conversation level, not individual turns.

**Why:** Turns within a conversation are correlated — if the first answer is bad, the follow-up answers are likely bad too (because the retrieval and history context carry errors forward). If you resample individual turns, you implicitly assume independence, which makes the confidence intervals narrower than they really are. Narrower CIs mean you're more likely to claim a significant difference when there isn't one (false positive).

**Alternative:** Resample individual turns. Easier to implement, but statistically wrong for correlated data.

**Interview question:** "Why do you resample at the conversation level?" Answer: because turns within a conversation are correlated — the same error propagates across turns. Resampling individual turns violates the independence assumption of the bootstrap.

---

### Why Holm correction instead of Bonferroni?

**What:** We compare 5 strategies × 4 metrics = 20 comparisons. Holm correction adjusts the p-values to control the family-wise error rate.

**Why:** With 20 comparisons, you'd expect about 1 false positive even if all null hypotheses are true. Holm correction is a step-down procedure: it's uniformly more powerful than Bonferroni (finds more true positives) while still controlling the error rate. Bonferroni is the most conservative option; Holm gives you more statistical power for the same guarantees.

**Alternative:** Bonferroni (too conservative, misses true effects), or no correction (too many false positives). Holm is the right middle ground.

---

## Phase 6: App and Docker

### Why FastAPI + Streamlit instead of a single framework?

**What:** A FastAPI backend exposes a `/chat` REST API, and a separate Streamlit app serves the chat UI.

**Why:** Separating them means the API can be tested independently (e.g., with curl or the evaluation script), and the UI can be replaced with something else (a React frontend, a Slack bot) without changing the backend. It also makes CI easier: the smoke evaluation can hit the API directly without spinning up a UI.

**Alternative:** A single FastAPI app serving an HTML frontend. More integrated but harder to test and extend.

---

## Phase 7: CI

### What does CI actually guard against?

**What:** CI runs on every push: ruff (lint), pytest (mocked, free), Docker build, and a smoke evaluation (20 turns, real Foundry calls, real MLflow logs).

**Why each step:**
- **Ruff:** catches import errors, unused variables, style issues before they reach review.
- **Pytest (mocked):** catches logic bugs in the pipeline and strategy code without spending money.
- **Docker build:** catches missing dependencies, build errors that wouldn't appear in local dev.
- **Smoke eval:** catches regressions in the actual end-to-end system — a code change that breaks retrieval would show up here as a faithfulness drop below the threshold.

**What CI does NOT guard against:** data drift, model version changes on the Foundry side, or slow degradation. Those need production monitoring.

---

*Add your own notes here after the full evaluation (Phase 5).*
