# Multi-stage build: builder → runtime
# Stage 1: install dependencies
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
# Install runtime deps only (no spark, no dev)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[dev]" --target /app/deps

# Stage 2: runtime image
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages
COPY --from=builder /app/deps /usr/local/lib/python3.11/site-packages/

# Copy source
COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY eval_data/ eval_data/
COPY scripts/ scripts/

# Copy pre-built data artifacts (FAISS index + Delta export)
# These should be built before docker build, or mounted via volume
COPY data/ data/

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()" || exit 1

EXPOSE 8000 8501

# Start both FastAPI and Streamlit
CMD ["sh", "-c", \
    "python -m uvicorn app.api:app --host 0.0.0.0 --port 8000 & \
     streamlit run app/ui.py --server.port 8501 --server.address 0.0.0.0"]
