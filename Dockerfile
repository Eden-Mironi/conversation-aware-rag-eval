# Multi-stage build: builder → runtime
# Stage 1: install dependencies
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[dev]"

# Stage 2: runtime image (reuse builder's full python env)
FROM builder AS runtime

WORKDIR /app

COPY app/ app/
COPY configs/ configs/
COPY eval_data/ eval_data/
COPY scripts/ scripts/
COPY data/ data/

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()" || exit 1

EXPOSE 8000 8501

CMD ["sh", "-c", \
    "python -m uvicorn app.api:app --host 0.0.0.0 --port 8000 & \
     python -m streamlit run app/ui.py --server.port 8501 --server.address 0.0.0.0"]
