"""Read the exported Delta table with deltalake, embed chunks, build FAISS index."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deltalake import DeltaTable
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm

from carag.config import get_settings
from carag.llm import get_embeddings


def load_silver_table(delta_dir: Path | None = None) -> tuple[list[dict], int]:
    """Return (rows, delta_version) from the silver Delta export.

    Supports two formats:
    - A Delta table directory (preferred): read with deltalake
    - A CSV file named silver_chunks.csv in the export dir (fallback)
    """
    import pandas as pd

    s = get_settings()
    export_dir = Path(delta_dir or s.delta_export_dir)

    # CSV fallback (exported from Databricks SQL API)
    csv_path = export_dir / "silver_chunks.csv"
    if csv_path.exists() and not (export_dir / "_delta_log").exists():
        df = pd.read_csv(csv_path)
        rows = df.to_dict(orient="records")
        version = 0  # version 0 from the ingestion run
        print(f"[data] Loaded CSV export, {len(rows)} chunks (Delta version {version})")
        return rows, version

    # Delta table format
    dt = DeltaTable(str(export_dir))
    version = dt.version()
    df = dt.to_pandas()
    rows = df.to_dict(orient="records")
    print(f"[data] Loaded Delta table version {version}, {len(rows)} chunks")
    return rows, version


def _chunk_cache_key(rows: list[dict]) -> str:
    payload = json.dumps(
        [{"chunk_id": r["chunk_id"], "text": r["text"]} for r in rows], sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_faiss_index(
    rows: list[dict] | None = None,
    delta_dir: Path | None = None,
    index_dir: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[FAISS, int]:
    """Build (or load from cache) a FAISS index. Returns (index, delta_version)."""
    s = get_settings()
    index_dir = Path(index_dir or s.faiss_index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    if rows is None:
        rows, delta_version = load_silver_table(delta_dir)
    else:
        _, delta_version = load_silver_table(delta_dir)

    cache_key = _chunk_cache_key(rows)
    cache_subdir = index_dir / f"index_{cache_key}"

    if cache_subdir.exists() and not force_rebuild:
        print(f"[data] Loading cached FAISS index from {cache_subdir}")
        embeddings = get_embeddings()
        index = FAISS.load_local(
            str(cache_subdir), embeddings, allow_dangerous_deserialization=True
        )
        return index, delta_version

    print(f"[data] Building FAISS index for {len(rows)} chunks…")
    embeddings = get_embeddings()
    docs = [
        Document(
            page_content=r["text"],
            metadata={
                "chunk_id": r["chunk_id"],
                "url": r.get("url", ""),
                "section_title": r.get("section_title", ""),
                "n_tokens": r.get("n_tokens", 0),
            },
        )
        for r in tqdm(rows, desc="Building docs")
    ]

    # Embed in batches with retry/backoff for S0 rate limits
    import time

    batch_size = 50
    all_texts = [d.page_content for d in docs]
    all_embeddings: list[list[float]] = []
    n_batches = (len(all_texts) + batch_size - 1) // batch_size
    for i in range(0, len(all_texts), batch_size):
        batch = all_texts[i : i + batch_size]
        batch_num = i // batch_size + 1
        for attempt in range(6):
            try:
                all_embeddings.extend(embeddings.embed_documents(batch))
                print(f"[data] Embedded batch {batch_num}/{n_batches}")
                break
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    wait = min(60 * (attempt + 1), 120)
                    print(f"[data] Rate limit on batch {batch_num}, waiting {wait}s…")
                    time.sleep(wait)
                else:
                    raise
        else:
            raise RuntimeError(f"Embedding batch {batch_num} failed after 6 attempts")

    index = FAISS.from_embeddings(
        text_embeddings=list(zip(all_texts, all_embeddings, strict=False)),
        embedding=embeddings,
        metadatas=[d.metadata for d in docs],
    )

    cache_subdir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(cache_subdir))
    print(f"[data] FAISS index saved to {cache_subdir}")

    return index, delta_version
