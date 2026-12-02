"""Read the exported Delta table with deltalake, embed chunks, build FAISS index."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from deltalake import DeltaTable
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm

from carag.config import get_settings
from carag.llm import get_embeddings


def load_silver_table(delta_dir: Path | None = None) -> tuple[list[dict], int]:
    """Return (rows, delta_version) from the silver Delta export."""
    s = get_settings()
    delta_path = str(delta_dir or s.delta_export_dir)
    dt = DeltaTable(delta_path)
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
    index_file = index_dir / f"index_{cache_key}.pkl"

    if index_file.exists() and not force_rebuild:
        print(f"[data] Loading cached FAISS index from {index_file}")
        with open(index_file, "rb") as f:
            index = pickle.load(f)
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

    # Embed in batches to stay within rate limits
    batch_size = 100
    all_texts = [d.page_content for d in docs]
    all_embeddings: list[list[float]] = []
    for i in range(0, len(all_texts), batch_size):
        batch = all_texts[i : i + batch_size]
        all_embeddings.extend(embeddings.embed_documents(batch))

    index = FAISS.from_embeddings(
        text_embeddings=list(zip(all_texts, all_embeddings)),
        embedding=embeddings,
        metadatas=[d.metadata for d in docs],
    )

    with open(index_file, "wb") as f:
        pickle.dump(index, f)
    print(f"[data] FAISS index cached to {index_file}")

    return index, delta_version
