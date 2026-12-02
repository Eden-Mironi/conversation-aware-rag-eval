"""
PySpark ingestion job: raw JSON files → bronze Delta table → silver Delta table.

Run this in a Databricks notebook or as a job.
Expects the raw JSON files to be in a Databricks Volume at VOLUME_PATH.

Bronze schema: url, title, raw_html, fetched_at
Silver schema: chunk_id, url, section_title, text, n_tokens, source_doc_hash
"""

# ---------------------------------------------------------------------------
# CONFIGURATION — edit these for your Databricks workspace
# ---------------------------------------------------------------------------
VOLUME_PATH = "/Volumes/main/carag/raw_docs"       # where you uploaded data/raw/
BRONZE_TABLE = "main.carag.bronze_docs"
SILVER_TABLE = "main.carag.silver_chunks"
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
# ---------------------------------------------------------------------------

import hashlib
import json
import re
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    LongType,
    StringType,
    StructField,
    StructType,
)

spark = SparkSession.builder.getOrCreate()


# ── Tokenisation helper (approximate, tiktoken not available on cluster) ──────

def approx_tokens(text: str) -> int:
    """Approximate token count: ~4 chars/token is a rough heuristic."""
    return max(1, len(text) // 4)


def clean_html(raw_html: str) -> str:
    """Strip HTML tags and normalise whitespace."""
    # Remove script/style blocks
    text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", raw_html, flags=re.S | re.I)
    # Remove all tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_section_title(raw_html: str, default: str = "") -> str:
    """Best-effort: extract first h1 or h2 from the raw HTML."""
    m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", raw_html, re.S | re.I)
    if m:
        return re.sub(r"<[^>]+>", "", m.group(1)).strip()
    return default


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping token-approximate chunks."""
    words = text.split()
    # Convert token sizes to word counts (rough: 1 token ≈ 0.75 words)
    word_chunk = max(1, int(chunk_size * 0.75))
    word_overlap = max(0, int(overlap * 0.75))
    step = max(1, word_chunk - word_overlap)
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + word_chunk]
        chunks.append(" ".join(chunk_words))
        i += step
    return chunks


# ── UDFs ──────────────────────────────────────────────────────────────────────

@F.udf(StringType())
def udf_clean_html(raw_html):
    return clean_html(raw_html or "")


@F.udf(StringType())
def udf_extract_section_title(raw_html, default):
    return extract_section_title(raw_html or "", default or "")


@F.udf(ArrayType(StringType()))
def udf_chunk_text(text):
    return chunk_text(text or "", CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)


@F.udf(LongType())
def udf_approx_tokens(text):
    return approx_tokens(text or "")


# ── Bronze ────────────────────────────────────────────────────────────────────

def ingest_bronze():
    print(f"[bronze] Reading raw JSON from {VOLUME_PATH}")

    raw_df = spark.read.option("multiline", "true").json(VOLUME_PATH + "/*.json")

    # Drop the manifest file row if it snuck in
    raw_df = raw_df.filter(F.col("url").isNotNull())

    bronze_df = raw_df.select(
        F.col("url"),
        F.col("title"),
        F.col("raw_html"),
        F.col("fetched_at"),
        F.md5(F.col("url")).alias("doc_hash"),
    ).dropDuplicates(["url"])

    (
        bronze_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(BRONZE_TABLE)
    )
    version = spark.sql(f"DESCRIBE HISTORY {BRONZE_TABLE} LIMIT 1").collect()[0]["version"]
    count = bronze_df.count()
    print(f"[bronze] Wrote {count} rows → {BRONZE_TABLE} (version {version})")
    return version


# ── Silver ────────────────────────────────────────────────────────────────────

def ingest_silver():
    print(f"[silver] Reading from {BRONZE_TABLE}")
    bronze_df = spark.read.table(BRONZE_TABLE)

    # Clean text and extract section title
    cleaned_df = bronze_df.select(
        F.col("url"),
        F.col("title"),
        F.col("doc_hash"),
        udf_clean_html(F.col("raw_html")).alias("clean_text"),
        udf_extract_section_title(F.col("raw_html"), F.col("title")).alias("section_title"),
    )

    # Chunk the cleaned text
    chunked_df = cleaned_df.select(
        F.col("url"),
        F.col("section_title"),
        F.col("doc_hash"),
        F.posexplode(udf_chunk_text(F.col("clean_text"))).alias("chunk_index", "text"),
    )

    # Add chunk_id and token count
    silver_df = chunked_df.select(
        F.concat_ws(
            "_", F.col("doc_hash"), F.col("chunk_index").cast("string")
        ).alias("chunk_id"),
        F.col("url"),
        F.col("section_title"),
        F.col("text"),
        udf_approx_tokens(F.col("text")).alias("n_tokens"),
    ).filter(F.length(F.col("text")) > 50)  # drop tiny remnants

    (
        silver_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(SILVER_TABLE)
    )

    version = spark.sql(f"DESCRIBE HISTORY {SILVER_TABLE} LIMIT 1").collect()[0]["version"]
    count = silver_df.count()
    print(f"[silver] Wrote {count} chunks → {SILVER_TABLE} (version {version})")
    return version


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bronze_version = ingest_bronze()
    silver_version = ingest_silver()
    print(f"\n[done] Bronze v{bronze_version}, Silver v{silver_version}")
    print(f"[done] Record these versions in your MLflow runs for reproducibility.")
