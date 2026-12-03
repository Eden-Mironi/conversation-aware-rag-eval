"""
Export the silver Delta table from Databricks to a local directory.

Run locally after the ingestion job finishes:
    python ingestion/databricks/export_silver.py

Requires: databricks CLI authenticated + DATABRICKS_HOST/TOKEN in .env
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent

# Load .env
try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
SILVER_TABLE = "main.carag.silver_chunks"
LOCAL_EXPORT_DIR = REPO_ROOT / "data" / "delta_export"


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main():
    LOCAL_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Use databricks CLI to export the table as Delta files
    # The table is stored in the Databricks Unity Catalog at:
    #   dbfs:/user/hive/warehouse/main.db/carag/silver_chunks/
    # We copy it locally using the databricks fs cp command.

    print(f"[export] Exporting {SILVER_TABLE} → {LOCAL_EXPORT_DIR}")
    print("[export] This copies the Delta table files from DBFS to your local machine.")
    print()

    # Check databricks CLI is available
    result = subprocess.run(["databricks", "--version"], capture_output=True)
    if result.returncode != 0:
        print("ERROR: databricks CLI not found. Install it:")
        print("  pip install databricks-cli  or  brew install databricks/tap/databricks")
        sys.exit(1)

    # Construct the DBFS path for Unity Catalog managed tables
    # For Unity Catalog, the path is under /user/hive/warehouse/<catalog>.db/<schema>/<table>
    dbfs_path = "dbfs:/user/hive/warehouse/carag.db/silver_chunks"

    print(f"[export] Copying from {dbfs_path}")
    print(f"[export] To: {LOCAL_EXPORT_DIR}")
    print()
    print("NOTE: If the path above is wrong, check the Delta table location in Databricks:")
    print(f"  DESCRIBE DETAIL {SILVER_TABLE}")
    print("  Then update the dbfs_path in this script.")
    print()

    run(
        [
            "databricks",
            "fs",
            "cp",
            "--recursive",
            "--overwrite",
            dbfs_path,
            str(LOCAL_EXPORT_DIR),
        ]
    )

    print(f"\n[export] Done. Delta table exported to {LOCAL_EXPORT_DIR}")
    print(
        '[export] Now run: python -c "from carag.data import build_faiss_index; build_faiss_index()"'
    )


if __name__ == "__main__":
    main()
