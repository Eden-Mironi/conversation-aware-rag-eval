"""
Phase 0: Verify all credentials by making one cheap call to each service.

Usage:
    python scripts/check_env.py
    make check-env
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    print("[warn] python-dotenv not installed; reading env directly")

from rich.console import Console
from rich.table import Table

console = Console()

REQUIRED_VARS = [
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_VERSION",
    "AZURE_CHAT_DEPLOYMENT",
    "AZURE_EMBED_DEPLOYMENT",
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "MLFLOW_EXPERIMENT_NAME",
]

PASS = "[green]PASS[/green]"
FAIL = "[red]FAIL[/red]"
SKIP = "[yellow]SKIP[/yellow]"


def check_env_vars() -> bool:
    table = Table(title="Environment Variables")
    table.add_column("Variable", style="cyan")
    table.add_column("Status")
    table.add_column("Value (truncated)")

    all_ok = True
    for var in REQUIRED_VARS:
        val = os.getenv(var, "")
        if val and val != f"<{var.lower().replace('_', '-')}>":
            status = PASS
            display = val[:20] + "…" if len(val) > 20 else val
            # Redact keys
            if "KEY" in var or "TOKEN" in var:
                display = val[:6] + "…" + val[-4:] if len(val) > 12 else "***"
        else:
            status = FAIL
            display = "(not set)"
            all_ok = False
        table.add_row(var, status, display)

    console.print(table)
    return all_ok


def check_foundry() -> bool:
    console.print("\n[bold]Checking Microsoft Foundry (Azure OpenAI)…[/bold]")
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
        # Cheapest possible call: list models
        response = client.models.list()
        console.print(f"  {PASS} Connected. Available deployments listed.")
        return True
    except Exception as e:
        console.print(f"  {FAIL} {e}")
        return False


def check_chat_deployment() -> bool:
    console.print("\n[bold]Checking chat deployment…[/bold]")
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
        deployment = os.environ.get("AZURE_CHAT_DEPLOYMENT", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": "Say 'ok' and nothing else."}],
            max_tokens=5,
            temperature=0,
        )
        console.print(f"  {PASS} Chat deployment '{deployment}' responded: {resp.choices[0].message.content!r}")
        return True
    except Exception as e:
        console.print(f"  {FAIL} Chat deployment: {e}")
        return False


def check_embed_deployment() -> bool:
    console.print("\n[bold]Checking embedding deployment…[/bold]")
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
        deployment = os.environ.get("AZURE_EMBED_DEPLOYMENT", "text-embedding-3-small")
        resp = client.embeddings.create(
            model=deployment,
            input=["test"],
        )
        dim = len(resp.data[0].embedding)
        console.print(f"  {PASS} Embedding deployment '{deployment}' returned {dim}-dim vector.")
        return True
    except Exception as e:
        console.print(f"  {FAIL} Embedding deployment: {e}")
        return False


def check_databricks() -> bool:
    console.print("\n[bold]Checking Databricks…[/bold]")
    host = os.getenv("DATABRICKS_HOST", "")
    token = os.getenv("DATABRICKS_TOKEN", "")
    if not host or not token:
        console.print(f"  {SKIP} DATABRICKS_HOST or DATABRICKS_TOKEN not set")
        return True  # not blocking for initial setup
    try:
        import requests as req
        resp = req.get(
            f"{host}/api/2.0/clusters/list",
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        resp.raise_for_status()
        console.print(f"  {PASS} Databricks workspace accessible at {host}")
        return True
    except Exception as e:
        console.print(f"  {FAIL} Databricks: {e}")
        return False


def main():
    console.print("[bold cyan]carag — Environment Check[/bold cyan]\n")

    env_ok = check_env_vars()
    if not env_ok:
        console.print(
            "\n[red]Some required variables are missing.[/red]\n"
            "Copy [cyan].env.example[/cyan] to [cyan].env[/cyan] and fill in your values:\n"
            "  cp .env.example .env\n"
        )

    foundry_ok = check_foundry()
    chat_ok = check_chat_deployment()
    embed_ok = check_embed_deployment()
    db_ok = check_databricks()

    console.print("\n" + "=" * 50)
    all_critical_ok = env_ok and foundry_ok and chat_ok and embed_ok
    if all_critical_ok and db_ok:
        console.print("[bold green]All checks passed. Ready to start![/bold green]")
        sys.exit(0)
    elif all_critical_ok:
        console.print("[bold yellow]Foundry checks passed. Set Databricks credentials when ready.[/bold yellow]")
        sys.exit(0)
    else:
        console.print("[bold red]Some checks failed. Fix the issues above before proceeding.[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
