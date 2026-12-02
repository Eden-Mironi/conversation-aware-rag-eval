"""CLI entry points: `make chat STRATEGY=S2`."""

from __future__ import annotations

import typer
from pathlib import Path
from rich.console import Console
from rich.markdown import Markdown

REPO_ROOT = Path(__file__).parent.parent.parent
app = typer.Typer()
console = Console()

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass


@app.command()
def chat(
    strategy: str = typer.Option("S2", help="Strategy ID: S0–S5"),
    k: int = typer.Option(5, help="Number of chunks to retrieve"),
):
    """Interactive multi-turn chat with the RAG assistant."""
    from carag.config import get_eval_config
    from carag.data import build_faiss_index
    from carag.llm import get_chat_llm
    from carag.pipeline import run_turn
    from carag.strategies import get_strategy

    console.print(f"[bold cyan]Accessibility RAG Assistant[/bold cyan] (strategy={strategy})")
    console.print("Type 'quit' or Ctrl-C to exit.\n")

    index, delta_version = build_faiss_index()
    llm = get_chat_llm(temperature=0)
    strat = get_strategy(strategy, k=k)
    history: list[tuple[str, str]] = []

    while True:
        try:
            question = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if not question:
            continue

        result = run_turn(history, question, strat, index, llm)

        console.print("\n[bold blue]Assistant:[/bold blue]")
        console.print(Markdown(result.answer))
        console.print(f"\n[dim]Retrieved {len(result.retrieval.docs)} chunks. Query: {result.retrieval.query[:80]}…[/dim]\n")

        history.append(("human", question))
        history.append(("assistant", result.answer))


if __name__ == "__main__":
    app()
