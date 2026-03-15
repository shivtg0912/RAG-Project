#!/usr/bin/env python3
"""
scripts/query.py
----------------
Interactive REPL for querying the embedded AOSP documentation.

Usage:
    python scripts/query.py [--no-stream]

In-prompt flags (append to any question):
    --no-bm25    disable BM25 sparse retrieval for this query
    --no-tfidf   disable TF-IDF sparse retrieval for this query
    --no-dense   disable dense vector retrieval for this query
    --k=N        override top-k for this query

Commands:
    help         show this message
    quit / exit  leave the REPL
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel

# Only show WARNING+ from third-party libs; INFO+ from src.*
logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True)],
)
logging.getLogger("src").setLevel(logging.INFO)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

console = Console()

_HELP = """\
[bold]In-prompt flags[/bold] (append to your question):
  [cyan]--no-bm25[/cyan]   disable BM25 retrieval for this query
  [cyan]--no-tfidf[/cyan]  disable TF-IDF retrieval for this query
  [cyan]--no-dense[/cyan]  disable dense vector retrieval for this query
  [cyan]--k=N[/cyan]       override top-k (e.g. --k=5)

[bold]Commands[/bold]:
  [cyan]help[/cyan]        show this message
  [cyan]quit[/cyan]        exit
"""


def _parse_flags(raw: str):
    """Extract inline flags from raw question string."""
    flags = {
        "use_bm25": "--no-bm25" not in raw,
        "use_tfidf": "--no-tfidf" not in raw,
        "use_dense": "--no-dense" not in raw,
        "top_k": None,
    }
    clean = raw
    for flag in ("--no-bm25", "--no-tfidf", "--no-dense"):
        clean = clean.replace(flag, "")
    for part in raw.split():
        if part.startswith("--k="):
            try:
                flags["top_k"] = int(part.split("=", 1)[1])
            except ValueError:
                pass
            clean = clean.replace(part, "")
    return clean.strip(), flags


def main() -> None:
    stream = "--no-stream" not in sys.argv

    from src import config
    from src.embedder import OllamaEmbedder
    from src.vector_store import VectorStore
    from src.retriever import HybridRetriever
    from src.rag_pipeline import RAGPipeline

    console.print(
        Panel.fit(
            "[bold blue]Android AOSP RAG Assistant[/bold blue]\n"
            f"Embedding : [green]{config.EMBEDDING_MODEL}[/green]   "
            f"LLM : [green]{config.LLM_MODEL}[/green]   "
            f"Store : [green]{config.VECTOR_STORE_NAME}[/green]",
            border_style="blue",
        )
    )

    console.print("[dim]Loading components …[/dim]")
    embedder = OllamaEmbedder()
    store = VectorStore()

    if store.count() == 0:
        console.print(
            "[red bold]Vector store is empty![/red bold]  "
            "Run [cyan]python scripts/embed.py[/cyan] first."
        )
        sys.exit(1)

    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    pipeline = RAGPipeline(retriever=retriever, embedder=embedder)

    console.print(
        f"[green]Ready.[/green]  "
        f"[bold]{store.count()}[/bold] chunks indexed.  "
        "Type [cyan]help[/cyan] for options, [cyan]quit[/cyan] to exit.\n"
    )

    while True:
        try:
            raw = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not raw:
            continue

        cmd = raw.lower()
        if cmd in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if cmd == "help":
            console.print(_HELP)
            continue

        question, flags = _parse_flags(raw)
        if not question:
            continue

        pipeline.query(
            question=question,
            top_k=flags["top_k"],
            stream=stream,
            use_bm25=flags["use_bm25"],
            use_tfidf=flags["use_tfidf"],
            use_dense=flags["use_dense"],
        )


if __name__ == "__main__":
    main()
