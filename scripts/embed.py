#!/usr/bin/env python3
"""
scripts/embed.py
----------------
Chunk markdown files in DOCS_DIR, embed them with Ollama, save checkpoints,
then load everything into the ChromaDB vector store.

Supports pause/resume: re-run the script at any time and already-embedded
chunks are instantly skipped.

Usage:
    python scripts/embed.py [--reset]

Options:
    --reset   Delete the existing vector store collection before embedding.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.logging import RichHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
console = Console()


def main() -> None:
    reset = "--reset" in sys.argv

    from src import config
    from src.chunker import MarkdownChunker
    from src.embedder import OllamaEmbedder
    from src.vector_store import VectorStore

    console.rule("[bold blue]RAG Embedding Pipeline[/bold blue]")
    console.print(f"  Docs dir        : [green]{config.DOCS_DIR}[/green]")
    console.print(f"  Embedding model : [green]{config.EMBEDDING_MODEL}[/green]")
    console.print(f"  Vector store    : [green]{config.VECTOR_STORE_NAME}[/green]")
    console.print(f"  Checkpoint dir  : [green]{config.CHECKPOINTS_DIR}[/green]")
    console.rule()

    # ── Step 1: chunk ─────────────────────────────────────────────────────────
    console.print("[bold]Step 1/3[/bold]  Chunking markdown files …")
    chunker = MarkdownChunker()
    chunks = chunker.chunk_directory()

    if not chunks:
        console.print(
            f"[red]No chunks found in [bold]{config.DOCS_DIR}[/bold].  "
            "Add markdown files or run scrape.py first.[/red]"
        )
        sys.exit(1)

    console.print(f"  → [bold]{len(chunks)}[/bold] chunks created\n")

    # ── Step 2: embed ─────────────────────────────────────────────────────────
    console.print("[bold]Step 2/3[/bold]  Embedding chunks (checkpoint-aware) …")
    embedder = OllamaEmbedder()
    checkpoint = embedder.embed_chunks(chunks)
    console.print(f"  → [bold]{checkpoint.total}[/bold] embeddings in checkpoint\n")

    # ── Step 3: store ─────────────────────────────────────────────────────────
    console.print("[bold]Step 3/3[/bold]  Loading into vector store …")
    store = VectorStore()

    if reset:
        console.print("  [yellow]--reset flag set: clearing existing collection…[/yellow]")
        store.clear()

    added = store.load_from_checkpoint(checkpoint)

    console.rule("[bold green]Done[/bold green]")
    console.print(
        f"  Added [bold]{added}[/bold] new chunks.  "
        f"Vector store now has [bold]{store.count()}[/bold] documents."
    )


if __name__ == "__main__":
    main()
