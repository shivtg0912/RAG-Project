#!/usr/bin/env python3
"""
scripts/scrape.py
-----------------
Crawl the configured domain and save pages as markdown to DOCS_DIR.

Usage:
    python scripts/scrape.py

Configuration (via .env):
    VALID_DOMAIN, START_URL, BLOCKED_URLS, DOCS_DIR,
    MAX_CONCURRENT_REQUESTS, SCRAPER_DELAY, REQUEST_TIMEOUT
"""
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.logging import RichHandler
from rich.console import Console

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
# Quiet noisy third-party loggers
logging.getLogger("aiohttp").setLevel(logging.WARNING)
logging.getLogger("charset_normalizer").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
console = Console()


async def main() -> None:
    from src import config
    from src.scraper import scrape_domain

    console.rule("[bold blue]RAG Scraper[/bold blue]")
    console.print(f"  Domain  : [green]{config.VALID_DOMAIN}[/green]")
    console.print(f"  Start   : [green]{config.START_URL}[/green]")
    console.print(f"  Output  : [green]{config.DOCS_DIR}[/green]")
    console.print(f"  Workers : [green]{config.MAX_CONCURRENT_REQUESTS}[/green]")
    if config.BLOCKED_URLS:
        console.print(f"  Blocked : [yellow]{config.BLOCKED_URLS}[/yellow]")
    console.rule()

    url_map = await scrape_domain()

    console.rule("[bold green]Done[/bold green]")
    console.print(f"  Saved [bold]{len(url_map)}[/bold] pages to [green]{config.DOCS_DIR}[/green]")


if __name__ == "__main__":
    asyncio.run(main())
