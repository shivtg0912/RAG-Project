"""
Async parallel web scraper.

Crawls a domain starting from START_URL, discovering new links on each page
and scraping them concurrently.  Progress is saved to a JSON checkpoint so
the crawl can be paused and resumed.

Output: individual .md files saved to DOCS_DIR.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urldefrag, urlparse, urlunparse

import aiofiles
import aiohttp
from bs4 import BeautifulSoup
from markdownify import markdownify as md_convert

from . import config

logger = logging.getLogger(__name__)

# ── Helpers ────────────────────────────────────────────────────────────────────

_SKIP_EXTENSIONS = frozenset(
    {".pdf", ".zip", ".tar", ".gz", ".png", ".jpg", ".jpeg", ".gif",
     ".svg", ".ico", ".css", ".js", ".json", ".xml", ".rss"}
)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; RAGScraper/1.0; "
        "educational use — scraping open-source Android docs)"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# ── Parse VALID_DOMAIN into (netloc, path-prefix) once at import time ─────────
# VALID_DOMAIN may be just a hostname ("source.android.com") or include a path
# prefix ("source.android.com/docs/").  We check both parts in _is_scrapeable.
_DOMAIN_NETLOC: str
_DOMAIN_PATH_PREFIX: str  # always ends with "/"; "/" means "any path"

_netloc_part, _slash, _path_part = config.VALID_DOMAIN.partition("/")
_DOMAIN_NETLOC = _netloc_part.lower()
if _slash:
    _DOMAIN_PATH_PREFIX = "/" + _path_part.rstrip("/") + "/"
else:
    _DOMAIN_PATH_PREFIX = "/"  # no path restriction


def _normalize_url(url: str) -> str:
    """Strip fragment, query string, and trailing slash for deduplication.

    Query parameters are dropped entirely — AOSP page content is not
    query-dependent, so ``?hl=zh-cn``, ``?hl=en``, ``?tab=x`` etc. all
    resolve to the same English page and must not produce duplicate files.
    """
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        path=parsed.path.rstrip("/") or "/",
        query="",
        params="",
    )
    return urlunparse(normalized)


def _is_scrapeable(url: str, visited: set[str]) -> bool:
    """Return True if this URL should be fetched."""
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return False

    netloc = parsed.netloc
    if netloc != _DOMAIN_NETLOC and not netloc.endswith("." + _DOMAIN_NETLOC):
        return False

    # Enforce path prefix when VALID_DOMAIN includes one (e.g. "host/docs/")
    if _DOMAIN_PATH_PREFIX != "/" and not (parsed.path + "/").startswith(_DOMAIN_PATH_PREFIX):
        return False

    if url in visited:
        return False

    ext = Path(parsed.path).suffix.lower()
    if ext in _SKIP_EXTENSIONS:
        return False

    for blocked in config.BLOCKED_URLS:
        if blocked and blocked in url:
            return False

    return True


def _url_to_filename(url: str) -> str:
    """Convert a URL into a safe markdown filename based on its path."""
    parsed = urlparse(url)
    path = parsed.path.strip("/").replace("/", "__") or "index"
    path = re.sub(r"[^\w\-_.]", "_", path)
    return f"{path}.md"


def _extract_links(html: str, base_url: str) -> set[str]:
    """Return all normalized in-domain links found on the page."""
    soup = BeautifulSoup(html, "lxml")
    links: set[str] = set()
    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        full = _normalize_url(urljoin(base_url, href))
        links.add(full)
    return links


_MD_LINK_RE = re.compile(r"\[(?:[^\]]*)\]\(([^)\s]+)[^)]*\)")
_SOURCE_COMMENT_RE = re.compile(r"<!--\s*source:\s*(\S+)\s*-->")


def _extract_links_from_markdown(filepath: Path) -> set[str]:
    """
    Return HTTP links found in an already-saved markdown file.

    Reads the ``<!-- source: URL -->`` comment written by ``_html_to_markdown``
    to resolve any relative links, then collects all ``[text](href)`` targets.
    """
    try:
        text = filepath.read_text(encoding="utf-8")
    except OSError:
        return set()

    base_url: str | None = None
    m = _SOURCE_COMMENT_RE.search(text)
    if m:
        base_url = m.group(1)

    links: set[str] = set()
    for m in _MD_LINK_RE.finditer(text):
        href = m.group(1).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        resolved = urljoin(base_url, href) if base_url else href
        full = _normalize_url(resolved)
        if full.startswith("http"):
            links.add(full)
    return links


def _html_to_markdown(html: str, source_url: str) -> str:
    """
    Convert raw HTML to clean markdown.

    Strips navigation/sidebar noise and targets the main content area.
    Returns empty string if the page looks like boilerplate (< 150 chars).
    """
    soup = BeautifulSoup(html, "lxml")

    # Remove non-content elements.
    # Note: <aside> is intentionally NOT removed here — DevSite uses
    # <aside class="note|warning|caution"> for inline content callouts.
    # Navigation asides are caught by the class/id selectors below.
    for sel in (
        "nav", "footer", "header", "script", "style", "noscript",
        "[class*='nav']", "[class*='sidebar']", "[class*='cookie']",
        "[class*='banner']", "[id*='nav']", "[id*='sidebar']",
        "[class*='toc']",
    ):
        for el in soup.select(sel):
            el.decompose()

    # Prefer documented content containers (Android Source uses devsite)
    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find(class_="devsite-article-body")
        or soup.find(id="jd-content")
        or soup.find(id="content")
        or soup.find(class_="content")
        or soup.body
    )

    if not main:
        return ""

    # Replace <img> with its alt text so RAG can use image descriptions,
    # or drop it entirely if the alt is empty or a generic placeholder.
    # This also avoids CDN image URLs appearing in the markdown (SSL issues).
    for img in main.find_all("img"):
        alt = img.get("alt", "").strip()
        if alt and alt.lower() not in ("image", "icon", "logo", "photo", "figure", ""):
            img.replace_with(f"[Figure: {alt}]")
        else:
            img.decompose()

    # Page title from <h1> or <title>
    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    raw_md = md_convert(
        str(main),
        heading_style="ATX",
        bullets="-",
        newline_style="backslash",
    )

    # Collapse excessive blank lines
    raw_md = re.sub(r"\n{3,}", "\n\n", raw_md).strip()

    if len(raw_md) < 150:
        return ""

    # Prepend a source-URL comment and title so chunker can pick them up
    header = f"<!-- source: {source_url} -->\n\n"
    if title and not raw_md.startswith("# "):
        header += f"# {title}\n\n"

    return header + raw_md


# ── Core fetch ────────────────────────────────────────────────────────────────

async def _fetch(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str | None]:
    """
    Fetch one URL.  Returns (url, html_text) or (url, None) on failure.
    Respects the semaphore for concurrency limiting.
    """
    async with semaphore:
        # Polite delay so we don't hammer the server
        await asyncio.sleep(config.SCRAPER_DELAY)
        try:
            timeout = aiohttp.ClientTimeout(total=config.REQUEST_TIMEOUT)
            async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
                if resp.status != 200:
                    logger.debug("HTTP %d — %s", resp.status, url)
                    return url, None
                ct = resp.headers.get("content-type", "")
                if "text/html" not in ct:
                    logger.debug("Non-HTML (%s) — %s", ct, url)
                    return url, None
                html = await resp.text(errors="replace")
                return url, html
        except asyncio.TimeoutError:
            logger.warning("Timeout — %s", url)
        except aiohttp.ClientError as exc:
            logger.warning("Client error (%s) — %s", exc, url)
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected error (%s) — %s", exc, url)
        return url, None


# ── Checkpoint helpers ────────────────────────────────────────────────────────

_PROGRESS_FILENAME = ".scraper_progress.json"


def _load_progress(output_dir: Path) -> dict[str, Any]:
    f = output_dir / _PROGRESS_FILENAME
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Corrupt progress file — starting fresh")
    return {"visited": [], "url_map": {}, "pending": [], "stats": {"scraped": 0, "skipped": 0, "errors": 0}}


async def _save_progress(
    output_dir: Path,
    visited: set[str],
    pending: list[str],
    url_map: dict[str, str],
    stats: dict[str, int],
) -> None:
    data = {
        "visited": list(visited),
        "pending": pending,
        "url_map": url_map,
        "stats": stats,
    }
    async with aiofiles.open(output_dir / _PROGRESS_FILENAME, "w", encoding="utf-8") as fh:
        await fh.write(json.dumps(data, indent=2))


# ── Main entry point ──────────────────────────────────────────────────────────

async def scrape_domain(output_dir: Path | None = None) -> dict[str, str]:
    """
    Crawl the configured domain (VALID_DOMAIN) starting at START_URL.

    Pages are saved as markdown files inside *output_dir* (defaults to
    DOCS_DIR).  A checkpoint file allows resuming an interrupted crawl.

    Returns a mapping of {url: filepath}.
    """
    output_dir = output_dir or config.DOCS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load checkpoint ────────────────────────────────────────────────────────
    progress = _load_progress(output_dir)
    visited: set[str] = set(progress["visited"])
    url_map: dict[str, str] = progress["url_map"]
    stats: dict[str, int] = progress.get("stats") or {"scraped": 0, "skipped": 0, "errors": 0}

    # Seed queue: pending from last run + the start URL if not yet visited
    start = _normalize_url(config.START_URL)
    frontier: list[str] = progress.get("pending", [])
    if start not in visited:
        frontier.append(start)

    if not frontier:
        logger.info("Nothing left to scrape — all URLs already visited.")
        return url_map

    if visited:
        logger.info("Resuming scrape: %d already visited, %d in queue", len(visited), len(frontier))

    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS)
    connector = aiohttp.TCPConnector(
        limit=config.MAX_CONCURRENT_REQUESTS * 2,
        ssl=False,
        enable_cleanup_closed=True,
    )

    async with aiohttp.ClientSession(headers=_HEADERS, connector=connector) as session:
        while frontier:
            # Grab a batch of URLs to process concurrently
            batch_size = config.MAX_CONCURRENT_REQUESTS * 3
            batch: list[str] = []
            new_frontier: list[str] = []
            recovered_links: list[str] = []

            for i, url in enumerate(frontier):
                nurl = _normalize_url(url)
                if nurl in visited:
                    continue

                # Already saved to disk — skip HTTP fetch, recover links from the
                # saved markdown file so newly referenced pages are discovered.
                if nurl in url_map:
                    cached = Path(url_map[nurl])
                    if cached.exists():
                        visited.add(nurl)
                        for link in _extract_links_from_markdown(cached):
                            if _is_scrapeable(link, visited):
                                recovered_links.append(link)
                        continue

                if not _is_scrapeable(nurl, visited):
                    continue

                visited.add(nurl)
                batch.append(nurl)
                if len(batch) >= batch_size:
                    new_frontier.extend(frontier[i + 1:])
                    break

            frontier = new_frontier + recovered_links

            if not batch and not frontier:
                break

            if not batch:
                # All frontier URLs were already cached; recovered links queued.
                continue

            logger.info(
                "Fetching batch of %d URLs  (total visited: %d, queue: %d)",
                len(batch), len(visited), len(frontier),
            )

            tasks = [_fetch(session, url, semaphore) for url in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            save_needed = False

            for result in results:
                if isinstance(result, BaseException):
                    stats["errors"] += 1
                    continue

                url, html = result
                if html is None:
                    stats["skipped"] += 1
                    continue

                # Discover new links and add to frontier
                new_links = _extract_links(html, url)
                for link in new_links:
                    if _is_scrapeable(link, visited):
                        frontier.append(link)

                # Convert and save
                markdown = _html_to_markdown(html, url)
                if not markdown:
                    stats["skipped"] += 1
                    continue

                filename = _url_to_filename(url)
                filepath = output_dir / filename

                try:
                    async with aiofiles.open(filepath, "w", encoding="utf-8") as fh:
                        await fh.write(markdown)
                    url_map[url] = str(filepath)
                    stats["scraped"] += 1
                    save_needed = True
                    logger.info("Saved  %s  ← %s", filename, url)
                except OSError as exc:
                    logger.error("Could not write %s: %s", filepath, exc)
                    stats["errors"] += 1

            if save_needed:
                await _save_progress(output_dir, visited, frontier, url_map, stats)

    # Final checkpoint
    await _save_progress(output_dir, visited, [], url_map, stats)

    logger.info(
        "Scraping complete — scraped: %d, skipped: %d, errors: %d",
        stats["scraped"], stats["skipped"], stats["errors"],
    )
    return url_map
