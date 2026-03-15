"""
Markdown-aware document chunker.

Strategy
--------
1. Split each file into *sections* by header level (H1 → H2 → H3 …).
2. Within each section, locate *protected blocks* — fenced code blocks and
   pipe-tables — which must not be split mid-way.
3. Plain text between protected blocks is split by a sliding word window
   with configurable overlap.
4. Every chunk carries the full ancestor header path as context so that
   embedding captures the section hierarchy.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from . import config

logger = logging.getLogger(__name__)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    source_file: str
    chunk_id: str
    header_path: list[str] = field(default_factory=list)
    chunk_index: int = 0
    chunk_type: str = "text"  # "text" | "code" | "table"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source_file": self.source_file,
            "chunk_id": self.chunk_id,
            "header_path": " > ".join(self.header_path),
            "chunk_index": self.chunk_index,
            "chunk_type": self.chunk_type,
        }


# ── Regex patterns ────────────────────────────────────────────────────────────

# Fenced code block: ``` ... ``` (handles optional language tag)
_CODE_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*```[^\n]*\n.*?^[ \t]*```[ \t]*$",
    re.DOTALL | re.MULTILINE,
)

# Pipe-table: one or more consecutive lines starting/ending with |
_TABLE_BLOCK_RE = re.compile(
    r"(?m)(?:^\|[^\n]+\|\s*\n)+",
    re.MULTILINE,
)

# Markdown ATX headers
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _chunk_id(source: str, index: int, text: str) -> str:
    payload = f"{source}::{index}::{text[:128]}"
    return hashlib.md5(payload.encode()).hexdigest()


def _word_windows(text: str, size: int, overlap: int) -> list[str]:
    """Split *text* into overlapping word-count windows."""
    words = text.split()
    if len(words) <= size:
        return [text] if text.strip() else []
    out: list[str] = []
    step = max(1, size - overlap)
    start = 0
    while start < len(words):
        window = words[start: start + size]
        out.append(" ".join(window))
        start += step
    return out


def _prepend_context(header_path: list[str], text: str) -> str:
    """Prefix chunk text with breadcrumb header context."""
    if not header_path:
        return text
    breadcrumb = " > ".join(header_path)
    return f"{breadcrumb}\n\n{text}"


# ── Section splitter ──────────────────────────────────────────────────────────

def _split_sections(text: str) -> list[tuple[list[str], str]]:
    """
    Split markdown text into (header_path, body) pairs.

    header_path is the ancestor chain up to and including the current header.
    """
    headers: list[tuple[int, int, int, str]] = []  # (match_start, match_end, level, title)
    for m in _HEADER_RE.finditer(text):
        level = len(m.group(1))
        title = m.group(2).strip()
        headers.append((m.start(), m.end(), level, title))

    if not headers:
        return [([], text)]

    sections: list[tuple[list[str], str]] = []
    stack: list[str] = []  # current ancestor titles

    # Any text before the first header
    preamble = text[: headers[0][0]].strip()
    if preamble:
        sections.append(([], preamble))

    for i, (start, end, level, title) in enumerate(headers):
        # Trim stack to parent levels
        stack = stack[: level - 1]
        stack.append(title)

        next_start = headers[i + 1][0] if i + 1 < len(headers) else len(text)
        body = text[end:next_start].strip()
        if body:
            sections.append((list(stack), body))

    return sections


# ── Protected-block detector ──────────────────────────────────────────────────

def _find_protected(text: str) -> list[tuple[int, int, str]]:
    """
    Return sorted list of (start, end, block_type) for code/table blocks.
    Table detection skips ranges already claimed by code blocks.
    """
    blocks: list[tuple[int, int, str]] = []

    for m in _CODE_BLOCK_RE.finditer(text):
        blocks.append((m.start(), m.end(), "code"))

    code_ranges = [(s, e) for s, e, _ in blocks]

    for m in _TABLE_BLOCK_RE.finditer(text):
        in_code = any(s <= m.start() < e for s, e in code_ranges)
        if not in_code:
            blocks.append((m.start(), m.end(), "table"))

    blocks.sort(key=lambda x: x[0])
    return blocks


# ── Section → chunks ──────────────────────────────────────────────────────────

def _chunks_for_section(
    header_path: list[str],
    body: str,
    source: str,
    start_index: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = start_index
    protected = _find_protected(body)

    def _emit(text: str, ctype: str) -> None:
        nonlocal idx
        text = text.strip()
        if not text or len(text) < 20:
            return
        cid = _chunk_id(source, idx, text)
        chunks.append(
            Chunk(
                text=text,
                source_file=source,
                chunk_id=cid,
                header_path=header_path,
                chunk_index=idx,
                chunk_type=ctype,
            )
        )
        idx += 1

    if not protected:
        for window in _word_windows(body, chunk_size, chunk_overlap):
            _emit(_prepend_context(header_path, window), "text")
        return chunks

    pos = 0
    for blk_start, blk_end, blk_type in protected:
        # Plain text before this block
        before = body[pos:blk_start].strip()
        if before:
            for window in _word_windows(before, chunk_size, chunk_overlap):
                _emit(_prepend_context(header_path, window), "text")

        # Protected block
        block_text = body[blk_start:blk_end].strip()
        full_block = _prepend_context(header_path, block_text)
        word_count = len(full_block.split())

        if word_count <= chunk_size * 2:
            _emit(full_block, blk_type)
        else:
            # Large block: split by lines with line-level overlap
            lines = block_text.splitlines()
            window_lines: list[str] = []
            for line in lines:
                window_lines.append(line)
                if len(" ".join(window_lines).split()) >= chunk_size:
                    sub = _prepend_context(header_path, "\n".join(window_lines))
                    _emit(sub, blk_type)
                    window_lines = window_lines[-5:]  # 5-line overlap
            if window_lines:
                sub = _prepend_context(header_path, "\n".join(window_lines))
                _emit(sub, blk_type)

        pos = blk_end

    # Remaining text after last block
    after = body[pos:].strip()
    if after:
        for window in _word_windows(after, chunk_size, chunk_overlap):
            _emit(_prepend_context(header_path, window), "text")

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

class MarkdownChunker:
    """
    Chunks markdown files into semantically meaningful, overlapping windows
    while keeping code fences and pipe-tables intact.

    Parameters
    ----------
    chunk_size : int
        Target word count per chunk.
    chunk_overlap : int
        Number of words to share between consecutive text chunks.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    def chunk_text(self, text: str, source_file: str = "<string>") -> list[Chunk]:
        """Chunk raw markdown text."""
        sections = _split_sections(text)
        all_chunks: list[Chunk] = []
        global_idx = 0
        for header_path, body in sections:
            section_chunks = _chunks_for_section(
                header_path, body, source_file, global_idx,
                self.chunk_size, self.chunk_overlap,
            )
            all_chunks.extend(section_chunks)
            global_idx += len(section_chunks)
        return all_chunks

    def chunk_file(self, filepath: str | Path) -> list[Chunk]:
        """Chunk a single markdown file."""
        filepath = Path(filepath)
        try:
            text = filepath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.error("Cannot read %s: %s", filepath, exc)
            return []
        if not text.strip():
            return []
        return self.chunk_text(text, str(filepath))

    def chunk_directory(self, docs_dir: str | Path | None = None) -> list[Chunk]:
        """
        Chunk all *.md files found (recursively) in *docs_dir*.

        Hidden files (names starting with '.') are skipped.
        """
        docs_path = Path(docs_dir) if docs_dir else config.DOCS_DIR
        md_files = sorted(docs_path.rglob("*.md"))

        all_chunks: list[Chunk] = []
        for filepath in md_files:
            if filepath.name.startswith("."):
                continue
            chunks = self.chunk_file(filepath)
            all_chunks.extend(chunks)
            logger.debug("%-50s → %d chunks", filepath.name, len(chunks))

        logger.info(
            "Chunking complete: %d files → %d chunks  (size=%d, overlap=%d)",
            sum(1 for f in md_files if not f.name.startswith(".")),
            len(all_chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks
