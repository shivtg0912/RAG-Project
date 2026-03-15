"""
RAG Pipeline — ties retrieval and generation together.

Flow
----
1. Query → HybridRetriever (BM25 + TF-IDF + Dense, merged via RRF)
2. Retrieved chunks → context window builder
3. Context + query → Ollama LLM  (streaming or batch)
4. Response returned / streamed to caller
"""
from __future__ import annotations

import logging

import ollama
from rich.console import Console

from . import config
from .embedder import OllamaEmbedder, _ollama_options
from .retriever import HybridRetriever

logger = logging.getLogger(__name__)
console = Console()

_SYSTEM_PROMPT = """\
You are a precise technical assistant for the Android Open Source Project (AOSP).

Rules:
- Answer only from the provided context.
- If the context is insufficient, say so explicitly — do not hallucinate.
- Use markdown: code blocks, bullet lists, and headers where they aid clarity.
- When citing a step or command include the exact text from the source.
- Keep answers focused and concise; avoid unnecessary prose.
"""

_MAX_CONTEXT_WORDS = 3_800  # stay well within typical 4 k-token context windows


# ── Context builder ───────────────────────────────────────────────────────────

def _build_context(chunks: list[dict]) -> str:
    """
    Assemble retrieved chunks into a single context string.

    Each chunk is prefixed with a source label and separated by a horizontal
    rule.  Truncation ensures we stay within the LLM's context window.
    """
    parts: list[str] = []
    total_words = 0

    for chunk in chunks:
        meta = chunk.get("metadata", {})
        source = meta.get("source_file", "unknown").split("/")[-1].replace(".md", "")
        breadcrumb = meta.get("header_path", "")

        label = f"[Source: {source}"
        if breadcrumb:
            label += f"  |  {breadcrumb}"
        label += "]"

        text: str = chunk.get("text", "")
        words = text.split()

        if total_words + len(words) > _MAX_CONTEXT_WORDS:
            remaining = _MAX_CONTEXT_WORDS - total_words
            if remaining <= 0:
                break
            text = " ".join(words[:remaining])

        parts.append(f"{label}\n{text}")
        total_words += len(words)

        if total_words >= _MAX_CONTEXT_WORDS:
            break

    return "\n\n---\n\n".join(parts)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG query pipeline.

    Parameters
    ----------
    retriever : HybridRetriever
    embedder  : OllamaEmbedder  (used for query embedding inside retriever)
    llm_model : Ollama model tag for generation (default: config.LLM_MODEL)
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        embedder: OllamaEmbedder,
        llm_model: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.embedder = embedder
        self.llm_model = llm_model or config.LLM_MODEL
        self._client = ollama.Client(host=config.OLLAMA_HOST)
        self._options = _ollama_options()
        self._ensure_llm()

    def _ensure_llm(self) -> None:
        try:
            resp = self._client.list()
            available = [m.model for m in resp.models]
            base = self.llm_model.split(":")[0]
            if not any(base in m for m in available):
                logger.warning("LLM '%s' not found locally — pulling …", self.llm_model)
                self._client.pull(self.llm_model)
                logger.info("LLM '%s' ready.", self.llm_model)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not verify / pull LLM '%s': %s", self.llm_model, exc)

    # ── internal generation ───────────────────────────────────────────────────

    def _messages(self, question: str, context: str) -> list[dict]:
        user_content = (
            f"Context from Android AOSP documentation:\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Answer based on the context above.  "
            f"If the context doesn't contain the answer, say so."
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def _generate(self, messages: list[dict]) -> str:
        resp = self._client.chat(
            model=self.llm_model,
            messages=messages,
            options=self._options,
        )
        return resp.message.content

    def _stream(self, messages: list[dict]) -> str:
        """Stream tokens to the console, return full response."""
        full = ""
        console.print("\n[bold green]Assistant[/bold green]")
        for chunk in self._client.chat(
            model=self.llm_model,
            messages=messages,
            options=self._options,
            stream=True,
        ):
            token = chunk.message.content or ""
            print(token, end="", flush=True)
            full += token
        print("\n")
        return full

    # ── public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int | None = None,
        stream: bool = True,
        use_bm25: bool = True,
        use_tfidf: bool = True,
        use_dense: bool = True,
        show_sources: bool = True,
    ) -> str:
        """
        Run a full RAG query.

        Parameters
        ----------
        question    : natural-language question
        top_k       : number of chunks to retrieve
        stream      : stream response tokens to stdout as they arrive
        use_bm25    : enable BM25 sparse retrieval
        use_tfidf   : enable TF-IDF sparse retrieval
        use_dense   : enable dense vector retrieval
        show_sources: print source file names before generation

        Returns
        -------
        Generated answer string.
        """
        logger.info("Query: %s", question)

        # ── Retrieve ──────────────────────────────────────────────────────────
        chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            use_bm25=use_bm25,
            use_tfidf=use_tfidf,
            use_dense=use_dense,
        )

        if not chunks:
            msg = (
                "No relevant documents found in the vector store.  "
                "Have you run `embed.py` yet?"
            )
            console.print(f"[yellow]{msg}[/yellow]")
            return msg

        if show_sources:
            sources = list(
                dict.fromkeys(
                    c.get("metadata", {}).get("source_file", "?").split("/")[-1]
                    for c in chunks
                )
            )
            console.print(
                f"[dim]Retrieved {len(chunks)} chunks from: "
                + ", ".join(sources[:5])
                + ("[dim] …" if len(sources) > 5 else "")
                + "[/dim]"
            )

        # ── Build context & generate ──────────────────────────────────────────
        context = _build_context(chunks)
        messages = self._messages(question, context)

        if stream:
            return self._stream(messages)
        return self._generate(messages)
