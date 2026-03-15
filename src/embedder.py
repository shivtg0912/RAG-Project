"""
Ollama-based text embedder with:
- Automatic GPU vs CPU detection
- Checkpoint system for pause/resume
- Batch processing with progress bar
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import ollama
from tqdm import tqdm

from . import config
from .chunker import Chunk

logger = logging.getLogger(__name__)


# ── GPU detection ─────────────────────────────────────────────────────────────

def _detect_gpu() -> bool:
    """
    Return True if a GPU usable by Ollama is present.

    Checks for NVIDIA (nvidia-smi) and AMD ROCm (rocm-smi) in PATH.
    Ollama itself handles Metal on macOS automatically; we only need to detect
    NVIDIA/AMD to decide whether to pass num_gpu=-1 or num_gpu=0.
    """
    for tool in ("nvidia-smi", "rocm-smi"):
        if shutil.which(tool):
            try:
                result = subprocess.run(
                    [tool],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    gpu_line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else tool
                    logger.info("GPU detected via %s: %s", tool, gpu_line[:80])
                    return True
            except Exception:  # noqa: BLE001
                pass
    return False


GPU_AVAILABLE: bool = _detect_gpu()


def _ollama_options() -> dict:
    """Return Ollama request options tuned for available hardware."""
    if GPU_AVAILABLE:
        logger.info("Using GPU for Ollama (num_gpu=-1)")
        return {"num_gpu": -1}   # -1 = all layers on GPU
    logger.info("No GPU found — Ollama will use CPU (num_gpu=0)")
    return {"num_gpu": 0}


# ── Checkpoint ────────────────────────────────────────────────────────────────

class EmbeddingCheckpoint:
    """
    Persists embedding progress to disk so that a long embedding run can be
    interrupted and resumed without re-embedding already-processed chunks.

    Layout on disk
    --------------
    checkpoints/<name>_chunks.json     — chunk metadata (dict keyed by chunk_id)
    checkpoints/<name>_embeddings.json — {chunk_id: [float, ...]}
    """

    def __init__(self, name: str) -> None:
        ckpt_dir = config.CHECKPOINTS_DIR
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = ckpt_dir / f"{name}_chunks.json"
        self._emb_path = ckpt_dir / f"{name}_embeddings.json"

        self._meta: dict[str, dict] = {}
        self._embeddings: dict[str, list[float]] = {}

        self._load()

    # ── persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._emb_path.exists():
            try:
                self._embeddings = json.loads(self._emb_path.read_text(encoding="utf-8"))
                logger.info("Checkpoint loaded: %d embeddings already computed", len(self._embeddings))
            except (json.JSONDecodeError, OSError):
                logger.warning("Could not load embedding checkpoint — starting fresh")

        if self._meta_path.exists():
            try:
                self._meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

    def save(self) -> None:
        """Flush current state to disk using streamed JSON writes."""
        with open(self._emb_path, "w", encoding="utf-8") as f:
            json.dump(self._embeddings, f)
            
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self._meta, f)

    # ── query/mutate ──────────────────────────────────────────────────────────

    def has(self, chunk_id: str) -> bool:
        return chunk_id in self._embeddings

    def add(self, chunk: Chunk, embedding: list[float]) -> None:
        self._embeddings[chunk.chunk_id] = embedding
        self._meta[chunk.chunk_id] = chunk.to_dict()

    def get_all(self) -> list[tuple[dict, list[float]]]:
        """Return list of (metadata_dict, embedding_vector) for every stored chunk."""
        return [
            (self._meta[cid], emb)
            for cid, emb in self._embeddings.items()
            if cid in self._meta
        ]

    @property
    def total(self) -> int:
        return len(self._embeddings)


# ── Embedder ──────────────────────────────────────────────────────────────────

# nomic-embed-text has an 8192-token context window.  Dense code can produce
# as few as 1–2 chars per token, so we use a conservative 6 000-char ceiling
# (≈ 1 500–3 000 tokens for typical mixed content) with a retry-halving loop
# inside embed_text as a final safety net.
_MAX_EMBED_CHARS: int = 6_000


class OllamaEmbedder:
    """
    Wraps the Ollama embedding API.

    Handles model availability checks, GPU/CPU routing, and exposes both a
    single-text and batch-with-checkpoint interface.
    """

    def __init__(self, model: str | None = None) -> None:
        self.model = model or config.EMBEDDING_MODEL
        self._client = ollama.Client(host=config.OLLAMA_HOST)
        self._options = _ollama_options()
        self._ensure_model()

    # ── model management ──────────────────────────────────────────────────────

    def _ensure_model(self) -> None:
        """Pull the embedding model if it is not yet available locally."""
        try:
            resp = self._client.list()
            available = [m.model for m in resp.models]
            base = self.model.split(":")[0]
            if not any(base in m for m in available):
                logger.warning("Model '%s' not found locally — pulling …", self.model)
                self._client.pull(self.model)
                logger.info("Model '%s' ready.", self.model)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not verify / pull model '%s': %s", self.model, exc)

    # ── low-level embedding ───────────────────────────────────────────────────

    def _call_api(self, text: str) -> list[float]:
        """Single raw API call — tries new embed() then falls back to embeddings()."""
        try:
            resp = self._client.embed(
                model=self.model,
                input=text,
                options=self._options,
            )
            return resp.embeddings[0]
        except AttributeError:
            pass
        except Exception as exc:  # noqa: BLE001
            if "context length" in str(exc).lower():
                raise
            logger.debug("embed() call failed (%s), trying embeddings()", exc)

        resp = self._client.embeddings(
            model=self.model,
            prompt=text,
            options=self._options,
        )
        return resp.embedding

    def embed_text(self, text: str) -> list[float]:
        """
        Return the embedding vector for a single text string.

        Text is proactively truncated to _MAX_EMBED_CHARS.  If the model still
        returns a context-length error (can happen with token-dense code), the
        text is halved and retried until it succeeds or falls below 256 chars.
        """
        if len(text) > _MAX_EMBED_CHARS:
            logger.warning(
                "Chunk too large (%d chars) — truncating to %d for embedding",
                len(text), _MAX_EMBED_CHARS,
            )
            text = text[:_MAX_EMBED_CHARS]

        max_chars = len(text)
        while max_chars > 0:
            try:
                return self._call_api(text[:max_chars])
            except Exception as exc:  # noqa: BLE001
                if "context length" in str(exc).lower():
                    if max_chars <= 16:
                        break
                    max_chars //= 2
                    logger.warning(
                        "Context length exceeded — halving to %d chars and retrying",
                        max_chars,
                    )
                else:
                    raise
        raise RuntimeError(f"Could not embed text even after halving to {max_chars} chars")

    def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        """
        Embed a list of texts, returning None for any that fail.

        Ollama does not natively batch-embed, so we call the API once per text
        (Ollama's server-side batching and GPU utilisation happen implicitly).
        """
        results: list[list[float] | None] = []
        for text in texts:
            try:
                results.append(self.embed_text(text))
            except Exception as exc:  # noqa: BLE001
                logger.error("Embedding failed for text snippet: %s", exc)
                results.append(None)
        return results

    # ── high-level: embed all chunks with checkpointing ───────────────────────

    def embed_chunks(
        self,
        chunks: list[Chunk],
        checkpoint_name: str | None = None,
        batch_size: int | None = None,
        save_every: int = 50,
    ) -> EmbeddingCheckpoint:
        """
        Embed every chunk in *chunks*, skipping any already stored in the
        checkpoint.  Saves progress to disk every *save_every* new embeddings
        so the run can be safely interrupted.

        Parameters
        ----------
        chunks          : chunks to embed
        checkpoint_name : name prefix for checkpoint files (default: VECTOR_STORE_NAME)
        batch_size      : how many chunks to process per loop iteration
        save_every      : flush checkpoint to disk after this many new embeddings

        Returns
        -------
        Populated EmbeddingCheckpoint ready to be loaded into the vector store.
        """
        checkpoint_name = checkpoint_name or config.VECTOR_STORE_NAME
        batch_size = batch_size or config.EMBEDDING_BATCH_SIZE
        checkpoint = EmbeddingCheckpoint(checkpoint_name)

        pending = [c for c in chunks if not checkpoint.has(c.chunk_id)]
        already_done = len(chunks) - len(pending)

        if already_done:
            logger.info("Skipping %d already-embedded chunks (checkpoint)", already_done)

        if not pending:
            logger.info("All %d chunks are already embedded.", len(chunks))
            return checkpoint

        logger.info(
            "Embedding %d chunks with model '%s' on %s …",
            len(pending), self.model, "GPU" if GPU_AVAILABLE else "CPU",
        )

        new_count = 0

        with tqdm(total=len(pending), desc="Embedding", unit="chunk") as bar:
            for i in range(0, len(pending), batch_size):
                batch = pending[i: i + batch_size]
                texts = [c.text for c in batch]

                try:
                    embeddings = self.embed_batch(texts)
                except KeyboardInterrupt:
                    logger.info("Interrupted — saving checkpoint …")
                    checkpoint.save()
                    raise

                for chunk, emb in zip(batch, embeddings):
                    if emb is not None:
                        checkpoint.add(chunk, emb)
                        new_count += 1

                bar.update(len(batch))

                # Periodic checkpoint save
                if new_count > 0 and new_count % save_every < batch_size:
                    checkpoint.save()
                    logger.debug("Checkpoint saved (%d total)", checkpoint.total)

        checkpoint.save()
        logger.info(
            "Embedding complete — new: %d, total: %d",
            new_count, checkpoint.total,
        )
        return checkpoint
