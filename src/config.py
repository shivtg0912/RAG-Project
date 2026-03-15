"""
Configuration loader — reads from .env (or environment variables).
All other modules import from here to get settings.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (parent of src/)
_root = Path(__file__).parent.parent
load_dotenv(_root / ".env")

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# ── Models ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3.2")

# ── Paths ─────────────────────────────────────────────────────────────────────
DOCS_DIR: Path = Path(os.getenv("DOCS_DIR", str(_root / "data")))
VECTOR_STORE_DIR: Path = Path(os.getenv("VECTOR_STORE_DIR", str(_root / "vector_store")))
VECTOR_STORE_NAME: str = os.getenv("VECTOR_STORE_NAME", "android_docs")
CHECKPOINTS_DIR: Path = Path(os.getenv("CHECKPOINTS_DIR", str(_root / "checkpoints")))

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "40"))

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

# ── Scraper ───────────────────────────────────────────────────────────────────
VALID_DOMAIN: str = os.getenv("VALID_DOMAIN", "source.android.com")
START_URL: str = os.getenv("START_URL", "https://source.android.com/docs/setup/build/building")
BLOCKED_URLS: list[str] = [
    u.strip() for u in os.getenv("BLOCKED_URLS", "").split(",") if u.strip()
]
MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))
SCRAPER_DELAY: float = float(os.getenv("SCRAPER_DELAY", "0.3"))
REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", "30"))

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "10"))
BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.4"))
DENSE_WEIGHT: float = float(os.getenv("DENSE_WEIGHT", "0.6"))

# ── Ensure directories exist ──────────────────────────────────────────────────
for _d in (DOCS_DIR, VECTOR_STORE_DIR, CHECKPOINTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
