"""
Hybrid retrieval engine.

Three complementary retrieval signals are combined via Reciprocal Rank Fusion:

1. Dense (vector)  — ChromaDB cosine similarity over nomic-embed-text vectors.
2. BM25 (sparse)   — term-frequency / inverse-document-frequency variant
                     (Okapi BM25) that rewards exact keyword matches.
3. TF-IDF (sparse) — sklearn cosine similarity over a TF-IDF matrix; provides
                     a second, independent sparse signal.

Reciprocal Rank Fusion (RRF) with k=60 is used to merge the ranked lists from
each signal into a single final ranking.

Any combination of the three signals can be toggled at query time.
"""
from __future__ import annotations

import logging
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .embedder import OllamaEmbedder
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def _rrf_merge(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """
    Merge multiple ranked result lists with Reciprocal Rank Fusion.

        score(d) = Σ  1 / (k + rank_i(d))
                 i∈lists

    Documents that appear in more lists (and at higher ranks) score higher.
    """
    rrf_scores: dict[str, float] = {}
    best_doc: dict[str, dict] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            cid = doc["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            # Keep the doc dict from whichever list had higher score
            if cid not in best_doc or doc.get("score", 0) > best_doc[cid].get("score", 0):
                best_doc[cid] = doc

    sorted_ids = sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True)
    merged: list[dict] = []
    for cid in sorted_ids:
        entry = dict(best_doc[cid])
        entry["rrf_score"] = rrf_scores[cid]
        merged.append(entry)

    return merged


# ── Tokeniser shared by BM25 and TF-IDF ──────────────────────────────────────

_MARKDOWN_NOISE = re.compile(
    r"```.*?```|`[^`]+`|!\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\([^)]*\)|[#*_>|~\-]",
    re.DOTALL,
)


def _tokenize(text: str) -> list[str]:
    """Lower-case, strip markdown syntax, split on whitespace."""
    clean = _MARKDOWN_NOISE.sub(" ", text)
    return [t for t in clean.lower().split() if len(t) > 1]


# ── Retriever ─────────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Query-time hybrid retrieval over the embedded document corpus.

    Call `refresh_indices()` after adding new documents to the vector store.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: OllamaEmbedder,
    ) -> None:
        self._vs = vector_store
        self._embedder = embedder

        # Sparse index state
        self._all_docs: list[dict] = []
        self._texts: list[str] = []
        self._tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._tfidf: TfidfVectorizer | None = None
        self._tfidf_matrix = None

        self._build_sparse_indices()

    # ── index management ──────────────────────────────────────────────────────

    def _build_sparse_indices(self) -> None:
        if self._vs.count() == 0:
            logger.warning("Vector store is empty; sparse indices not built.")
            return

        logger.info("Building BM25 + TF-IDF indices over %d documents …", self._vs.count())
        self._all_docs = self._vs.get_all_documents()
        self._texts = [d["text"] for d in self._all_docs]
        self._tokens = [_tokenize(t) for t in self._texts]

        self._bm25 = BM25Okapi(self._tokens)

        self._tfidf = TfidfVectorizer(
            max_features=60_000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1, 2),
        )
        self._tfidf_matrix = self._tfidf.fit_transform(self._texts)
        logger.info("Sparse indices ready.")

    def refresh_indices(self) -> None:
        """Rebuild sparse indices from the current vector store contents."""
        self._build_sparse_indices()

    # ── individual search strategies ──────────────────────────────────────────

    def _bm25_search(self, query: str, n: int) -> list[dict]:
        if self._bm25 is None or not self._all_docs:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        top_idx = np.argsort(scores)[::-1][:n]
        return [
            {**self._all_docs[i], "score": float(scores[i]), "retriever": "bm25"}
            for i in top_idx
            if scores[i] > 0
        ]

    def _tfidf_search(self, query: str, n: int) -> list[dict]:
        if self._tfidf is None or self._tfidf_matrix is None:
            return []
        q_vec = self._tfidf.transform([query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        top_idx = np.argsort(sims)[::-1][:n]
        return [
            {**self._all_docs[i], "score": float(sims[i]), "retriever": "tfidf"}
            for i in top_idx
            if sims[i] > 0
        ]

    def _dense_search(self, query: str, n: int) -> list[dict]:
        emb = self._embedder.embed_text(query)
        results = self._vs.query_dense(emb, n_results=n)
        for r in results:
            r["retriever"] = "dense"
        return results

    # ── public retrieve ───────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_bm25: bool = True,
        use_tfidf: bool = True,
        use_dense: bool = True,
    ) -> list[dict]:
        """
        Run configured retrieval strategies and merge with RRF.

        Parameters
        ----------
        query      : natural-language question
        top_k      : number of chunks to return (default: config.TOP_K)
        use_bm25   : include BM25 sparse results
        use_tfidf  : include TF-IDF sparse results
        use_dense  : include dense vector results

        Returns
        -------
        Ranked list of chunk dicts, each with keys:
          chunk_id, text, metadata, score, rrf_score, retriever
        """
        top_k = top_k or config.TOP_K
        fetch_n = top_k * 3  # over-fetch before RRF pruning

        ranked_lists: list[list[dict]] = []

        if use_bm25:
            res = self._bm25_search(query, fetch_n)
            if res:
                ranked_lists.append(res)
                logger.debug("BM25: %d results", len(res))

        if use_tfidf:
            res = self._tfidf_search(query, fetch_n)
            if res:
                ranked_lists.append(res)
                logger.debug("TF-IDF: %d results", len(res))

        if use_dense:
            res = self._dense_search(query, fetch_n)
            if res:
                ranked_lists.append(res)
                logger.debug("Dense: %d results", len(res))

        if not ranked_lists:
            return []

        merged = _rrf_merge(ranked_lists)
        logger.debug("RRF-merged: %d → top %d", len(merged), top_k)
        return merged[:top_k]

    def retrieve_with_sources(
        self,
        query: str,
        top_k: int | None = None,
        **kwargs,
    ) -> tuple[list[dict], list[str]]:
        """
        Convenience wrapper that returns (chunks, source_files).
        """
        chunks = self.retrieve(query, top_k=top_k, **kwargs)
        sources = list(
            dict.fromkeys(
                c.get("metadata", {}).get("source_file", "unknown")
                for c in chunks
            )
        )
        return chunks, sources
