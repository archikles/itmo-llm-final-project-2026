"""Hybrid retrieval with reciprocal rank fusion and optional reranking."""

import logging
from typing import Any

import numpy as np

from finance_agent.catalog import DocumentCatalog
from finance_agent.metrics import REGISTRY, RequestMetrics, Timer
from finance_agent.rag.embedder import Embedder
from finance_agent.rag.schemas import RetrievedChunk
from finance_agent.rag.store import HybridStore

logger = logging.getLogger(__name__)


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class Retriever:
    """Search relevant chunks in the prepared hybrid index."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: HybridStore,
        catalog: DocumentCatalog,
        candidates: int = 24,
        reranker_model: str = "",
        mode: str = "hybrid_rerank",
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.catalog = catalog
        self.candidates = candidates
        self.reranker_model = reranker_model
        self.mode = mode
        self._reranker = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
        metrics: RequestMetrics | None = None,
    ) -> list[dict]:
        """Return up to top_k chunks ordered by decreasing relevance."""
        with Timer() as timer:
            hits = self._retrieve(query, top_k=top_k, filters=filters or {})
        REGISTRY.record_operation("retrieval", timer.elapsed)
        if metrics is not None:
            metrics.retrieval_latency_s += timer.elapsed
        return [hit.as_dict() for hit in hits]

    def _retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any],
    ) -> list[RetrievedChunk]:
        if self.vector_store.size == 0:
            return []
        candidate_ids = self._candidate_indices(filters)
        if not candidate_ids:
            return []

        rankings: list[list[int]] = []
        if self.mode in {"dense", "hybrid", "hybrid_rerank"}:
            query_vector = self.embedder.encode_query(query)
            dense = self.vector_store.dense_scores(query_vector)
            rankings.append(self._rank(dense, candidate_ids))
        if self.mode in {"bm25", "hybrid", "hybrid_rerank"}:
            sparse = self.vector_store.bm25_scores(query)
            rankings.append(self._rank(sparse, candidate_ids))
        if not rankings:
            dense = self.vector_store.dense_scores(
                self.embedder.encode_query(query)
            )
            rankings.append(self._rank(dense, candidate_ids))

        fused = self._fuse(rankings)
        selected = fused[: max(self.candidates, top_k)]
        chunks = [self.vector_store.chunks[index] for index, _ in selected]
        scores = [score for _, score in selected]

        if self.mode == "hybrid_rerank" and self.reranker_model and chunks:
            chunks, scores = self._rerank(query, chunks, scores)

        results: list[RetrievedChunk] = []
        for chunk, score in zip(chunks[:top_k], scores[:top_k], strict=True):
            record = self.catalog.get(chunk.doc_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    pages=chunk.pages,
                    page=chunk.pages[0],
                    text=chunk.text,
                    chunk_type=chunk.chunk_type,
                    score=float(max(score, 0.0)),
                    title=record.title,
                    period=record.period_label,
                )
            )
        return results

    def _candidate_indices(self, filters: dict[str, Any]) -> list[int]:
        doc_ids = set(filters.get("doc_ids") or [])
        chunk_type = filters.get("chunk_type")
        indices: list[int] = []
        for index, chunk in enumerate(self.vector_store.chunks):
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            if chunk_type and chunk.chunk_type != chunk_type:
                continue
            indices.append(index)
        return indices

    def _rank(self, scores: np.ndarray, candidate_ids: list[int]) -> list[int]:
        ordered = sorted(
            candidate_ids,
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        return ordered[: self.candidates]

    def _fuse(self, rankings: list[list[int]]) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking, start=1):
                fused[index] = fused.get(index, 0.0) + _rrf_score(rank)
        return sorted(fused.items(), key=lambda item: item[1], reverse=True)

    def _rerank(self, query: str, chunks: list, scores: list[float]):
        try:
            reranker = self._ensure_reranker()
            documents = [chunk.text for chunk in chunks]
            rerank_scores = list(reranker.rerank(query, documents))
            paired = sorted(
                zip(chunks, rerank_scores, strict=True),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            return [item[0] for item in paired], [float(item[1]) for item in paired]
        except Exception:
            logger.exception("Reranker failed, falling back to fusion scores")
            return chunks, scores

    def _ensure_reranker(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            logger.info("Loading reranker %s", self.reranker_model)
            self._reranker = TextCrossEncoder(model_name=self.reranker_model)
        return self._reranker
