"""Hybrid BM25 + dense index with optional persistence."""

import json
import logging
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from finance_agent.rag.schemas import Chunk

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    return [token for token in text.lower().split() if token]


class HybridStore:
    """Keep chunks, dense vectors and a BM25 index in memory."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match")
        self.chunks = chunks
        matrix = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = matrix / norms
        self.bm25 = BM25Okapi([_tokenize(chunk.text) for chunk in chunks])
        self.save()

    def dense_scores(self, query_vector: list[float]) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("Index is empty")
        query = np.asarray(query_vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm == 0:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return self.embeddings @ (query / norm)

    def bm25_scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            raise RuntimeError("Index is empty")
        return np.asarray(self.bm25.get_scores(_tokenize(query)), dtype=np.float32)

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in self.chunks]
        (self.index_dir / "chunks.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )
        if self.embeddings is not None:
            np.save(self.index_dir / "embeddings.npy", self.embeddings)
        logger.info("Saved index with %s chunks", len(self.chunks))

    def load(self) -> bool:
        chunks_path = self.index_dir / "chunks.json"
        embeddings_path = self.index_dir / "embeddings.npy"
        if not chunks_path.exists() or not embeddings_path.exists():
            return False
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk.model_validate(item) for item in payload]
        self.embeddings = np.load(embeddings_path)
        self.bm25 = BM25Okapi([_tokenize(chunk.text) for chunk in self.chunks])
        return True
