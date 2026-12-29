"""Local dense embeddings via FastEmbed."""

import logging
from typing import Annotated

from pydantic import Field

from finance_agent.metrics import REGISTRY, Timer

logger = logging.getLogger(__name__)

BatchSize = Annotated[int, Field(ge=1, le=256)]


class Embedder:
    """Encode queries and documents with a local ONNX embedding model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            logger.info("Loading embedding model %s", self.model_name)
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def encode_query(self, query: str) -> list[float]:
        """Convert a search query into an embedding vector."""
        with Timer() as timer:
            model = self._ensure_model()
            vector = next(model.query_embed(query))
        REGISTRY.record_operation("embedding_query", timer.elapsed)
        return vector.tolist()

    def encode_documents(
        self,
        texts: list[str],
        batch_size: BatchSize = 32,
    ) -> list[list[float]]:
        """Convert chunk texts into embeddings in the original order."""
        if not texts:
            return []
        with Timer() as timer:
            model = self._ensure_model()
            vectors = list(model.embed(texts, batch_size=batch_size))
        REGISTRY.record_operation("embedding_documents", timer.elapsed)
        return [vector.tolist() for vector in vectors]
