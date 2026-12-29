"""Pydantic schemas for parsed pages, chunks and retrieval hits."""

from typing import Annotated

from pydantic import BaseModel, Field

from finance_agent.types import ChunkType, DocId, NonEmptyStr, PageNumber


class PageContent(BaseModel):
    """Full text and tables extracted from a single PDF page."""

    doc_id: DocId
    page: PageNumber
    text: str
    tables: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """Indexed retrieval unit tied to a document and PDF page."""

    chunk_id: NonEmptyStr
    doc_id: DocId
    pages: Annotated[list[PageNumber], Field(min_length=1)]
    text: NonEmptyStr
    chunk_type: ChunkType


class RetrievedChunk(BaseModel):
    """Ranked retrieval hit returned to the agent and evaluators."""

    chunk_id: NonEmptyStr
    doc_id: DocId
    pages: Annotated[list[PageNumber], Field(min_length=1)]
    page: PageNumber
    text: NonEmptyStr
    chunk_type: ChunkType
    score: float
    title: str = ""
    period: str = ""

    def as_dict(self) -> dict:
        return self.model_dump()
