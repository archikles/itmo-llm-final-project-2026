"""HTTP request and response schemas."""

from typing import Annotated

from pydantic import BaseModel, Field

from finance_agent.types import (
    DocId,
    NonEmptyStr,
    PageNumber,
    RequestStatus,
    ThreadId,
    UserId,
)


class SourceItem(BaseModel):
    """Cited filing page returned with an assistant answer."""

    doc_id: DocId
    title: NonEmptyStr
    period: str = ""
    page: PageNumber
    url: str


class ChatRequest(BaseModel):
    """User message and dialogue identifier."""

    message: Annotated[str, Field(min_length=1, max_length=8000)]
    thread_id: ThreadId
    user_id: UserId = "default"


class ChatResponse(BaseModel):
    """Assistant answer, status and supporting sources."""

    thread_id: ThreadId
    answer: str
    status: RequestStatus
    sources: list[SourceItem] = Field(default_factory=list)
    error: str | None = None


class DocumentItem(BaseModel):
    """Catalog entry exposed by GET /documents."""

    doc_id: DocId
    title: NonEmptyStr
    fiscal_year: Annotated[int, Field(ge=2000, le=2100)]
    quarter: Annotated[int, Field(ge=1, le=4)]
    page_count: PageNumber
    period: str
    url: str


class HealthResponse(BaseModel):
    """Service readiness payload."""

    status: str
    documents: Annotated[int, Field(ge=0)]
    chunks: Annotated[int, Field(ge=0)]
