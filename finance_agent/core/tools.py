"""Tools available to the financial research agent."""

import logging
from contextvars import ContextVar
from typing import Annotated, Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from finance_agent.catalog import DocumentCatalog
from finance_agent.core.calculate import safe_calculate
from finance_agent.metrics import REGISTRY, RequestMetrics, Timer
from finance_agent.rag.ingestor import Ingestor
from finance_agent.rag.retriever import Retriever
from finance_agent.types import ChunkType, PageNumber, SearchQuery

ToolDocId = Annotated[str, Field(min_length=1, max_length=64)]
MAX_CHUNK_CHARS = 900
MAX_PAGE_CHARS = 5000

logger = logging.getLogger(__name__)

_search_cache: ContextVar[dict[str, list[dict]] | None] = ContextVar(
    "search_cache",
    default=None,
)
_request_metrics: ContextVar[RequestMetrics | None] = ContextVar(
    "request_metrics",
    default=None,
)


def begin_tool_context(metrics: RequestMetrics) -> tuple[Any, Any]:
    cache_token = _search_cache.set({})
    metrics_token = _request_metrics.set(metrics)
    return cache_token, metrics_token


def end_tool_context(tokens: tuple[Any, Any]) -> None:
    cache_token, metrics_token = tokens
    _search_cache.reset(cache_token)
    _request_metrics.reset(metrics_token)


def request_metrics() -> RequestMetrics | None:
    return _request_metrics.get()


def _metrics() -> RequestMetrics | None:
    return request_metrics()


def _record_tool(name: str, success: bool, latency_s: float) -> None:
    REGISTRY.record_tool(name, success, latency_s)
    metrics = _metrics()
    if metrics is None:
        return
    metrics.tool_calls[name] += 1
    metrics.tool_latency_s[name] += latency_s
    if not success:
        metrics.tool_errors[name] += 1


class SearchArgs(BaseModel):
    query: SearchQuery = Field(
        description="Natural-language search query over Ulta Beauty filings.",
    )
    doc_ids: list[ToolDocId] | None = Field(
        default=None,
        description=(
            "Optional document ids from list_documents, for example ULTA_2023_Q1."
        ),
    )
    chunk_type: ChunkType | None = Field(
        default=None,
        description=(
            "Leave empty for statement figures. Use table only after an "
            "unfiltered search missed the line item."
        ),
    )


class ReadPagesArgs(BaseModel):
    doc_id: ToolDocId = Field(
        description="Document identifier from the catalog, for example ULTA_2023_Q1.",
    )
    pages: Annotated[list[PageNumber], Field(min_length=1, max_length=3)] = Field(
        description="1-based PDF page numbers taken from search metadata.",
    )


class CalculateArgs(BaseModel):
    expression: Annotated[str, Field(min_length=1, max_length=500)] = Field(
        description=(
            "Arithmetic expression using numbers and operators "
            "+, -, *, /, **, parentheses."
        ),
    )


def _clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _dedup_chunks(chunks: list[dict]) -> list[dict]:
    seen: set[tuple[str, int, str]] = set()
    unique: list[dict] = []
    for chunk in chunks:
        key = (
            str(chunk.get("doc_id")),
            int(chunk.get("page") or 0),
            str(chunk.get("chunk_id") or chunk.get("text", "")[:80]),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique


def build_tools(
    retriever: Retriever,
    ingestor: Ingestor,
    catalog: DocumentCatalog,
    top_k: int = 8,
) -> list:
    """Create the tool list bound to the current retriever and corpus."""

    @tool(args_schema=SearchArgs)
    def search(
        query: str,
        doc_ids: list[str] | None = None,
        chunk_type: str | None = None,
    ) -> list[dict]:
        """Find relevant chunks with document ids and PDF page numbers."""
        cache = _search_cache.get()
        cache_key = f"{query}|{doc_ids}|{chunk_type}|{top_k}"
        if cache is not None and cache_key in cache:
            logger.info("Skipping duplicate search query")
            return cache[cache_key]
        with Timer() as timer:
            try:
                filters: dict[str, Any] = {}
                if doc_ids:
                    resolved = []
                    unknown = []
                    for doc_id in doc_ids:
                        record = catalog.resolve(doc_id)
                        if record is None:
                            unknown.append(doc_id)
                        else:
                            resolved.append(record.doc_id)
                    if unknown and not resolved:
                        _record_tool("search", False, timer.elapsed)
                        return [
                            {
                                "error": (
                                    "Unknown document ids: "
                                    + ", ".join(unknown)
                                    + ". Call list_documents for valid ids."
                                )
                            }
                        ]
                    filters["doc_ids"] = resolved
                if chunk_type:
                    filters["chunk_type"] = chunk_type
                results = retriever.retrieve(
                    query=query,
                    top_k=top_k,
                    filters=filters,
                    metrics=_metrics(),
                )
                results = _dedup_chunks(results)
                for item in results:
                    item["text"] = _clip_text(
                        str(item.get("text") or ""),
                        MAX_CHUNK_CHARS,
                    )
                _record_tool("search", True, timer.elapsed)
            except Exception as exc:
                _record_tool("search", False, timer.elapsed)
                logger.exception("search tool failed")
                return [{"error": str(exc)}]
        if cache is not None:
            cache[cache_key] = results
        return results

    @tool(args_schema=ReadPagesArgs)
    def read_pages(doc_id: str, pages: list[int]) -> list[dict]:
        """Return full page content for a document id and PDF page numbers."""
        with Timer() as timer:
            try:
                record = catalog.resolve(doc_id)
                if record is None:
                    raise KeyError(
                        f"Unknown document id: {doc_id}. "
                        "Call list_documents for valid ids."
                    )
                payload = ingestor.get_pages(record.doc_id, pages)
                for item in payload:
                    item["text"] = _clip_text(
                        str(item.get("text") or ""),
                        MAX_PAGE_CHARS,
                    )
                _record_tool("read_pages", True, timer.elapsed)
                return payload
            except Exception as exc:
                _record_tool("read_pages", False, timer.elapsed)
                logger.exception("read_pages tool failed")
                return [{"error": str(exc), "doc_id": doc_id, "pages": pages}]

    @tool(args_schema=CalculateArgs)
    def calculate(expression: str) -> float:
        """Safely evaluate an arithmetic expression."""
        with Timer() as timer:
            try:
                value = safe_calculate(expression)
                _record_tool("calculate", True, timer.elapsed)
                return value
            except Exception as exc:
                _record_tool("calculate", False, timer.elapsed)
                logger.exception("calculate tool failed")
                return {"error": str(exc)}

    @tool
    def list_documents() -> list[dict]:
        """Return available reports, document ids and reporting periods."""
        with Timer() as timer:
            try:
                payload = catalog.as_tool_payload()
                _record_tool("list_documents", True, timer.elapsed)
                return payload
            except Exception as exc:
                _record_tool("list_documents", False, timer.elapsed)
                logger.exception("list_documents tool failed")
                return [{"error": str(exc)}]

    return [search, read_pages, calculate, list_documents]
