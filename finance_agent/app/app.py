"""FastAPI application for the financial research agent."""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from finance_agent.app.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentItem,
    HealthResponse,
    SourceItem,
)
from finance_agent.config import get_settings
from finance_agent.logging_setup import bind_log_context, reset_log_context
from finance_agent.metrics import REGISTRY, RequestMetrics, Timer
from finance_agent.runtime import get_runtime, init_runtime

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
_SEMAPHORE: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    async with AsyncSqliteSaver.from_conn_string(
        str(settings.checkpoint_path)
    ) as checkpointer:
        await checkpointer.setup()
        runtime = init_runtime(settings, checkpointer=checkpointer)
        global _SEMAPHORE
        _SEMAPHORE = asyncio.Semaphore(runtime.settings.max_concurrent_requests)
        app.state.runtime = runtime
        yield


app = FastAPI(title="Financial Research Agent", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    x_user_id: str | None = Header(default=None),
) -> ChatResponse:
    """Process a user message in the dialogue identified by thread_id."""
    runtime = get_runtime()
    user_id = payload.user_id or x_user_id or "default"
    request_id = str(uuid.uuid4())
    tokens = bind_log_context(request_id, payload.thread_id, user_id)
    metrics = RequestMetrics()
    semaphore = _SEMAPHORE or asyncio.Semaphore(1)
    logger.info("Chat request started")
    try:
        async with semaphore:
            with Timer() as timer:
                try:
                    state = await runtime.graph.ainvoke(
                        payload.message,
                        payload.thread_id,
                        user_id=user_id,
                        metrics=metrics,
                    )
                    REGISTRY.record_request(True, timer.elapsed)
                except Exception:
                    REGISTRY.record_request(False, timer.elapsed)
                    logger.exception("Chat request failed")
                    return ChatResponse(
                        thread_id=payload.thread_id,
                        answer=(
                            "Ассистент не смог выполнить запрос. "
                            "Попробуйте ещё раз."
                        ),
                        status="error",
                        sources=[],
                        error="Запрос к языковой модели не выполнен.",
                    )
        sources = [
            SourceItem.model_validate(item)
            for item in state.get("sources") or []
        ]
        logger.info(
            "Chat request finished status=%s latency=%.2fs tokens=%s",
            state.get("status"),
            metrics.end_to_end_latency_s,
            metrics.total_tokens,
        )
        return ChatResponse(
            thread_id=payload.thread_id,
            answer=state.get("answer") or "",
            status=state.get("status") or "ok",
            sources=sources,
        )
    finally:
        reset_log_context(tokens)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Check whether the application is ready to serve requests."""
    runtime = get_runtime()
    return HealthResponse(
        status="ok",
        documents=len(runtime.catalog.list_documents()),
        chunks=runtime.store.size,
    )


@app.get("/documents", response_model=list[DocumentItem])
async def list_documents() -> list[DocumentItem]:
    """Return the catalog of available reports."""
    runtime = get_runtime()
    items: list[DocumentItem] = []
    for record in runtime.catalog.list_documents():
        items.append(
            DocumentItem(
                doc_id=record.doc_id,
                title=record.title,
                fiscal_year=record.fiscal_year,
                quarter=record.quarter,
                page_count=record.page_count,
                period=record.period_label,
                url=f"/documents/{record.doc_id}/pdf",
            )
        )
    return items


@app.get("/documents/{doc_id}/pdf")
async def get_document_pdf(doc_id: str) -> FileResponse:
    """Return a registered PDF for in-browser viewing."""
    runtime = get_runtime()
    try:
        path = runtime.catalog.pdf_path(doc_id)
        runtime.catalog.get(doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown document") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="PDF file is missing")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@app.get("/metrics")
async def metrics() -> dict:
    """Return basic in-process monitoring counters."""
    return REGISTRY.snapshot()
