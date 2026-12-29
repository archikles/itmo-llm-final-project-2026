"""Process-wide wiring of catalog, RAG, tools and the agent graph."""

import logging
import sqlite3
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from finance_agent.catalog import DocumentCatalog
from finance_agent.config import Settings, get_settings
from finance_agent.core.main_graph.financial_graph import FinancialGraph
from finance_agent.core.models import create_model
from finance_agent.core.tools import build_tools
from finance_agent.logging_setup import setup_logging
from finance_agent.rag.embedder import Embedder
from finance_agent.rag.ingestor import Ingestor
from finance_agent.rag.retriever import Retriever
from finance_agent.rag.store import HybridStore

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    catalog: DocumentCatalog
    embedder: Embedder
    store: HybridStore
    ingestor: Ingestor
    retriever: Retriever
    graph: FinancialGraph
    checkpointer: Any
    sqlite_conn: sqlite3.Connection | None = None


_RUNTIME: Runtime | None = None


def get_runtime() -> Runtime:
    if _RUNTIME is None:
        raise RuntimeError("Runtime is not initialized")
    return _RUNTIME


def _build_components(
    settings: Settings,
    retrieval_mode: str,
) -> tuple[
    DocumentCatalog,
    Embedder,
    HybridStore,
    Ingestor,
    Retriever,
    list,
]:
    setup_logging(settings.log_level)
    catalog = DocumentCatalog.from_json(
        settings.documents_catalog,
        settings.data_dir,
    )
    embedder = Embedder(settings.embedding_model)
    store = HybridStore(settings.index_dir)
    ingestor = Ingestor(embedder, store, catalog, settings)
    ingestor.load_or_ingest()
    retriever = Retriever(
        embedder=embedder,
        vector_store=store,
        catalog=catalog,
        candidates=settings.retrieval_candidates,
        reranker_model=settings.reranker_model,
        mode=retrieval_mode,
    )
    tools = build_tools(
        retriever=retriever,
        ingestor=ingestor,
        catalog=catalog,
        top_k=settings.search_top_k,
    )
    return catalog, embedder, store, ingestor, retriever, tools


def build_runtime(
    settings: Settings | None = None,
    retrieval_mode: str = "hybrid_rerank",
    checkpointer: Any | None = None,
) -> Runtime:
    settings = settings or get_settings()
    catalog, embedder, store, ingestor, retriever, tools = _build_components(
        settings,
        retrieval_mode,
    )
    conn = None
    if checkpointer is None:
        conn = sqlite3.connect(
            settings.checkpoint_path,
            check_same_thread=False,
        )
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()
    llm = create_model(settings)
    graph = FinancialGraph(
        llm=llm,
        tools=tools,
        checkpointer=checkpointer,
        catalog=catalog,
        settings=settings,
    )
    logger.info("Runtime is ready")
    return Runtime(
        settings=settings,
        catalog=catalog,
        embedder=embedder,
        store=store,
        ingestor=ingestor,
        retriever=retriever,
        graph=graph,
        checkpointer=checkpointer,
        sqlite_conn=conn,
    )


def init_runtime(
    settings: Settings | None = None,
    checkpointer: Any | None = None,
) -> Runtime:
    global _RUNTIME
    _RUNTIME = build_runtime(settings, checkpointer=checkpointer)
    return _RUNTIME
