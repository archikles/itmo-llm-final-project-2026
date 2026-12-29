"""Additional RAG quality metrics and the full-document baseline."""

import logging
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from finance_agent.core.models import create_model
from finance_agent.core.prompts import FULL_DOCUMENT_PROMPT
from finance_agent.evaluation.schemas import EvaluationCase
from finance_agent.metrics import Timer
from finance_agent.rag.retriever import Retriever
from finance_agent.runtime import Runtime

logger = logging.getLogger(__name__)


def context_precision(chunks: list[dict], case: EvaluationCase) -> float:
    """Share of retrieved pages that belong to any gold evidence group."""
    if not chunks:
        return 0.0
    gold = {
        (doc_id, int(page))
        for group in case.evidence_groups
        for doc_id, page in group
    }
    hits = 0
    for chunk in chunks:
        key = (chunk.get("doc_id"), int(chunk.get("page") or 0))
        if key in gold:
            hits += 1
    return hits / len(chunks)


def faithfulness_overlap(answer: str, chunks: list[dict]) -> float:
    """Token overlap between the answer and retrieved context."""
    answer_tokens = set((answer or "").lower().split())
    context_tokens = set()
    for chunk in chunks:
        context_tokens.update(str(chunk.get("text") or "").lower().split())
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def select_documents(question: str, retriever: Retriever, top_k: int = 8) -> list[str]:
    chunks = retriever.retrieve(question, top_k=top_k)
    ordered: list[str] = []
    for chunk in chunks:
        doc_id = chunk.get("doc_id")
        if doc_id and doc_id not in ordered:
            ordered.append(doc_id)
    return ordered[:2]


def run_full_document_answer(
    runtime: Runtime,
    question: str,
) -> dict[str, Any]:
    """Answer by stuffing the most relevant full filings into the prompt."""
    doc_ids = select_documents(question, runtime.retriever)
    documents = []
    total_chars = 0
    for doc_id in doc_ids:
        text = runtime.ingestor.full_document_text(doc_id)
        documents.append(text)
        total_chars += len(text)
    budget = 36000
    truncated = []
    remaining = budget
    for text in documents:
        piece = text[:remaining]
        truncated.append(piece)
        remaining -= len(piece)
        if remaining <= 0:
            break
    prompt = FULL_DOCUMENT_PROMPT.format(documents="\n\n".join(truncated))
    llm = create_model(runtime.settings)
    try:
        with Timer() as timer:
            response = llm.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=question),
                ]
            )
        usage = getattr(response, "usage_metadata", None) or {}
        answer = response.content if isinstance(response.content, str) else ""
        error = None
        latency = timer.elapsed
    except Exception as exc:
        logger.exception("Full-document baseline failed")
        usage = {}
        answer = ""
        error = str(exc)
        latency = 0.0
    return {
        "thread_id": str(uuid.uuid4()),
        "doc_ids": doc_ids,
        "answer": answer,
        "latency_s": latency,
        "context_chars": total_chars,
        "prompt_chars": len(prompt),
        "approx_context_tokens": total_chars // 4,
        "usage": usage,
        "error": error,
    }


def compare_retrieval_modes(
    runtime: Runtime,
    cases: list[EvaluationCase],
    modes: list[str] | None = None,
) -> dict[str, Any]:
    """Compare dense, hybrid and hybrid+rerank on the same retrieval cases."""
    from finance_agent.evaluation.evaluator import RetrievalEvaluator
    from finance_agent.evaluation.pipeline import EvaluationPipeline
    from finance_agent.rag.retriever import Retriever

    modes = modes or ["dense", "hybrid", "hybrid_rerank"]
    report: dict[str, Any] = {}
    retrieval_cases = [case for case in cases if case.evidence_groups]
    for mode in modes:
        retriever = Retriever(
            embedder=runtime.embedder,
            vector_store=runtime.store,
            catalog=runtime.catalog,
            candidates=runtime.settings.retrieval_candidates,
            reranker_model=runtime.settings.reranker_model,
            mode=mode,
        )
        pipeline = EvaluationPipeline(
            RetrievalEvaluator(retriever=retriever, k_values=[5, 10])
        )
        report[mode] = pipeline.evaluate_dataset(retrieval_cases)["summary"]
    return report
