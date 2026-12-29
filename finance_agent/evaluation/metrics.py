"""Deterministic retrieval metrics over (doc_id, page) pairs.

An evidence group is covered when at least one listed source is found.
"""

from finance_agent.evaluation.schemas import RetrievalEvaluationResult


def _chunk_keys(retrieved_chunks: list[dict], k: int) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for chunk in retrieved_chunks[:k]:
        doc_id = chunk.get("doc_id")
        pages = chunk.get("pages") or []
        page = chunk.get("page")
        page_numbers = list(pages) if pages else ([page] if page else [])
        if not doc_id:
            continue
        for page_number in page_numbers:
            keys.add((str(doc_id), int(page_number)))
    return keys


def _group_covered(
    group: list[tuple[str, int]],
    retrieved: set[tuple[str, int]],
) -> bool:
    return any((doc_id, int(page)) in retrieved for doc_id, page in group)


def covered_group_count(
    retrieved_chunks: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
    k: int,
) -> int:
    retrieved = _chunk_keys(retrieved_chunks, k)
    return sum(
        1 for group in evidence_groups if _group_covered(group, retrieved)
    )


def hit_at_k(
    retrieved_chunks: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
    k: int,
) -> bool:
    """Return True if the first K chunks cover at least one evidence group."""
    if not evidence_groups:
        return False
    return covered_group_count(retrieved_chunks, evidence_groups, k) > 0


def recall_at_k(
    retrieved_chunks: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
    k: int,
) -> float:
    """Return the share of required evidence groups covered by the first K chunks."""
    if not evidence_groups:
        return 0.0
    covered = covered_group_count(retrieved_chunks, evidence_groups, k)
    return covered / len(evidence_groups)


def full_evidence_coverage_at_k(
    retrieved_chunks: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
    k: int,
) -> bool:
    """Return True if the first K chunks cover every required evidence group."""
    if not evidence_groups:
        return False
    covered = covered_group_count(retrieved_chunks, evidence_groups, k)
    return covered == len(evidence_groups)


def evaluate_retrieval_case(
    retrieved_chunks: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
    k_values: list[int],
) -> RetrievalEvaluationResult:
    return RetrievalEvaluationResult(
        hit_at_k={
            k: hit_at_k(retrieved_chunks, evidence_groups, k) for k in k_values
        },
        recall_at_k={
            k: recall_at_k(retrieved_chunks, evidence_groups, k) for k in k_values
        },
        full_evidence_coverage_at_k={
            k: full_evidence_coverage_at_k(retrieved_chunks, evidence_groups, k)
            for k in k_values
        },
    )


def source_coverage(
    sources: list[dict],
    evidence_groups: list[list[tuple[str, int]]],
) -> float:
    """Share of required evidence groups covered by cited answer sources."""
    if not evidence_groups:
        return 0.0
    cited = {
        (str(item.get("doc_id")), int(item.get("page")))
        for item in sources
        if item.get("doc_id") and item.get("page")
    }
    covered = sum(
        1 for group in evidence_groups if _group_covered(group, cited)
    )
    return covered / len(evidence_groups)
