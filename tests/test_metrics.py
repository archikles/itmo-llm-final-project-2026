from finance_agent.evaluation.metrics import (
    full_evidence_coverage_at_k,
    hit_at_k,
    recall_at_k,
    source_coverage,
)

CHUNKS = [
    {"doc_id": "ULTA_2023_Q1", "page": 4, "pages": [4]},
    {"doc_id": "ULTA_2023_Q1", "page": 4, "pages": [4]},
    {"doc_id": "ULTA_2023_Q2", "page": 3, "pages": [3]},
]


def test_hit_recall_and_full_coverage() -> None:
    groups = [
        [("ULTA_2023_Q1", 4)],
        [("ULTA_2023_Q3", 4)],
    ]
    assert hit_at_k(CHUNKS, groups, 2) is True
    assert recall_at_k(CHUNKS, groups, 2) == 0.5
    assert full_evidence_coverage_at_k(CHUNKS, groups, 2) is False
    assert full_evidence_coverage_at_k(CHUNKS, groups[:1], 1) is True


def test_duplicate_pages_do_not_increase_coverage() -> None:
    groups = [[("ULTA_2023_Q1", 4)]]
    assert recall_at_k(CHUNKS, groups, 2) == 1.0


def test_source_coverage() -> None:
    sources = [{"doc_id": "ULTA_2023_Q1", "page": 4}]
    groups = [[("ULTA_2023_Q1", 4)], [("ULTA_2023_Q2", 3)]]
    assert source_coverage(sources, groups) == 0.5
