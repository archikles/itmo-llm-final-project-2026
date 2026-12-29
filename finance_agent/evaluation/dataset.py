"""Load the FinanceBench-style JSONL benchmark."""

import json
from pathlib import Path

from finance_agent.evaluation.schemas import EvaluationCase

DEFAULT_BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "benchmark"
    / "ulta_financebench_63.jsonl"
)


def load_evaluation_cases(
    path: str | Path = DEFAULT_BENCHMARK_PATH,
) -> list[EvaluationCase]:
    """Load the provided JSONL file; each line is one EvaluationCase."""
    cases: list[EvaluationCase] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            cases.append(EvaluationCase.model_validate(json.loads(line)))
    return cases
