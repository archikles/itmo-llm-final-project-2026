"""Run one evaluation mode over the corresponding benchmark slice."""

import logging
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from finance_agent.evaluation.evaluator import BaseEvaluator, coverage_for_answer
from finance_agent.evaluation.schemas import EvaluationCase

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Execute one evaluation mode on the matching part of the benchmark."""

    def __init__(self, evaluator: BaseEvaluator) -> None:
        self.evaluator = evaluator

    def evaluate_case(self, case: EvaluationCase) -> dict[str, Any]:
        output = self.evaluator.run(case.question)
        result = self.evaluator.evaluate(case, output)
        payload: dict[str, Any] = {
            "id": case.id,
            "question": case.question,
            "category": case.category,
            "gold_answer": case.answer,
            "output": output.model_dump(),
            "result": result.model_dump(),
        }
        if case.evidence_groups and output.sources:
            payload["source_coverage"] = coverage_for_answer(case, output)
        elif case.evidence_groups:
            payload["source_coverage"] = 0.0
        return payload

    def evaluate_dataset(self, cases: Iterable[EvaluationCase]) -> dict[str, Any]:
        case_list = list(cases)
        rows = []
        for index, case in enumerate(case_list, start=1):
            logger.info("Evaluating %s/%s %s", index, len(case_list), case.id)
            rows.append(self.evaluate_case(case))
        summary = self._summarize(rows)
        return {"rows": rows, "summary": summary}

    def _summarize(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        first = rows[0]["result"]
        if "hit_at_k" in first:
            return _summarize_retrieval(rows)
        return _summarize_answers(rows)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _summarize_retrieval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    k_values = sorted(int(k) for k in rows[0]["result"]["hit_at_k"])
    overall: dict[str, float] = {}
    by_category: dict[str, dict[str, float]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
        grouped["all"].append(row)
    for category, items in grouped.items():
        stats: dict[str, float] = {}
        for k in k_values:
            stats[f"hit_rate@{k}"] = _mean(
                [float(item["result"]["hit_at_k"][str(k)]
                       if str(k) in item["result"]["hit_at_k"]
                       else item["result"]["hit_at_k"][k])
                 for item in items]
            )
            stats[f"recall@{k}"] = _mean(
                [float(item["result"]["recall_at_k"].get(k)
                       or item["result"]["recall_at_k"].get(str(k))
                       or 0.0)
                 for item in items]
            )
            stats[f"full_evidence_coverage@{k}"] = _mean(
                [float(item["result"]["full_evidence_coverage_at_k"].get(k)
                       or item["result"]["full_evidence_coverage_at_k"].get(str(k))
                       or 0.0)
                 for item in items]
            )
        if category == "all":
            overall = stats
        else:
            by_category[category] = stats
    return {"overall": overall, "by_category": by_category, "n": len(rows)}


def _summarize_answers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def accuracy(items: list[dict[str, Any]]) -> float:
        scores = [
            1.0 if float(item["result"]["score"]) == 1.0 else 0.0
            for item in items
        ]
        return _mean(scores)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    latencies: list[float] = []
    tokens: list[float] = []
    coverages: list[float] = []
    tool_totals: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
        metrics = row["output"].get("metrics") or {}
        latencies.append(float(metrics.get("end_to_end_latency_s") or 0.0))
        tokens.append(float(metrics.get("total_tokens") or 0.0))
        if "source_coverage" in row:
            coverages.append(float(row["source_coverage"]))
        for call in row["output"].get("tool_calls") or []:
            tool_totals[call["name"]].append(int(call["count"]))
    return {
        "n": len(rows),
        "answer_accuracy": accuracy(rows),
        "by_category": {
            category: accuracy(items) for category, items in grouped.items()
        },
        "avg_end_to_end_latency_s": _mean(latencies),
        "avg_total_tokens": _mean(tokens),
        "avg_source_coverage": _mean(coverages),
        "avg_tool_calls": {
            name: _mean([float(value) for value in values])
            for name, values in tool_totals.items()
        },
    }
