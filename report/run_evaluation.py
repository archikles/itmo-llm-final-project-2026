"""Run retrieval and end-to-end evaluation and write report artifacts."""

import argparse
import json
from pathlib import Path

import pandas as pd

from finance_agent.config import get_settings
from finance_agent.core.models import create_model
from finance_agent.evaluation.advanced import (
    compare_retrieval_modes,
    context_precision,
    faithfulness_overlap,
    run_full_document_answer,
)
from finance_agent.evaluation.dataset import load_evaluation_cases
from finance_agent.evaluation.evaluator import AnswerEvaluator, RetrievalEvaluator
from finance_agent.evaluation.pipeline import EvaluationPipeline
from finance_agent.runtime import build_runtime

REPORT_DIR = Path(__file__).resolve().parent


def _flatten_retrieval(rows: list[dict]) -> pd.DataFrame:
    records = []
    for row in rows:
        result = row["result"]
        output = row["output"]
        metrics = output.get("metrics") or {}
        records.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "hit@5": result["hit_at_k"].get(5, result["hit_at_k"].get("5")),
                "hit@10": result["hit_at_k"].get(10, result["hit_at_k"].get("10")),
                "recall@5": result["recall_at_k"].get(
                    5, result["recall_at_k"].get("5")
                ),
                "recall@10": result["recall_at_k"].get(
                    10, result["recall_at_k"].get("10")
                ),
                "full_coverage@5": result["full_evidence_coverage_at_k"].get(
                    5, result["full_evidence_coverage_at_k"].get("5")
                ),
                "full_coverage@10": result["full_evidence_coverage_at_k"].get(
                    10, result["full_evidence_coverage_at_k"].get("10")
                ),
                "retrieved": json.dumps(
                    [
                        {
                            "doc_id": chunk.get("doc_id"),
                            "page": chunk.get("page"),
                        }
                        for chunk in output.get("retrieved_chunks") or []
                    ]
                ),
                "retrieval_latency_s": metrics.get("retrieval_latency_s"),
                "error": output.get("error"),
            }
        )
    return pd.DataFrame(records)


def _flatten_answers(rows: list[dict], cases_by_id: dict) -> pd.DataFrame:
    records = []
    for row in rows:
        output = row["output"]
        metrics = output.get("metrics") or {}
        case = cases_by_id[row["id"]]
        records.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "answer": output.get("answer"),
                "score": row["result"]["score"],
                "reason": row["result"]["reason"],
                "sources": json.dumps(output.get("sources") or []),
                "source_coverage": row.get("source_coverage"),
                "context_precision": context_precision(
                    output.get("retrieved_chunks") or [],
                    case,
                ),
                "faithfulness_overlap": faithfulness_overlap(
                    output.get("answer") or "",
                    output.get("retrieved_chunks") or [],
                ),
                "retrieval_latency_s": metrics.get("retrieval_latency_s"),
                "llm_latency_s": metrics.get("llm_latency_s"),
                "end_to_end_latency_s": metrics.get("end_to_end_latency_s"),
                "input_tokens": metrics.get("input_tokens"),
                "output_tokens": metrics.get("output_tokens"),
                "total_tokens": metrics.get("total_tokens"),
                "tool_calls": json.dumps(metrics.get("tool_calls") or {}),
                "error": output.get("error"),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--skip-full-document", action="store_true")
    parser.add_argument("--compare-retrieval", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    runtime = build_runtime(settings)
    cases = load_evaluation_cases(settings.benchmark_path)
    retrieval_cases = [case for case in cases if case.evidence_groups]
    cases_by_id = {case.id: case for case in cases}

    retrieval_pipeline = EvaluationPipeline(
        RetrievalEvaluator(runtime.retriever, k_values=[5, 10])
    )
    retrieval_report = retrieval_pipeline.evaluate_dataset(retrieval_cases)
    retrieval_df = _flatten_retrieval(retrieval_report["rows"])
    retrieval_df.to_csv(REPORT_DIR / "retrieval_results.csv", index=False)

    answer_report = {"rows": [], "summary": {}}
    if not args.skip_e2e:
        judge = create_model(settings, settings.resolved_judge_model)
        answer_pipeline = EvaluationPipeline(
            AnswerEvaluator(runtime.graph, judge)
        )
        answer_report = answer_pipeline.evaluate_dataset(cases)
        answers_df = _flatten_answers(answer_report["rows"], cases_by_id)
        answers_df.to_csv(REPORT_DIR / "e2e_results.csv", index=False)
        with pd.ExcelWriter(REPORT_DIR / "evaluation_results.xlsx") as writer:
            retrieval_df.to_excel(writer, sheet_name="retrieval", index=False)
            answers_df.to_excel(writer, sheet_name="e2e", index=False)

    comparison = {}
    if args.compare_retrieval:
        comparison = compare_retrieval_modes(runtime, cases)

    full_doc_rows = []
    if not args.skip_full_document and not args.skip_e2e:
        sample = cases[:5]
        for case in sample:
            full_doc_rows.append(
                {"id": case.id, **run_full_document_answer(runtime, case.question)}
            )
        pd.DataFrame(full_doc_rows).to_csv(
            REPORT_DIR / "full_document_sample.csv",
            index=False,
        )

    summary = {
        "retrieval": retrieval_report["summary"],
        "e2e": answer_report.get("summary"),
        "retrieval_comparison": comparison,
        "full_document_sample": full_doc_rows,
        "judge_model": settings.resolved_judge_model,
        "llm_model": settings.llm_model,
    }
    (REPORT_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
