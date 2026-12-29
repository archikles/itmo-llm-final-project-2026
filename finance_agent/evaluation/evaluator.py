"""Retrieval and end-to-end evaluators for the benchmark."""

import json
import logging
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from finance_agent.core.base.base_graph import BaseGraph
from finance_agent.core.prompts import JUDGE_SYSTEM_PROMPT
from finance_agent.core.sources import answer_mentions_insufficient
from finance_agent.evaluation.metrics import (
    evaluate_retrieval_case,
    source_coverage,
)
from finance_agent.evaluation.numeric import (
    mixed_numeric_coverage,
    pick_predicted_value,
)
from finance_agent.evaluation.schemas import (
    CorrectnessEvaluationResult,
    EvaluationCase,
    EvaluationOutput,
    RetrievalEvaluationResult,
)
from finance_agent.metrics import RequestMetrics, Timer
from finance_agent.rag.retriever import Retriever

logger = logging.getLogger(__name__)


class BaseEvaluator:
    """Shared interface for benchmark evaluation modes."""

    def run(self, question: str) -> EvaluationOutput:
        raise NotImplementedError

    def evaluate(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> RetrievalEvaluationResult | CorrectnessEvaluationResult:
        raise NotImplementedError


class RetrievalEvaluator(BaseEvaluator):
    """Evaluate document retrieval quality."""

    def __init__(self, retriever: Retriever, k_values: list[int]) -> None:
        self.retriever = retriever
        self.k_values = k_values

    def run(self, question: str) -> EvaluationOutput:
        metrics = RequestMetrics()
        try:
            with Timer() as timer:
                chunks = self.retriever.retrieve(
                    query=question,
                    top_k=max(self.k_values),
                    metrics=metrics,
                )
            return EvaluationOutput(
                retrieved_chunks=chunks,
                metrics={
                    "retrieval_latency_s": timer.elapsed,
                    **metrics.as_dict(),
                },
            )
        except Exception as exc:
            logger.exception("Retrieval failed")
            return EvaluationOutput(error=str(exc), retrieved_chunks=[])

    def evaluate(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> RetrievalEvaluationResult:
        chunks = [] if output.error else output.retrieved_chunks
        return evaluate_retrieval_case(
            chunks,
            case.evidence_groups,
            self.k_values,
        )


class NumericAnswerEvaluator:
    """Deterministic grading when a numeric gold value is present."""

    def evaluate(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> CorrectnessEvaluationResult:
        if output.error or not output.answer:
            return CorrectnessEvaluationResult(
                reason="Empty answer or service error.",
                score=0.0,
            )
        if case.answer_value is None:
            return CorrectnessEvaluationResult(
                reason="No numeric gold value is available.",
                score=0.0,
            )
        tolerance = case.absolute_tolerance or 0.0
        predicted = pick_predicted_value(
            output.answer,
            case.answer_value,
            case.unit,
            tolerance,
        )
        if predicted is None:
            return CorrectnessEvaluationResult(
                reason="Could not extract a numeric value from the answer.",
                score=0.0,
            )
        delta = abs(predicted - case.answer_value)
        if delta <= tolerance:
            return CorrectnessEvaluationResult(
                reason=(
                    f"Predicted {predicted} matches gold {case.answer_value} "
                    f"within tolerance {tolerance}."
                ),
                score=1.0,
            )
        return CorrectnessEvaluationResult(
            reason=(
                f"Predicted {predicted} differs from gold {case.answer_value} "
                f"by {delta}, tolerance {tolerance}."
            ),
            score=0.0,
        )


class AnswerEvaluator(BaseEvaluator):
    """End-to-end evaluation of agent answers."""

    def __init__(self, agent: BaseGraph, judge_model: BaseChatModel) -> None:
        self.agent = agent
        self.judge_model = judge_model
        self.numeric_evaluator = NumericAnswerEvaluator()

    def run(self, question: str) -> EvaluationOutput:
        thread_id = str(uuid.uuid4())
        metrics = RequestMetrics()
        try:
            state = self.agent.invoke(
                question,
                thread_id,
                user_id="eval",
                metrics=metrics,
            )
            tool_calls = []
            for name, count in metrics.tool_calls.items():
                tool_calls.append({"name": name, "count": count})
            chunks = []
            for message in state.get("messages") or []:
                content = getattr(message, "content", None)
                payload = content
                if isinstance(content, str):
                    try:
                        payload = json.loads(content)
                    except json.JSONDecodeError:
                        payload = None
                if isinstance(payload, list):
                    chunks.extend(
                        item
                        for item in payload
                        if isinstance(item, dict) and item.get("chunk_id")
                    )
            return EvaluationOutput(
                answer=state.get("answer") or "",
                sources=state.get("sources") or [],
                retrieved_chunks=chunks,
                tool_calls=tool_calls,
                metrics=metrics.as_dict(),
            )
        except Exception as exc:
            logger.exception("Agent evaluation run failed")
            return EvaluationOutput(error=str(exc), answer="")

    def evaluate(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> CorrectnessEvaluationResult:
        if output.error or not (output.answer or "").strip():
            return CorrectnessEvaluationResult(
                reason="Empty answer or service error.",
                score=0.0,
            )
        if case.category == "out_of_scope":
            return self._evaluate_refusal(case, output)
        if case.answer_value is not None:
            return self.numeric_evaluator.evaluate(case, output)
        if case.category in {"numerical_reasoning", "multi_document"}:
            return self._evaluate_mixed(case, output)
        return self._judge(case, output)

    def _evaluate_refusal(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> CorrectnessEvaluationResult:
        answer = output.answer or ""
        if not answer_mentions_insufficient(answer):
            judged = self._judge(case, output)
            if judged.score == 1.0:
                return judged
            return CorrectnessEvaluationResult(
                reason="The answer did not clearly refuse due to missing evidence.",
                score=0.0,
            )
        return self._judge(case, output)

    def _evaluate_mixed(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> CorrectnessEvaluationResult:
        coverage = mixed_numeric_coverage(case.answer, output.answer or "")
        judged = self._judge(case, output)
        if coverage < 1.0 and judged.score == 1.0:
            return CorrectnessEvaluationResult(
                reason=(
                    f"Numeric coverage is {coverage:.2f}. {judged.reason}"
                ),
                score=0.5,
            )
        if coverage < 1.0 and judged.score == 0.5:
            return CorrectnessEvaluationResult(
                reason=(
                    f"Numeric coverage is {coverage:.2f}. {judged.reason}"
                ),
                score=0.0,
            )
        return judged

    def _judge(
        self,
        case: EvaluationCase,
        output: EvaluationOutput,
    ) -> CorrectnessEvaluationResult:
        structured = self.judge_model.with_structured_output(
            CorrectnessEvaluationResult
        )
        prompt = (
            f"Question: {case.question}\n"
            f"Category: {case.category}\n"
            f"Gold answer: {case.answer}\n"
            f"Model answer: {output.answer}\n"
            f"Cited sources: {output.sources}\n"
        )
        try:
            result = structured.invoke(
                [
                    SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(result, CorrectnessEvaluationResult):
                return result
            return CorrectnessEvaluationResult.model_validate(result)
        except Exception as exc:
            logger.exception("Judge failed")
            return CorrectnessEvaluationResult(
                reason=f"Judge error: {exc}",
                score=0.0,
            )


def coverage_for_answer(case: EvaluationCase, output: EvaluationOutput) -> float:
    return source_coverage(output.sources, case.evidence_groups)
