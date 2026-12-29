"""LangGraph financial research agent with tool calling and memory."""

import logging
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from finance_agent.catalog import DocumentCatalog
from finance_agent.config import Settings
from finance_agent.core.base.base_graph import BaseGraph
from finance_agent.core.main_graph.state import ChatState
from finance_agent.core.prompts import AGENT_SYSTEM_PROMPT
from finance_agent.core.sources import (
    answer_mentions_insufficient,
    collect_sources,
)
from finance_agent.core.tool_parsing import attach_parsed_tool_calls
from finance_agent.core.tools import (
    begin_tool_context,
    end_tool_context,
    request_metrics,
)
from finance_agent.metrics import REGISTRY, RequestMetrics, Timer

logger = logging.getLogger(__name__)


class FinancialGraph(BaseGraph):
    """Financial agent with iterative tool use and conversation memory."""

    def __init__(
        self,
        llm,
        tools,
        checkpointer,
        catalog: DocumentCatalog,
        settings: Settings,
    ) -> None:
        self.tools = tools
        self.catalog = catalog
        self.settings = settings
        self.llm_with_tools = llm.bind_tools(tools)
        super().__init__(llm=llm, checkpointer=checkpointer)

    def agent_node(self, state: ChatState) -> dict[str, Any]:
        """Call the LLM with tools and update graph state."""
        iteration = int(state.get("iteration_count") or 0) + 1
        messages = list(state.get("messages") or [])
        prompt_messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *messages]
        over_limit = (
            iteration > self.settings.max_agent_iterations
            or int(state.get("tool_call_count") or 0)
            >= self.settings.max_tool_calls
        )
        llm_calls = 1
        discarded_usage: dict[str, Any] = {}
        with Timer() as timer:
            try:
                if over_limit:
                    response = self.llm.invoke(
                        [
                            *prompt_messages,
                            HumanMessage(
                                content=(
                                    "Stop calling tools and answer now using "
                                    "the evidence already collected. If the "
                                    "evidence is insufficient, say so."
                                )
                            ),
                        ]
                    )
                else:
                    response = self.llm_with_tools.invoke(prompt_messages)
                    if isinstance(response, AIMessage):
                        response = attach_parsed_tool_calls(response)
                    retry_prompt = _retry_prompt(messages, response)
                    if retry_prompt:
                        logger.info("Requesting another tool call: %s", retry_prompt)
                        discarded_usage = (
                            getattr(response, "usage_metadata", None) or {}
                        )
                        llm_calls = 2
                        response = self.llm_with_tools.invoke(
                            [
                                *prompt_messages,
                                HumanMessage(content=retry_prompt),
                            ]
                        )
                        if isinstance(response, AIMessage):
                            response = attach_parsed_tool_calls(response)
                REGISTRY.record_llm(True, timer.elapsed)
            except Exception:
                REGISTRY.record_llm(False, timer.elapsed)
                logger.exception("LLM call failed")
                raise
        usage = getattr(response, "usage_metadata", None) or {}
        metrics = request_metrics()
        if metrics is not None:
            metrics.llm_calls += llm_calls
            metrics.llm_latency_s += timer.elapsed
            metrics.add_tokens(
                int(discarded_usage.get("input_tokens") or 0)
                + int(usage.get("input_tokens") or 0),
                int(discarded_usage.get("output_tokens") or 0)
                + int(usage.get("output_tokens") or 0),
            )
        logger.info(
            "LLM call iteration=%s latency=%.2fs tokens=%s tool_calls=%s",
            iteration,
            timer.elapsed,
            usage,
            getattr(response, "tool_calls", None),
        )
        return {"messages": [response], "iteration_count": iteration}

    def tools_node(self, state: ChatState) -> dict[str, Any]:
        """Execute tool calls and count them against the per-turn limit."""
        node = ToolNode(self.tools, handle_tool_errors=True)
        result = node.invoke(state)
        last = (state.get("messages") or [None])[-1]
        added = 0
        if isinstance(last, AIMessage) and last.tool_calls:
            added = len(last.tool_calls)
        count = int(state.get("tool_call_count") or 0) + added
        result["tool_call_count"] = count
        return result

    def finalize_node(self, state: ChatState) -> dict[str, Any]:
        """Collect sources and set a response status."""
        messages = list(state.get("messages") or [])
        answer = _last_text(messages)
        rewritten = None
        if _looks_like_tool_dump(answer):
            rewritten = self._rewrite_final_answer(messages)
            if rewritten:
                messages = [*messages, rewritten]
                answer = _last_text(messages)
        restored = _restore_calculated_precision(answer, messages)
        if restored != answer:
            rewritten = AIMessage(content=restored)
            answer = restored
        sources = collect_sources(messages, self.catalog)
        status = "ok"
        if answer_mentions_insufficient(answer):
            status = "insufficient_info"
        update: dict[str, Any] = {"sources": sources, "status": status}
        if rewritten is not None:
            update["messages"] = [rewritten]
        return update

    def _rewrite_final_answer(self, messages: list) -> AIMessage | None:
        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=AGENT_SYSTEM_PROMPT),
                    *messages,
                    HumanMessage(
                        content=(
                            "Write the final answer now in plain English. "
                            "Do not call tools and do not echo tool JSON. "
                            "Put the requested figure first, with its unit, "
                            "then a short Sources section."
                        )
                    ),
                ]
            )
        except Exception:
            logger.exception("Final answer rewrite failed")
            return None
        if isinstance(response, AIMessage):
            return response
        return None

    def route_after_agent(
        self,
        state: ChatState,
    ) -> Literal["tools", "finalize"]:
        messages = list(state.get("messages") or [])
        last = messages[-1] if messages else None
        tool_calls = getattr(last, "tool_calls", None) or []
        if not tool_calls:
            return "finalize"
        if int(state.get("tool_call_count") or 0) >= self.settings.max_tool_calls:
            return "finalize"
        if int(state.get("iteration_count") or 0) >= self.settings.max_agent_iterations:
            return "finalize"
        return "tools"

    def build_graph(self):
        """Define nodes, transitions and compile the graph with a checkpointer."""
        builder = StateGraph(ChatState)
        builder.add_node("agent", self.agent_node)
        builder.add_node("tools", self.tools_node)
        builder.add_node("finalize", self.finalize_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            self.route_after_agent,
            {"tools": "tools", "finalize": "finalize"},
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    def invoke(
        self,
        message: str,
        thread_id: str,
        user_id: str = "default",
        metrics: RequestMetrics | None = None,
    ) -> dict[str, Any]:
        request_metrics = metrics or RequestMetrics()
        tokens = begin_tool_context(request_metrics)
        try:
            with Timer() as timer:
                state = self.graph.invoke(
                    {
                        "messages": [HumanMessage(content=message)],
                        "iteration_count": 0,
                        "tool_call_count": 0,
                        "user_id": user_id,
                        "sources": [],
                    },
                    config=self.create_config(thread_id, user_id),
                )
            request_metrics.end_to_end_latency_s = timer.elapsed
            state["metrics"] = request_metrics
            state["answer"] = _last_text(list(state.get("messages") or []))
            return state
        finally:
            end_tool_context(tokens)

    async def ainvoke(
        self,
        message: str,
        thread_id: str,
        user_id: str = "default",
        metrics: RequestMetrics | None = None,
    ) -> dict[str, Any]:
        request_metrics = metrics or RequestMetrics()
        tokens = begin_tool_context(request_metrics)
        try:
            with Timer() as timer:
                state = await self.graph.ainvoke(
                    {
                        "messages": [HumanMessage(content=message)],
                        "iteration_count": 0,
                        "tool_call_count": 0,
                        "user_id": user_id,
                        "sources": [],
                    },
                    config=self.create_config(thread_id, user_id),
                )
            request_metrics.end_to_end_latency_s = timer.elapsed
            state["metrics"] = request_metrics
            state["answer"] = _last_text(list(state.get("messages") or []))
            return state
        finally:
            end_tool_context(tokens)

    def stream_events(self, message: str, thread_id: str, user_id: str = "default"):
        yield from self.graph.stream(
            {
                "messages": [HumanMessage(content=message)],
                "iteration_count": 0,
                "tool_call_count": 0,
                "user_id": user_id,
            },
            config=self.create_config(thread_id, user_id),
        )


_TOOL_RETRY_PROMPT = (
    "You answered before reading the filings. Call list_documents or search "
    "now. Do not answer until a tool has returned evidence."
)
_READ_RETRY_PROMPT = (
    "The search hits are not enough for a statement figure. Call read_pages "
    "for the balance sheet or income statement page, then answer from that page."
)
_CALCULATE_RETRY_PROMPT = (
    "This question asks for a calculated figure. Call calculate with the "
    "numbers from the filing and return that result with at least two decimals."
)
_MILLIONS_RETRY_PROMPT = (
    "The filing reports this amount in thousands. Call calculate and divide "
    "the thousands figure by 1000. Report millions with three decimal places."
)
_CALCULATION_MARKERS = (
    "calculate",
    "percentage",
    "percent",
    "ratio",
)


def _last_human_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content
    return ""


def _tool_count(name: str) -> int:
    metrics = request_metrics()
    if metrics is None:
        return 0
    return int(metrics.tool_calls.get(name) or 0)


def _retry_prompt(messages: list, response: object) -> str | None:
    if not isinstance(response, AIMessage) or response.tool_calls:
        return None
    if not any(isinstance(message, ToolMessage) for message in messages):
        return _TOOL_RETRY_PROMPT
    question = _last_human_text(messages).lower()
    if any(marker in question for marker in _CALCULATION_MARKERS):
        if _tool_count("calculate") == 0:
            return _CALCULATE_RETRY_PROMPT
    if "million" in question and _tool_count("calculate") == 0:
        return _MILLIONS_RETRY_PROMPT
    if _tool_count("search") > 0 and _tool_count("read_pages") == 0:
        return _READ_RETRY_PROMPT
    return None


def _last_calculate_value(messages: list) -> float | None:
    for message in reversed(messages):
        if not isinstance(message, ToolMessage) or message.name != "calculate":
            continue
        try:
            return float(str(message.content).strip())
        except ValueError:
            return None
    return None


def _restore_calculated_precision(answer: str, messages: list) -> str:
    """Keep the calculate result when the model rounded it away."""
    value = _last_calculate_value(messages)
    if value is None or not answer:
        return answer
    rendered = f"{value:.3f}".rstrip("0").rstrip(".")
    for raw in (f"{value:.2f}", f"{value:.1f}", rendered):
        if raw != rendered and raw in answer:
            return answer.replace(raw, rendered, 1)
    return answer


def _looks_like_tool_dump(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return False
    lowered = text.lower()
    return (
        "<tool_response>" in lowered
        or text.startswith("[{")
        or '"chunk_id"' in text[:240]
    )


def _last_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            content = message.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                ]
                return "".join(parts)
    return ""
