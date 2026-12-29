"""LangGraph state for a conversational financial research turn."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    sources: list[dict[str, Any]]
    iteration_count: int
    tool_call_count: int
    user_id: str
    status: str
