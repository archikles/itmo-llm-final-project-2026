"""Shared interface for conversational LangGraph agents."""

from abc import ABC, abstractmethod
from typing import Any


class BaseGraph(ABC):
    """Common interface for conversational LangGraph agents."""

    def __init__(self, llm, checkpointer):
        self.llm = llm
        self.checkpointer = checkpointer
        self.graph = self.build_graph()

    @abstractmethod
    def build_graph(self):
        """Create and return a compiled LangGraph graph."""
        raise NotImplementedError

    def invoke(
        self,
        message: str,
        thread_id: str,
        user_id: str = "default",
    ) -> dict[str, Any]:
        """Run one dialogue turn and return the final graph state."""
        raise NotImplementedError

    async def ainvoke(
        self,
        message: str,
        thread_id: str,
        user_id: str = "default",
    ) -> dict[str, Any]:
        """Asynchronously run one dialogue turn."""
        raise NotImplementedError

    def stream_events(self, message: str, thread_id: str):
        """Run one dialogue turn in streaming mode."""
        raise NotImplementedError

    @staticmethod
    def create_config(thread_id: str, user_id: str = "default"):
        """Build a LangGraph config that isolates dialogue state."""
        namespaced = f"{user_id}:{thread_id}"
        return {"configurable": {"thread_id": namespaced}}

    def get_state(self, thread_id: str, user_id: str = "default"):
        """Return the current graph state for a dialogue."""
        return self.graph.get_state(self.create_config(thread_id, user_id))

    def draw_graph(self):
        """Visualize the compiled graph structure."""
        return self.graph.get_graph().draw_mermaid()
