"""Structured logging helpers with request and thread identifiers."""

import logging
import sys
from contextvars import ContextVar
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
thread_id_var: ContextVar[str] = ContextVar("thread_id", default="-")
user_id_var: ContextVar[str] = ContextVar("user_id", default="-")


class ContextFilter(logging.Filter):
    """Attach request, thread and user identifiers to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.thread_id = thread_id_var.get()
        record.user_id = user_id_var.get()
        return True


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(ContextFilter())
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(request_id)s thread=%(thread_id)s "
            "user=%(user_id)s] %(name)s: %(message)s"
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


def bind_log_context(
    request_id: str | None = None,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    tokens: dict[str, Any] = {}
    if request_id is not None:
        tokens["request_id"] = request_id_var.set(request_id)
    if thread_id is not None:
        tokens["thread_id"] = thread_id_var.set(thread_id)
    if user_id is not None:
        tokens["user_id"] = user_id_var.set(user_id)
    return tokens


def reset_log_context(tokens: dict[str, Any]) -> None:
    if "request_id" in tokens:
        request_id_var.reset(tokens["request_id"])
    if "thread_id" in tokens:
        thread_id_var.reset(tokens["thread_id"])
    if "user_id" in tokens:
        user_id_var.reset(tokens["user_id"])
