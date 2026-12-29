"""Parse tool calls emitted as text by local OpenAI-compatible servers."""

import json
import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage

_TOOL_CALL_BLOCK = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_XML_JSON = re.compile(r"<xml>\s*(\{.*?\})\s*</xml>", re.DOTALL)
_XML_FUNCTION = re.compile(
    r"<function>\s*<name>\s*(.*?)\s*</name>\s*"
    r"<arguments>\s*(.*?)\s*</arguments>\s*</function>",
    re.DOTALL,
)
_INLINE_FUNCTION = re.compile(
    r"<function\s+name=\"([^\"]+)\"\s+arguments=\"([^\"]*)\"\s*/>",
)
_FENCED_JSON = re.compile(
    r"```(?:xml|json)?\s*(\{.*?\})\s*```",
    re.DOTALL,
)
_KNOWN_TOOLS = {"search", "read_pages", "calculate", "list_documents"}


def _as_args(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _make_call(name: str, arguments: Any) -> dict[str, Any]:
    return {
        "name": name,
        "args": _as_args(arguments),
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "tool_call",
    }


def extract_tool_calls(content: str) -> list[dict[str, Any]]:
    """Extract tool calls from Qwen-style XML or JSON text."""
    if not content:
        return []
    calls: list[dict[str, Any]] = []
    for pattern in (_TOOL_CALL_BLOCK, _XML_JSON, _FENCED_JSON):
        for match in pattern.finditer(content):
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            name = payload.get("name")
            if name:
                calls.append(
                    _make_call(name, payload.get("arguments", payload.get("args")))
                )
        if calls:
            return calls
    for match in _XML_FUNCTION.finditer(content):
        calls.append(_make_call(match.group(1).strip(), match.group(2)))
    if calls:
        return calls
    for match in _INLINE_FUNCTION.finditer(content):
        calls.append(_make_call(match.group(1), match.group(2)))
    if calls:
        return calls
    stripped = content.strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            payload = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            name = payload.get("name")
            if name in _KNOWN_TOOLS:
                return [
                    _make_call(
                        name,
                        payload.get("arguments", payload.get("args")),
                    )
                ]
    return calls


def attach_parsed_tool_calls(message: AIMessage) -> AIMessage:
    """Fill tool_calls when a local model returned them as plain text."""
    if message.tool_calls:
        return message
    content = message.content if isinstance(message.content, str) else ""
    calls = extract_tool_calls(content)
    if not calls:
        return message
    return AIMessage(
        content="",
        tool_calls=calls,
        additional_kwargs=message.additional_kwargs,
        response_metadata=message.response_metadata,
        usage_metadata=getattr(message, "usage_metadata", None),
        id=message.id,
    )
