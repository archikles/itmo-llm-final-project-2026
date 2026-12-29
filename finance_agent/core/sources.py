"""Extract cited sources from tool results and the final answer."""

import json
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from finance_agent.catalog import DocumentCatalog


def _as_payload(content: Any) -> Any:
    if isinstance(content, (list, dict)):
        return content
    if not isinstance(content, str):
        return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def collect_sources(
    messages: list[BaseMessage],
    catalog: DocumentCatalog,
) -> list[dict[str, Any]]:
    """Collect unique document pages mentioned in tool outputs."""
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        payload = _as_payload(message.content)
        items: list[Any]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = [payload]
        else:
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            doc_id = item.get("doc_id")
            pages = item.get("pages") or []
            page = item.get("page")
            page_numbers = list(pages) if pages else ([page] if page else [])
            if not doc_id or not page_numbers:
                continue
            try:
                record = catalog.get(str(doc_id))
            except KeyError:
                continue
            for page_number in page_numbers:
                key = (record.doc_id, int(page_number))
                found[key] = {
                    "doc_id": record.doc_id,
                    "title": record.title,
                    "period": record.period_label,
                    "page": int(page_number),
                    "url": f"/documents/{record.doc_id}/pdf#page={int(page_number)}",
                }
    return list(found.values())


def answer_mentions_insufficient(answer: str) -> bool:
    text = answer.lower()
    markers = (
        "insufficient",
        "not contain",
        "do not provide",
        "cannot be determined",
        "not available",
        "outside the scope",
        "no information",
        "not enough information",
    )
    return any(marker in text for marker in markers)
