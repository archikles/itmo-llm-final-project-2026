"""Document catalog loaded from data/documents.json."""

import json
import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from finance_agent.types import DocId, NonEmptyStr, PageNumber

_PERIOD_ALIAS = re.compile(
    r"(?:ULTA[_\s-]*)?(?:Q([1-4])[_\s-]*(20\d{2})|(20\d{2})[_\s-]*Q([1-4]))",
    re.IGNORECASE,
)


class DocumentRecord(BaseModel):
    """Metadata for one registered 10-Q filing."""

    doc_id: DocId
    title: NonEmptyStr
    fiscal_year: Annotated[int, Field(ge=2000, le=2100)]
    quarter: Annotated[int, Field(ge=1, le=4)]
    page_count: PageNumber
    path: NonEmptyStr
    url: NonEmptyStr

    @property
    def period_label(self) -> str:
        return f"Q{self.quarter} {self.fiscal_year}"


class DocumentCatalog:
    """In-memory catalog of available reports."""

    def __init__(self, records: list[DocumentRecord], data_dir: Path) -> None:
        self._records = {record.doc_id: record for record in records}
        self._data_dir = data_dir

    @classmethod
    def from_json(cls, path: Path, data_dir: Path) -> "DocumentCatalog":
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = [DocumentRecord.model_validate(item) for item in payload]
        return cls(records, data_dir)

    def list_documents(self) -> list[DocumentRecord]:
        return list(self._records.values())

    def resolve(self, doc_id: str) -> DocumentRecord | None:
        if doc_id in self._records:
            return self._records[doc_id]
        normalized = doc_id.upper().replace("-", "_").replace(" ", "_")
        if normalized in self._records:
            return self._records[normalized]
        match = _PERIOD_ALIAS.search(doc_id)
        if match:
            if match.group(1):
                quarter = int(match.group(1))
                year = int(match.group(2))
            else:
                year = int(match.group(3))
                quarter = int(match.group(4))
            return self._records.get(f"ULTA_{year}_Q{quarter}")
        if normalized.startswith("ULTA_"):
            return None
        return self._records.get(f"ULTA_{normalized}")

    def get(self, doc_id: str) -> DocumentRecord:
        record = self.resolve(doc_id)
        if record is None:
            raise KeyError(f"Unknown document id: {doc_id}")
        return record

    def pdf_path(self, doc_id: str) -> Path:
        record = self.get(doc_id)
        return self._data_dir / record.path

    def as_tool_payload(self) -> list[dict]:
        return [
            {
                "doc_id": record.doc_id,
                "title": record.title,
                "fiscal_year": record.fiscal_year,
                "quarter": record.quarter,
                "period": record.period_label,
                "page_count": record.page_count,
            }
            for record in self.list_documents()
        ]
