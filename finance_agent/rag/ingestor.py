"""PDF parsing, table-aware chunking and index construction."""

import json
import logging
from pathlib import Path

import pdfplumber

from finance_agent.catalog import DocumentCatalog
from finance_agent.config import Settings
from finance_agent.metrics import REGISTRY, Timer
from finance_agent.rag.embedder import Embedder
from finance_agent.rag.schemas import Chunk, PageContent
from finance_agent.rag.store import HybridStore

logger = logging.getLogger(__name__)


def _table_to_markdown(table: list[list[str | None]]) -> str:
    rows: list[list[str]] = []
    for raw_row in table:
        row = [(cell or "").replace("\n", " ").strip() for cell in raw_row]
        if any(row):
            rows.append(row)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    header = normalized[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


class Ingestor:
    """Prepare and index documents for retrieval."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: HybridStore,
        catalog: DocumentCatalog,
        settings: Settings,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.catalog = catalog
        self.settings = settings
        self.pages: dict[tuple[str, int], PageContent] = {}

    def parse(self, path: str) -> list[dict]:
        """Extract PDF content while keeping original 1-based page numbers."""
        pdf_path = Path(path)
        doc_id = pdf_path.stem
        pages: list[PageContent] = []
        with pdfplumber.open(pdf_path) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                tables: list[str] = []
                for table in page.extract_tables() or []:
                    markdown = _table_to_markdown(table)
                    if markdown:
                        tables.append(markdown)
                content = PageContent(
                    doc_id=doc_id,
                    page=index,
                    text=text,
                    tables=tables,
                )
                pages.append(content)
                self.pages[(doc_id, index)] = content
        logger.info("Parsed %s pages from %s", len(pages), doc_id)
        return [page.model_dump() for page in pages]

    def chunk(self, document: list[dict]) -> list[dict]:
        """Split page text and tables into retrieval chunks."""
        chunks: list[Chunk] = []
        for raw_page in document:
            page = PageContent.model_validate(raw_page)
            prefix = f"{page.doc_id}_p{page.page}"
            for table_index, table in enumerate(page.tables, start=1):
                chunks.append(
                    Chunk(
                        chunk_id=f"{prefix}_t{table_index}",
                        doc_id=page.doc_id,
                        pages=[page.page],
                        text=table,
                        chunk_type="table",
                    )
                )
            text_parts = _split_text(
                page.text,
                self.settings.chunk_size,
                self.settings.chunk_overlap,
            )
            for text_index, part in enumerate(text_parts, start=1):
                chunks.append(
                    Chunk(
                        chunk_id=f"{prefix}_c{text_index}",
                        doc_id=page.doc_id,
                        pages=[page.page],
                        text=part,
                        chunk_type="text",
                    )
                )
        return [chunk.model_dump() for chunk in chunks]

    def ingest(self, paths: list[str]) -> list[dict]:
        """Parse, chunk, embed and index the full corpus."""
        with Timer() as timer:
            all_chunks: list[Chunk] = []
            for path in paths:
                parsed = self.parse(path)
                all_chunks.extend(
                    Chunk.model_validate(item) for item in self.chunk(parsed)
                )
            embeddings = self.embedder.encode_documents(
                [chunk.text for chunk in all_chunks]
            )
            self.vector_store.build(all_chunks, embeddings)
            self._persist_pages()
        REGISTRY.record_operation("ingestion", timer.elapsed)
        logger.info(
            "Ingested %s chunks in %.2fs",
            len(all_chunks),
            timer.elapsed,
        )
        return [chunk.model_dump() for chunk in all_chunks]

    def load_or_ingest(self) -> list[dict]:
        """Reuse a cached index when it exists, otherwise ingest PDFs."""
        if self.vector_store.load() and self._load_pages():
            logger.info("Loaded cached index with %s chunks", self.vector_store.size)
            return [chunk.model_dump() for chunk in self.vector_store.chunks]
        paths = [
            str(self.catalog.pdf_path(record.doc_id))
            for record in self.catalog.list_documents()
        ]
        return self.ingest(paths)

    def get_page(self, doc_id: str, page: int) -> PageContent | None:
        return self.pages.get((doc_id, page))

    def get_pages(self, doc_id: str, pages: list[int]) -> list[dict]:
        results: list[dict] = []
        record = self.catalog.get(doc_id)
        for page_number in pages:
            content = self.get_page(doc_id, page_number)
            if content is None:
                continue
            body = content.text
            if content.tables:
                body = body + "\n\n" + "\n\n".join(content.tables)
            results.append(
                {
                    "doc_id": doc_id,
                    "title": record.title,
                    "period": record.period_label,
                    "page": page_number,
                    "text": body,
                }
            )
        return results

    def full_document_text(self, doc_id: str) -> str:
        record = self.catalog.get(doc_id)
        parts = [
            f"# {record.title}",
        ]
        for page_number in range(1, record.page_count + 1):
            content = self.get_page(doc_id, page_number)
            if content is None:
                continue
            parts.append(f"\n## Page {page_number}\n{content.text}")
            for table in content.tables:
                parts.append(table)
        return "\n".join(parts)

    def _persist_pages(self) -> None:
        path = self.settings.index_dir / "pages.json"
        payload = [page.model_dump() for page in self.pages.values()]
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _load_pages(self) -> bool:
        path = self.settings.index_dir / "pages.json"
        if not path.exists():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.pages = {}
        for item in payload:
            page = PageContent.model_validate(item)
            self.pages[(page.doc_id, page.page)] = page
        return True
