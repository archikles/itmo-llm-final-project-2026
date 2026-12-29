from pathlib import Path

from finance_agent.catalog import DocumentCatalog
from finance_agent.config import Settings
from finance_agent.rag.embedder import Embedder
from finance_agent.rag.ingestor import Ingestor
from finance_agent.rag.store import HybridStore


def test_catalog_lists_five_reports() -> None:
    catalog = DocumentCatalog.from_json(Path("data/documents.json"), Path("data"))
    records = catalog.list_documents()
    assert len(records) == 5
    assert catalog.get("ULTA_2023_Q1").page_count == 42
    assert catalog.resolve("Q1_2023").doc_id == "ULTA_2023_Q1"
    assert catalog.resolve("Q32023").doc_id == "ULTA_2023_Q3"
    assert catalog.resolve("2024-Q2").doc_id == "ULTA_2024_Q2"


def test_parse_keeps_page_numbers(tmp_path: Path) -> None:
    settings = Settings(index_dir=tmp_path, checkpoint_path=tmp_path / "c.sqlite")
    catalog = DocumentCatalog.from_json(Path("data/documents.json"), Path("data"))
    store = HybridStore(tmp_path)
    ingestor = Ingestor(Embedder(settings.embedding_model), store, catalog, settings)
    pages = ingestor.parse("data/ULTA_2023_Q1.pdf")
    assert pages[0]["page"] == 1
    assert pages[3]["page"] == 4
    assert "Operating income" in pages[3]["text"] or pages[3]["tables"]
    chunks = ingestor.chunk(pages[:4])
    assert chunks
    assert all(chunk["pages"][0] >= 1 for chunk in chunks)
