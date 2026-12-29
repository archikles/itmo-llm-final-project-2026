from fastapi.testclient import TestClient

from finance_agent.app.app import app


def test_health_and_documents() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["documents"] == 5
        assert payload["chunks"] > 0

        documents = client.get("/documents")
        assert documents.status_code == 200
        items = documents.json()
        assert len(items) == 5
        assert items[0]["doc_id"].startswith("ULTA_")

        pdf = client.get("/documents/ULTA_2023_Q1/pdf")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"

        missing = client.get("/documents/UNKNOWN/pdf")
        assert missing.status_code == 404


def test_index_page() -> None:
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Чат по отчётам Ulta Beauty" in response.text
        assert "Новый чат" in response.text
        assert "Отправить" in response.text
