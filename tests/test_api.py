from fastapi.testclient import TestClient

from rag.api import app


def test_health_and_query():
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["chunks"] == 128
        r = client.post("/query", json={"question": "What was the total revenue of Brightwave Systems in 2024?"})
        body = r.json()
        assert r.status_code == 200
        assert body["sources"][0]["company"] == "Brightwave Systems"
        assert "revenue" in body["answer"].lower()


def test_bad_request_rejected():
    with TestClient(app) as client:
        assert client.post("/query", json={"question": "hi", "top_k": 99}).status_code == 422
