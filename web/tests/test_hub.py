from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_meta():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["as_of_date"] == "2026-11-28"
    assert len(r.json()["live"]) == 7
    m = client.get("/api/meta").json()
    assert m["rows"]["fact_order_lines"] > 0
    assert m["stats"]["stores"] == 60


def test_warm_start(monkeypatch):
    monkeypatch.setenv("WARM_START", "1")
    with TestClient(app) as c:  # entering the context runs startup
        assert c.get("/healthz").status_code == 200
    from analyst_agent import data
    assert data._con is not None


def test_products_and_landing():
    p = client.get("/api/products").json()
    assert len(p) == 7 and {x["slug"] for x in p} >= {"analyst", "also-bought", "demand-forecast"}
    html = client.get("/").text
    assert "Retail AI Portfolio" in html
    assert client.get("/static/css/theme.css").status_code == 200
