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


def test_home_figures_match_the_products():
    """The home page shows figures as plain text, so they must agree with the published results."""
    html = client.get("/").text
    missing = client.get("/api/next-purchase/real").json()["retail"]["still_missing"]
    gaps = sum(r["missed_sales"] for r in client.get("/api/analytics/assortment-gaps").json()["summary"])
    basket = client.get("/api/also-bought/metrics").json()["basket"]["difference"]
    after = client.get("/api/category-search/metrics").json()["after_search"]
    at_risk = client.get("/api/demand-forecast/reorder").json()["risk"]
    week = client.get("/api/fulfillment-forecast/staffing").json()["periods"][0]
    more = week["hours"] / week["usual"] - 1
    for text in (f"£{missing / 1e3:.0f}K", f"${gaps / 1e3:.0f}K", f"${basket:.2f}", f"{after['unnamed_searches'] / after['searches']:.0%}", f"${at_risk / 1e3:.0f}K", f"+{more:.0%}"):
        assert f">{text}<" in html or f"{text}." in html, text


def test_every_product_is_linked_without_javascript():
    html = client.get("/").text
    assert all(f'href="/{p["slug"]}/"' in html for p in client.get("/api/products").json())
