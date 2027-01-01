import re
from pathlib import Path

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
    assert "Ask my AI about my work." in client.get("/").text
    assert client.get("/static/css/theme.css").status_code == 200


def test_home_figures_match_the_products():
    """The work page shows figures as plain text, so they must agree with the published results."""
    html = client.get("/work/").text
    missing = client.get("/api/next-purchase/opportunity").json()["outcomes"]["lost"]
    gaps = sum(r["missed_sales"] for r in client.get("/api/analytics/assortment-gaps").json()["summary"])
    basket = client.get("/api/also-bought/metrics").json()["basket"]["difference"]
    after = client.get("/api/category-search/metrics").json()["after_search"]
    at_risk = client.get("/api/demand-forecast/reorder").json()["risk"]
    week = client.get("/api/fulfillment-forecast/staffing").json()["periods"][0]
    more = week["hours"] / week["usual"] - 1
    for text in (f"${missing / 1e3:.0f}K", f"${gaps / 1e3:.0f}K", f"${basket:.2f}", f"{after['unnamed_searches'] / after['searches']:.0%}", f"${at_risk / 1e3:.0f}K", f"+{more:.0%}"):
        assert f">{text}<" in html or f"{text}." in html, text


def test_every_product_is_linked_without_javascript():
    html = client.get("/work/").text
    assert all(f'href="/{p["slug"]}/"' in html for p in client.get("/api/products").json())


def test_the_calls_i_made_match_the_products():
    html = client.get("/work/").text
    back = client.get("/api/next-purchase/metrics").json()["backtest"]
    also = client.get("/api/also-bought/metrics").json()["holdout"]
    for text in (f"{back['hit_rate_at_n']:.1%}<", f"list gets {back['popularity_baseline']:.1%}",
                 f"{also['hit_rate_at_n']:.1%} of the time", f"list gets {also['bestseller_baseline']:.1%}"):
        assert text in html, text
    board = client.get("/api/demand-forecast/leaderboard").json()
    error = {(r["division"], r["model"]): r["selection_wape"] for r in board}
    single = {r["division"]: r["model"] for r in board if r["published"]}
    wins = sum(m in ("boost", "forest") and error[d, m] < error[d, "stack"] for d, m in single.items())
    assert f">{wins} of {len(single)}<" in html


def test_every_product_type_has_a_picture():
    from retail_core import db
    script = client.get("/static/js/ui.js").text
    listed = set(script.split('PHOTOS = new Set("')[1].split('"')[0].split())
    types = {"-".join(c.lower().replace("&", "and").split()) for c in db.query("select distinct class_name from dim_product")["class_name"]}
    assert listed == types
    assert all(client.get(f"/static/img/products/{n}.webp").status_code == 200 for n in listed)


def test_an_update_never_mixes_old_styles_with_new_scripts():
    for path in ("/", "/also-bought/", "/static/css/theme.css", "/static/js/ui.js"):
        r = client.get(path)
        assert r.headers["cache-control"] == "no-cache", path
        if path != "/":  # the home page is sent whole each time
            assert client.get(path, headers={"If-None-Match": r.headers["etag"]}).status_code == 304, path
    assert "max-age" in client.get("/static/img/products/grills.webp").headers["cache-control"]


def test_the_site_does_not_link_to_the_code():
    """The resume and GitHub point here. This site, on its own, doesn't point back."""
    pages = ["/", "/work/", "/about-data/", "/static/js/ui.js", "/static/css/theme.css", *(f"/{p['slug']}/" for p in client.get("/api/products").json())]
    for page in pages:
        assert "github" not in client.get(page).text.lower(), page


def test_sample_data_disclosure():
    script = client.get("/static/js/ui.js").text
    assert "Rebuilt from my professional work using fictional data as of November 28, 2026. Working code and models, adaptable to other industries, data and platforms." in script
    assert 'href="/about-data/"' in script
    for path in ["/", "/work/", "/about-data/", *(f"/{p['slug']}/" for p in client.get("/api/products").json())]:
        page = client.get(path)
        assert page.status_code == 200
        assert 'id="suite-nav"' in page.text
        assert "£" not in page.text and "/real" not in page.text


def test_the_work_page_explains_the_demos_beside_them():
    """Its opening is about the person. What the demos are, and the link to the data, sit next to the demos, and no date is given."""
    html = client.get("/work/").text
    top, demos = html.split('<section id="try">')
    assert "fictional retailer and synthetic data" in demos and 'href="/about-data/"' in demos
    assert "November" not in top and "What my work delivered" in top
    assert 'active === "work" || active === "analyst" ? "" :' in client.get("/static/js/ui.js").text
    analyst = client.get("/analyst/").text   # the other page without the banner says it under its question box
    assert 'Fictional data · <a href="/about-data/">' in analyst and "public rebuild on fictional data" in analyst


def test_every_product_page_explains_itself_on_arrival():
    """Someone can land on a product page first. It must say what it is, without JavaScript, using approved results only."""
    root = Path(__file__).resolve().parents[2]
    facts = (root / "web/ask_me/facts.json").read_text(encoding="utf-8")
    for p in client.get("/api/products").json():
        html = client.get(f"/{p['slug']}/").text
        context = html.split('<div class="ctx">')[1].split("</div>")[0]
        assert "Working demo</p>" in html and html.index('class="ctx"') > html.index("<h1"), p["slug"]
        assert all(t in context for t in ("What it is:", "public rebuild on fictional data", "Beyond retail:")), p["slug"]
        for figure in re.findall(r"\$?\d[\d.]*(?:%|M\+|\+)?", context):
            assert figure in facts, (p["slug"], figure)


def test_site_carries_no_contact_details():
    """The addresses are settings (see site_mode.py), so the source must stay free of them."""
    root = Path(__file__).resolve().parents[2]
    files = [f for d in ("web/static", "products") for f in (root / d).rglob("*") if f.suffix in {".html", ".js"} and "static" in f.parts]
    assert len(files) >= 9
    for f in files:
        found = re.search(r"linkedin|github\.com|mailto:|tel:|[\w.+-]+@[\w-]+\.\w{2,}", f.read_text(encoding="utf-8"), re.I)
        assert not found, f"{f}: {found.group(0)}"
