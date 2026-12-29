"""Portfolio hub: one FastAPI app serving every product."""
from __future__ import annotations

import importlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from site_mode import Pages, page, unlisted
from starlette.datastructures import MutableHeaders

from ask_me.api import router as ask_me
from retail_core import db, questions
from retail_core.privacy import masked

from .browsers import router as browsers
from .guard import Guard
from .registry import PRODUCTS

log = logging.getLogger("hub")
logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
for name in ("ask_me", "analyst"):   # why a saved or rules answer was used. What visitors ask is kept only by retail_core.questions
    logging.getLogger(name).setLevel(logging.INFO)
WEB = Path(__file__).resolve().parents[1]
REPO = WEB.parent



@asynccontextmanager
async def lifespan(_: FastAPI):
    """With WARM_START=1, products build their in-memory tables before the first visitor arrives."""
    if os.environ.get("WARM_START") == "1":
        for p in PRODUCTS:
            if p.live:
                warm = getattr(importlib.import_module(f"{p.package}.api"), "warm", None)
                if warm:
                    warm()
    yield


class FreshFiles:
    """Browsers check that pages, styles and scripts are current before reusing them. Otherwise a visitor who
    came before an update can get new scripts with old styles. Unchanged files answer 304, so this costs little."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def tagged(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("Cache-Control", "max-age=86400" if scope["path"].endswith(".webp") else "no-cache")
                if (to := unquote(headers.get("location", ""))) != masked(to):   # /work?email=... goes to /work/ without repeating it
                    headers["location"] = headers["location"].partition("?")[0]
                if unlisted():
                    headers["X-Robots-Tag"] = "noindex"
            await send(message)
        await self.app(scope, receive, tagged if scope["type"] == "http" else send)


PUBLIC = bool(os.getenv("K_SERVICE"))   # set by Cloud Run; the API browser is for developers only
app = FastAPI(title="Retail AI Portfolio", version="2.0.0", docs_url=None if PUBLIC else "/api/docs",
              openapi_url=None if PUBLIC else "/openapi.json", redoc_url=None, lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(FreshFiles)
# Added last, so it runs first. The pages are read once: restart the server after editing a page's script.
app.add_middleware(Guard, pages=[WEB / "static" / "about-data.html", WEB / "static" / "index.html", WEB / "static" / "work.html", *(REPO / "products" / p.folder / p.package / "static" / "index.html" for p in PRODUCTS)])
app.mount("/static", Pages(directory=WEB / "static"), name="static")


def _mount_products() -> None:
    for p in PRODUCTS:
        try:
            api = importlib.import_module(f"{p.package}.api")
        except ModuleNotFoundError as e:
            if p.package not in str(e):
                log.exception("product %s failed to import", p.slug)
            continue
        app.include_router(api.router, prefix=f"/api/{p.slug}", tags=[p.title])
        static = REPO / "products" / p.folder / p.package / "static"
        if (static / "index.html").exists():
            app.mount(f"/{p.slug}", Pages(directory=static, html=True), name=p.slug)
            p.live = True


_mount_products()
app.include_router(ask_me, prefix="/api/me", tags=["Ask Abhishek"])


@app.exception_handler(RequestValidationError)
async def invalid(_, __):
    """Say no without repeating the input back."""
    return JSONResponse({"detail": "That request isn't valid."}, 422)


@app.get("/health")  # Cloud Run reserves some paths ending in "z"
@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"ok": True, "as_of_date": db.as_of_date().isoformat(), "live": [p.slug for p in PRODUCTS if p.live]}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(WEB / "static" / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/products")
def products():
    return [p.as_dict() for p in PRODUCTS]


@app.get("/api/meta")
def meta():
    m = db.manifest()
    stats = db.query("""
        select count(distinct style_id) styles, count(*) skus,
               (select count(*) from dim_store) stores, (select count(*) from dim_customer) customers,
               (select sum(sales) from fact_order_lines l join dim_calendar c on c.date = l.order_date
                  where c.fiscal_year = (select max(fiscal_year) - 1 from dim_calendar
                                         where date <= (select max(order_date) from fact_order_lines))) last_fy_sales
        from dim_product""").iloc[0].to_dict()
    return JSONResponse({"as_of_date": m["as_of_date"], "rows": m["rows"],
                         "stats": {k: float(v) for k, v in stats.items()}})


app.include_router(browsers)


@app.get("/about-data/", response_class=HTMLResponse)
def about_data(request: Request):
    return page(WEB / "static" / "about-data.html", remembered=bool(questions.remembered(request)))


@app.get("/work/", response_class=HTMLResponse)
def work():
    return page(WEB / "static" / "work.html")


@app.head("/", include_in_schema=False)   # link previews and uptime checks ask for this
@app.get("/", response_class=HTMLResponse)
def landing():
    return page(WEB / "static" / "index.html")
