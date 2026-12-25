# Agent guide: retail-ai-portfolio

Read this file, `packages/retail_sim/SCHEMA.md` and your product's `products/<folder>/SPEC.md`. Together they are everything you need. Don't explore beyond them unless a test fails.

## What this repo is
Public, demo-scale rebuilds of production retail AI systems, all running on one **synthetic** retailer. A recruiter or engineer should be able to open the live demo, read the code and see production-grade thinking: correct metrics, clean layering, evaluation and a polished UI.

## Hard rules
1. **Never read, open or search anything outside this repo.** In particular, never touch any folder of the author's previous work. Specs are the only source.
2. **Everything is fictional.** Never invent or mention real retailers, competitors, people or internal system names. Use generic language: "a production system I built", never a company name. Don't add product categories beyond the synthetic catalog.
3. **No secrets.** API keys come from environment variables only (`GEMINI_API_KEY`). Run `python tools/leak_scan.py` before finishing; it must print `clean`.
4. **Use the as-of date** (`retail_core.db.as_of_date()`, 2026-11-28) as "today". Never use the system clock for business logic.
5. **The LLM is optional.** Any Gemini call goes through `retail_core.llm.generate(prompt, fallback=...)`. Products must work fully with no key.
6. **Don't edit shared code** (`packages/`, `web/`, `tools/`, `AGENTS.md`) unless your spec says so. If you need a shared change, write it under "Requests for shared changes" in your final report.
7. **Products must not read `data/ground_truth.json` at run time.** Only `tests/` and `eval` code may use it.

## Layout and contract for each product
```
products/<folder>/
  SPEC.md            what to build (given)
  README.md          you write it: problem, approach, architecture (mermaid), design decisions, evaluation results, limits, "what the production version did differently"
  <package>/
    __init__.py
    api.py           router = fastapi.APIRouter(); JSON endpoints, mounted at /api/<slug>/
    pipeline.py      optional: def run() -> None; batch job writing artifacts/<slug>/ (parquet/json). Must be idempotent.
    static/index.html  the product UI, served at /<slug>/
    ...modules
  tests/test_*.py    pytest. Fast (< 20 s total per product). Include an evaluation test against ground truth with a threshold.
```
The hub (`web/app/main.py`) auto-mounts `api.router` and `static/` when they exist. Pipelines are run by `tools/run_pipelines.py` (dependency order is in that file).

## Shared building blocks (use them, don't re-implement)
- `retail_core.db`: `query(sql, params) -> DataFrame`, `scalar(sql, params)`, `connect()` (every table is a view), `as_of_date()`, `artifacts_dir()`, `data_dir()`.
- `retail_core.fiscal`: `resolve("ytd" | "mtd" | "qtd" | "wtd" | "last_week" | "last_n_weeks" | "last_n_days" | "last_month" | "yesterday", n=)` returns a `Period` (start, end, ly_start, ly_end, label). LY = the same weekday 364 days back.
- `retail_core.formatting`: `money`, `count`, `pct`, `change`, `bps`, `ratio`, `yoy`. Use these for every number shown in a UI or narrative.
- `retail_core.llm.generate(prompt, fallback, system=, as_json=, ip=)` returns `LLMResult(value, used_llm, reason)`.
- UI: `web/static/css/theme.css` (tokens, `.card`, `.tiles`, `.tile`, `table.data`, `.badge`, `.pill`, `.btn`, `.callout`, `.chart`) and `web/static/js/ui.js` (`UI.init()`, `UI.api`, `UI.fmt.*`, `UI.tiles([...])`, `UI.table(cols, rows)`, `UI.plot(el, traces, layout)`). Load Plotly from `https://cdn.plot.ly/plotly-2.35.2.min.js`.

Product page skeleton:
```html
<link rel="stylesheet" href="/static/css/theme.css">
<div id="suite-nav" data-active="<slug>"></div>
<main class="wrap"> ... </main>
<script src="/static/js/ui.js"></script><script>UI.init(); /* fetch /api/<slug>/... */</script>
```

## Commands (Windows: run from repo root with the venv)
```
python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt
set PYTHONPATH=packages/retail_sim;packages/retail_core;web;products/<folder>   (bash: export, with ':' separators)
python -m retail_sim --out data          # once; about 15 s; deterministic
python tools/run_pipelines.py <package>  # your pipeline only
python -m pytest products/<folder>
python -m uvicorn app.main:app --app-dir web --port 8000   # then open http://localhost:8000/<slug>/
ruff check . && python tools/leak_scan.py
```
`pyproject.toml` already puts every package on the pytest path.

## Gotchas
- **DuckDB 2.x:** relation objects have no `fetchone()`. Use `con.execute(sql).fetchone()` or `retail_core.db.scalar()`.
- **pandas 3.x:** use `.dt.day_of_year` / `.day_of_week`, not the deprecated `dayofyear` / `dayofweek`.
- Date columns in parquet are DATE. Compare with `datetime.date` or SQL `DATE 'YYYY-MM-DD'` literals.
- `store_id` and `customer_id` are nullable (online orders have no store; guests have no customer).
- Ratios (AOV, AUR, UPT, GM%, conversion) are always ratios of sums.

## Definition of done
- `pytest products/<folder>` passes, including the ground-truth evaluation test.
- `ruff check .` and `python tools/leak_scan.py` are clean.
- The pipeline runs in under 3 minutes on a laptop at full data scale.
- The page loads at `/<slug>/` with no console errors, in light and dark themes, at 1280 px and 390 px wide.
- README written. The final report lists: files added, evaluation numbers, known limits, requests for shared changes.
