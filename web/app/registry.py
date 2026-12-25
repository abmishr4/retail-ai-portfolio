"""The product suite. A product goes live by providing `<package>.api:router` (FastAPI APIRouter)
and `<package>/static/index.html`; until then the hub shows it as 'in build'."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Product:
    slug: str            # URL prefix: /<slug>/
    package: str         # importable package inside products/<folder>/
    folder: str
    title: str
    tagline: str
    kind: str            # Agent | Recommender | Ranking | Forecasting | Analytics
    production: str      # what the production system did (generic, no employer detail)
    highlights: list[str] = field(default_factory=list)
    stack: list[str] = field(default_factory=list)
    nav: str = ""        # short label for the suite nav
    live: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


PRODUCTS: list[Product] = [
    Product(
        "analyst", "analyst_agent", "retail-analyst-agent", "Retail Analyst Agent",
        "Ask a business question in plain English and get an executive-ready answer: charts, drivers and the reasoning shown.",
        "Agent",
        "Rebuilt from a production conversational analytics platform for merchants and executives, covering omnichannel sales, marketing funnel, pricing mix and fulfillment.",
        ["Intent router and fiscal-aware date resolver", "Domain sub-agents with comp-tree (AOV / AUR / UPT) and key-driver analysis",
         "Validator that checks totals add up and traces any LLM-written number", "Streaming answers with chart cards and a visible reasoning trace"],
        ["FastAPI", "DuckDB", "Gemini (optional)", "Plotly"],
    ),
    Product(
        "also-bought", "also_bought", "also-bought-recs", "Also-Bought Recommendations",
        "Product-page recommendations from basket co-occurrence, with a separate business-rules layer and honest reason codes.",
        "Recommender",
        "Rebuilt from a production product-page recommendation engine that ranked a fixed set of complementary products for every sellable style.",
        ["Confidence, lift and support from baskets", "Eligibility, inventory and price-ceiling rules applied after scoring",
         "Labeled fallbacks for full catalog coverage", "Evaluated against planted product affinities"],
        ["Python", "DuckDB", "Batch pipeline"],
    ),
    Product(
        "next-purchase", "next_purchase", "next-purchase-recs", "Next-Purchase Recommendations",
        "Per-customer recommendations across buy-again, complement and upgrade intents, gated for safety and deduplicated.",
        "Recommender",
        "Rebuilt from a production customer-level personalization engine serving multi-intent recommendations to loyalty members.",
        ["Buy-again cadence detection", "Complements from the also-bought graph", "Good → better → best upgrade paths",
         "Point-in-time backtest (no leakage)"],
        ["Python", "DuckDB", "Batch pipeline"],
    ),
    Product(
        "category-search", "catsearch_rank", "category-search-ranking", "Category & Search Ranking",
        "Ranks browse categories in a multi-parent taxonomy and routes search terms, typos and model numbers to the right landing page.",
        "Ranking",
        "Rebuilt from a production e-commerce engine that ordered navigation tiles and redirected site searches to destination pages.",
        ["Multi-signal ranking over a DAG without double counting", "Search-term → category routing with graded confidence",
         "Optional LLM audit with deterministic fallback", "QA gates before publishing"],
        ["Python", "DuckDB", "Gemini (optional)"],
    ),
    Product(
        "demand-forecast", "demand_forecast", "demand-forecasting", "Demand Forecasting",
        "Daily division-level sales forecast with a stacked ensemble, then split to classes with peak-week and weeks-of-supply flags.",
        "Forecasting",
        "Rebuilt from a production family of daily sales forecasting models (AutoML baselines and custom ensembles) and the class-level planning report built on them.",
        ["Baseline vs. stacked ensemble with out-of-fold meta-learner", "Backtest leaderboard and feature attribution",
         "Class split, peak weeks, weeks of supply", "Comparison with plan and last year"],
        ["scikit-learn", "XGBoost", "DuckDB"],
    ),
    Product(
        "fulfillment-forecast", "fulfillment_forecast", "fulfillment-forecasting", "Fulfillment Forecasting",
        "Forecasts online shipment volume at chain, region and store levels, with maturity gating for new stores.",
        "Forecasting",
        "Rebuilt from a production multi-level fulfillment forecasting engine used for staffing and transportation planning.",
        ["Chain / region / store hierarchy", "New-store maturity gating", "Uses the demand forecast as a feature",
         "Stacked ensemble with backtests"],
        ["scikit-learn", "XGBoost", "DuckDB"],
    ),
    Product(
        "analytics", "analytics_sql", "retail-analytics-sql", "Retail Analytics Reports",
        "SQL reporting suite: daily scorecard, online assortment gaps and missed sales, short-picks and fulfillment allocation.",
        "Analytics",
        "Rebuilt from a set of production scheduled SQL reports feeding executive and operations dashboards.",
        ["TY vs LY daily scorecard on a 4-5-4 calendar", "Store-vs-online assortment gap with missed-sales estimate",
         "Short-pick hot spots by store and item", "Allocated vs fulfilled units"],
        ["SQL", "DuckDB", "Plotly"],
    ),
]

NAV = {"analyst": "Analyst Agent", "also-bought": "Also-Bought", "next-purchase": "Next Purchase", "category-search": "Category & Search",
       "demand-forecast": "Demand", "fulfillment-forecast": "Fulfillment", "analytics": "Reports"}
for _p in PRODUCTS:
    _p.nav = NAV.get(_p.slug, _p.title)
