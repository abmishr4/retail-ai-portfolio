import json
from pathlib import Path
from time import perf_counter

from retail_core import db

from . import takeaways
from .assortment import examples

OUT = db.artifacts_dir() / "analytics"
REPORTS = {
    "scorecard": "Fiscal sales and digital performance",
    "assortment-gaps": "Stocked items missing online",
    "short-picks": "Store allocation exceptions",
    "allocation": "Weekly fulfillment mix",
}


def sql(report):
    return (Path(__file__).parent / "sql" / f"{report}.sql").read_text()


def run():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    results = {}
    checks = {}
    for name in REPORTS:
        df = db.query(sql(name), {"as_of": db.as_of_date()})
        counts[name] = len(df)
        units = [
            c for c in ["online_units", "allocated", "fulfilled", "short_units", "inventory_short", "stock"] if c in df
        ]
        checks[name + "_nonnegative"] = bool((df[units] >= 0).all().all())
        if name == "scorecard":
            totals = df[df.department_name.isna() & df.trend_date.isna()]
            coverage = totals.pivot(index="period", columns="vintage", values="days")
            checks["coverage"] = len(coverage) == 5 and bool((coverage.TY == coverage.LY).all())
            for r in totals.itertuples():
                actual = db.scalar(
                    """select sum(sales) from fact_order_lines where
                order_date between ? and ?""",
                    [r.first_day, r.last_day],
                )
                checks[r.period + "_" + r.vintage] = bool(round(actual * 100) == round(r.enterprise * 100))
        results[name] = df
        df.to_parquet(OUT / f"{name}.parquet", index=False)
    (OUT / "takeaways.json").write_text(json.dumps(takeaways.build(results["assortment-gaps"], results["short-picks"])))
    example = examples.build()
    (OUT / "assortment-example.json").write_text(json.dumps(example))
    metrics = dict(rows=counts, checks=checks, seconds=perf_counter() - start)
    (OUT / "metrics.json").write_text(json.dumps(metrics))
    print(metrics)
    if not all(checks.values()):
        raise ValueError("Report checks failed")
