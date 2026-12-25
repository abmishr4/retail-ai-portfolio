from typing import Annotated

import pandas as pd
from fastapi import Query

from retail_core import db

from .pipeline import OUT


def same_region_spares(plan):
    regions = plan.loc[plan.extra > 0, "region"]
    spare = plan[(plan.extra < 0) & plan.region.isin(regions)]
    return spare.sort_values("extra").reset_index().to_dict("records")


def staffing(units_per_hour: Annotated[int, Query(ge=1, le=120)] = 30):
    stores = pd.read_parquet(OUT / "stores.parquet").set_index("series_id")
    daily = pd.read_parquet(OUT / "forecast.parquet")
    daily = daily[daily.level == "store"]
    cut = db.as_of_date()
    recent = (
        db.query(
            """select cast(ship_node as varchar) series_id, sum(fulfilled_units) units
        from fact_shipment_lines where ship_date between ?-27 and ? group by 1""",
            [cut, cut],
        )
        .set_index("series_id")
        .units
    )
    daily = daily[daily.date > pd.Timestamp(cut)]
    hours = daily.groupby("date").forecast.sum().head(28) / units_per_hour
    test = pd.read_parquet(OUT / "backtest.parquet", filters=[("level", "=", "store")])
    totals = test.groupby("date")[["actual", "forecast"]].sum()
    periods = []
    for days in (7, 28):
        end = pd.Timestamp(cut) + pd.Timedelta(days=days)
        units = daily[daily.date <= end].groupby("series_id").forecast.sum()
        plan = stores[["store_name", "region"]].copy()
        plan["hours"] = units / units_per_hour
        plan["usual"] = recent.reindex(plan.index, fill_value=0) * days / (28 * units_per_hour)
        plan["extra"] = plan.hours - plan.usual
        plan = plan.sort_values("extra", ascending=False)
        needs = plan.extra[plan.extra > 0]
        periods.append(
            dict(
                days=days,
                hours=float(plan.hours.sum()),
                usual=float(plan.usual.sum()),
                change=float(plan.hours.sum() / plan.usual.sum() - 1) if plan.usual.sum() else None,
                spare=same_region_spares(plan),
                count=len(needs),
                extra=float(needs.sum()),
                stores=plan.reset_index().to_dict("records"),
            )
        )
    return dict(
        combined_error=float((totals.forecast - totals.actual).abs().sum() / totals.actual.sum()),
        store_error=float((test.forecast - test.actual).abs().sum() / test.actual.sum()),
        daily=[dict(date=date.date().isoformat(), hours=float(value)) for date, value in hours.items()],
        peak=hours.idxmax().date().isoformat(),
        units_per_hour=units_per_hour,
        periods=periods,
    )
