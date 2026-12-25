from typing import Annotated

import pandas as pd
from fastapi import Query

from retail_core import db

from .pipeline import OUT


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
            dict(days=days, count=len(needs), extra=float(needs.sum()), stores=plan.reset_index().to_dict("records"))
        )
    return dict(units_per_hour=units_per_hour, periods=periods)
