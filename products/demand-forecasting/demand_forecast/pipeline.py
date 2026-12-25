import json
from time import perf_counter

import pandas as pd

from retail_core import db

from .class_split import split
from .features import calendar, promotions
from .models import forecast

OUT = db.artifacts_dir() / "demand-forecast"


def run():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    sales = db.query(
        """select order_date as date,division_name division,sum(sales) actual
    from fact_order_lines join dim_class using(class_id) where order_date<=?
    group by 1,2 order by 1""",
        [db.as_of_date()],
    )
    sales.date = pd.to_datetime(sales.date)
    board = []
    importance = {}
    future = []
    tests = []
    for division, g in sales.groupby("division"):
        y = g.set_index("date").actual
        x = promotions(calendar(), division)
        bt, _ = forecast(x, y.iloc[:-56], 56)
        pred, importance[division] = forecast(x, y, 120)
        for model in bt:
            error = bt[model] - y.tail(56)
            board.append(
                dict(
                    division=division,
                    model=model,
                    wape=error.abs().sum() / y.tail(56).sum(),
                    mape=(error.abs() / y.tail(56)).mean(),
                    bias=error.sum() / y.tail(56).sum(),
                )
            )
        width = (bt["stack"] - y.tail(56)).abs().quantile(0.9)
        future.append(
            pd.DataFrame(
                dict(
                    date=pred.index,
                    division=division,
                    model="stack",
                    forecast=pred["stack"],
                    lower=(pred["stack"] - width).clip(lower=0),
                    upper=pred["stack"] + width,
                )
            )
        )
        tests.append(bt.assign(date=bt.index, actual=y.tail(56), division=division))
    daily = pd.concat(future, ignore_index=True)
    test = pd.concat(tests, ignore_index=True)
    daily.to_parquet(OUT / "forecast_daily.parquet")
    test.to_parquet(OUT / "backtest.parquet")
    split(daily).to_parquet(OUT / "class_next4wk.parquet", index=False)
    total = pd.concat(
        [
            sales.groupby("date").actual.sum().rename("actual_sales"),
            daily.groupby("date").forecast.sum().rename("forecast_sales"),
            test.groupby("date")["stack"].sum().rename("backtest_sales"),
        ],
        axis=1,
    )
    total.reset_index().to_parquet(OUT / "forecast_total_daily.parquet")
    for name, value in dict(
        leaderboard=board,
        feature_importance=importance,
        metrics=dict(seconds=perf_counter() - start, as_of=str(db.as_of_date())),
    ).items():
        (OUT / f"{name}.json").write_text(json.dumps(value, default=float))
