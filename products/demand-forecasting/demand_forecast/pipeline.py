import json
from time import perf_counter

import pandas as pd

from retail_core import db

from .class_split import split
from .discount import fit
from .features import calendar, promotions
from .models import forecast

OUT = db.artifacts_dir() / "demand-forecast"


WINDOW = 56
FOLDS = 3


def evaluate(x, y):
    history = y.iloc[:-WINDOW]
    errors = []
    for offset in range(FOLDS, 0, -1):
        train = history.iloc[:-offset * WINDOW]
        pred, _ = forecast(x, train, WINDOW)
        errors.append(pred.sub(history.loc[pred.index], axis=0).abs())
    scores = pd.concat(errors).sum() / history.tail(FOLDS * WINDOW).sum()
    winner = scores.idxmin()
    test, _ = forecast(x, history, WINDOW)
    return winner, scores, test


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
        winner, scores, bt = evaluate(x, y)
        pred, importance[division] = forecast(x, y, 120)
        for model in bt:
            error = bt[model] - y.tail(56)
            board.append(
                dict(
                    division=division,
                    model=model,
                    selection_wape=scores[model],
                    published=model == winner,
                    folds=FOLDS,
                    days=WINDOW,
                    wape=error.abs().sum() / y.tail(56).sum(),
                    mape=(error.abs() / y.tail(56)).mean(),
                    bias=error.sum() / y.tail(56).sum(),
                )
            )
        width = (bt[winner] - y.tail(56)).abs().quantile(0.9)
        future.append(
            pd.DataFrame(
                dict(
                    date=pred.index,
                    division=division,
                    model=winner,
                    forecast=pred[winner],
                    lower=(pred[winner] - width).clip(lower=0),
                    upper=pred[winner] + width,
                )
            )
        )
        tests.append(bt.assign(published=bt[winner], date=bt.index, actual=y.tail(56), division=division))
    daily = pd.concat(future, ignore_index=True)
    test = pd.concat(tests, ignore_index=True)
    daily.to_parquet(OUT / "forecast_daily.parquet")
    test.to_parquet(OUT / "backtest.parquet")
    classes = split(daily)
    classes.to_parquet(OUT / "class_weekly.parquet", index=False)
    classes[classes.week_end <= daily.date.min() + pd.Timedelta(days=27)].to_parquet(OUT / "class_next4wk.parquet", index=False)
    fit(OUT)
    total = pd.concat(
        [
            sales.groupby("date").actual.sum().rename("actual_sales"),
            daily.groupby("date").forecast.sum().rename("forecast_sales"),
            test.groupby("date")["published"].sum().rename("backtest_sales"),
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
