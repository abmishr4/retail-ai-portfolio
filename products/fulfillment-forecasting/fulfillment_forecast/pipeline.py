import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd

from demand_forecast.features import calendar
from demand_forecast.models import fit, predict
from retail_core import db

OUT = db.artifacts_dir() / "fulfillment-forecast"
DAY = pd.Timedelta(days=1)


def inputs():
    stores = db.query("select store_id,store_name,region,size_tier,open_date,close_date from dim_store").set_index("store_id")
    stores.index = stores.index.astype(str)
    for field in ["open_date", "close_date"]:
        stores[field] = pd.to_datetime(stores[field])
    stores["size"] = stores.size_tier.map({"small": 0.75, "medium": 1.0, "large": 1.25})
    data = db.query(
        """select ship_date,ship_node,sum(fulfilled_units) units from fact_shipment_lines
        where ship_date<=? group by 1,2""",
        [db.as_of_date()],
    )
    nodes = data.pivot(index="ship_date", columns="ship_node", values="units")
    nodes.index = pd.to_datetime(nodes.index)
    nodes = nodes.asfreq("D").fillna(0)
    nodes.columns = nodes.columns.astype(str)
    regions = stores.region.to_dict() | {"901": "DC East", "902": "DC West", "950": "Vendor"}
    totals = nodes.T.groupby(regions).sum().T
    return stores, nodes.reindex(columns=stores.index, fill_value=0), totals


def sales_feature(dates, cut):
    path = db.artifacts_dir() / "demand-forecast/forecast_total_daily.parquet"
    if path.exists():
        data = pd.read_parquet(path).set_index("date").reindex(dates)
        future = "forecast_sales" if cut == pd.Timestamp(db.as_of_date()) else "backtest_sales"
        if future in data and data.loc[dates > cut, future].notna().all():
            return data.actual_sales.where(dates <= cut, data[future])
    logging.warning("Demand vintage unavailable, using seasonal-naive sales")
    sales = db.query(
        "select order_date,sum(sales) sales from fact_order_lines where order_date<=? group by 1", [cut.date()]
    )
    sales.index = pd.to_datetime(sales.order_date)
    y = sales.sales.reindex(dates)
    return y.fillna(y.shift(364))


def maturity(stores, cut):
    s = stores[(stores.open_date <= cut) & (stores.close_date.isna() | (stores.close_date > cut))].copy()
    s["age"] = (cut - s.open_date).dt.days
    s["method"] = np.where(s.age < 365, "gated_profile", "stack")
    return s


def run_series(y, known, stores=None):
    # Each block uses only lags available before the first day of the block.
    n = len(y)
    ids = y.columns
    m = len(ids)
    history = np.vstack([y.values, np.zeros((56, m))])

    def design(start, end):
        dates = known.index[start:end]
        x = known.iloc[start:end].loc[dates.repeat(m)].copy()
        for lag in (7, 14, 28, 364):
            x[f"lag{lag}"] = history[start - lag : end - lag].ravel()
        for w in (7, 28):
            window = history[start - 6 - w : end - 7]
            x[f"mean{w}"] = np.lib.stride_tricks.sliding_window_view(window, w, axis=0).mean(-1).ravel()
        if stores is not None:
            s = stores.loc[ids]
            x["age"] = (x.index - pd.to_datetime(np.tile(s.open_date.values, len(dates)))).days
            x["size"] = np.tile(s["size"], len(dates))
            x["region"] = np.tile(pd.factorize(s.region)[0], len(dates))
            x["store"] = np.tile(ids.astype(int), len(dates))
        return x

    x = design(364, n)
    target = history[364:n].ravel()
    if stores is not None:
        # Stratify training across stores and weekdays while bounding forest cost.
        keep = (x.age >= 365) & ((np.arange(len(x)) // m + np.arange(len(x)) % m) % 5 == 0)
        x, target = x[keep], target[keep]
    # Seasonality is strong at aggregate levels. Include the same weekday
    # last year as a linear input so trees need not extrapolate peaks.
    models = fit(x, target, x.lag364 if stores is None else None)
    for start in range(n, n + 56, 7):
        block = design(start, start + 7)
        history[start : start + 7] = predict(models, block, block.lag364 if stores is None else None)[:, -1].reshape(
            7, m
        )
    return pd.DataFrame(history[n:], index=known.index[n:], columns=ids)


def reconcile(raw, regions, stores):
    for region, g in stores.groupby("region"):
        ids = g.index
        mature = g[g.method == "stack"].index
        profile = raw[mature].mean(axis=1) if len(mature) else regions[region] / len(g)
        for key, row in g[g.method == "gated_profile"].iterrows():
            ramp = np.minimum(1, 0.4 + 0.6 * (row.age + np.arange(1, 57)) / 365)
            raw[key] = profile * row["size"] * ramp
        weights = raw[ids].div(raw[ids].sum(axis=1).replace(0, np.nan), axis=0).fillna(1 / len(ids))
        raw[ids] = weights.mul(regions[region], axis=0)
    return raw


def issue(stores, nodes, regions, cut):
    dates = pd.date_range(nodes.index.min(), cut + 56 * DAY)
    known = calendar().loc[dates].copy()
    known["sales"] = sales_feature(dates, cut)
    active = maturity(stores, cut)
    chain = regions.sum(axis=1).to_frame("Chain")
    reg = pd.concat([run_series(regions.loc[:cut, [r]], known) for r in regions], axis=1)
    raw = run_series(nodes.loc[:cut, active[active.method == "stack"].index], known, active)
    store = reconcile(raw, reg, active)
    frames = []
    for level, pred, hist in [
        ("chain", run_series(chain.loc[:cut], known), chain),
        ("region", reg, regions),
        ("store", store, nodes),
    ]:
        for key in pred:
            frames.append(
                pd.DataFrame(
                    dict(
                        date=pred.index,
                        level=level,
                        series_id=key,
                        method=active.at[key, "method"] if level == "store" else "stack",
                        forecast=pred[key],
                        naive=hist[key].reindex(pred.index - 364 * DAY).values,
                        actual=hist[key].reindex(pred.index).values,
                    )
                )
            )
    return pd.concat(frames, ignore_index=True), active


def run():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    args = inputs()
    cut = pd.Timestamp(db.as_of_date())
    bt, _ = issue(*args, cut - 56 * DAY)
    daily, active = issue(*args, cut)
    board = []
    for level, g in bt.groupby("level"):
        board.append(
            dict(
                level=level,
                **{
                    name: (g[col] - g.actual).abs().sum() / g.actual.sum()
                    for name, col in [("naive", "naive"), ("stack", "forecast")]
                },
            )
        )
    widths = (bt.forecast - bt.actual).abs().groupby(bt.series_id).quantile(0.9)
    width = daily.series_id.map(widths).fillna(daily.forecast)
    daily["lower"] = (daily.forecast - width).clip(lower=0)
    daily["upper"] = daily.forecast + width
    daily.drop(columns=["actual", "naive"]).to_parquet(OUT / "forecast.parquet")
    active.rename_axis("series_id").reset_index().to_parquet(OUT / "stores.parquet")
    bt.to_parquet(OUT / "backtest.parquet")
    (OUT / "leaderboard.json").write_text(json.dumps(board))
    (OUT / "metrics.json").write_text(
        json.dumps(dict(seconds=perf_counter() - start, as_of=str(cut.date()), wape=board))
    )
    print(board)
