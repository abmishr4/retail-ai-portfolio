import pandas as pd

from demand_forecast.api import forecast
from demand_forecast.features import features
from demand_forecast.pipeline import OUT


def test_ground_truth():
    b = pd.read_parquet(OUT / "backtest.parquet")
    errors = b[["stack", "naive"]].sub(b.actual, axis=0).abs().groupby(b.division).sum()
    assert (errors["stack"] < errors.naive).sum() >= 3
    assert len(forecast("Apparel")["actual"]) == 365


def test_causal():
    y = pd.Series(range(500))
    x = pd.DataFrame(index=y.index)
    before = features(x, y)
    y.iloc[400:] = -1
    pd.testing.assert_frame_equal(before.iloc[:401], features(x, y).iloc[:401])


def test_split():
    c = pd.read_parquet(OUT / "class_next4wk.parquet")
    d = pd.read_parquet(OUT / "forecast_daily.parquet")
    assert len(c) == 184
    for (division, end), g in c.groupby(["division", "week_end"]):
        total = d.loc[(d.division == division) & d.date.between(end - pd.Timedelta(days=6), end), "forecast"].sum()
        assert abs(g.forecast.sum() / total - 1) < 0.005


def test_selection_ignores_latest_window(monkeypatch):
    from demand_forecast import pipeline

    dates = pd.date_range("2023-01-01", periods=500)
    y = pd.Series(10, index=dates)
    calls = []

    def candidates(x, train, horizon):
        calls.append(len(train))
        return pd.DataFrame({"boost": 10, "forest": 200}, index=dates[len(train) : len(train) + horizon]), {}

    monkeypatch.setattr(pipeline, "forecast", candidates)
    winner, scores, _ = pipeline.evaluate(None, y)
    assert calls == [276, 332, 388, 444]
    y.iloc[-56:] = 200
    changed, new_scores, _ = pipeline.evaluate(None, y)
    assert winner == changed == "boost"
    pd.testing.assert_series_equal(scores, new_scores)


def test_publication():
    from demand_forecast.api import leaderboard

    daily = pd.read_parquet(OUT / "forecast_daily.parquet")
    board = pd.DataFrame(leaderboard())
    for division, group in board.groupby("division"):
        pick = group.loc[group.selection_wape.idxmin()]
        assert pick.published
        assert set(daily.loc[daily.division == division, "model"]) == {pick.model}


def test_reorder_from_inventory():
    import pytest

    from demand_forecast.api import reorder
    from retail_core import db

    result = reorder()
    row = result["classes"][0]
    price, stock = db.query(
        """
        select sum(sales)/sum(units), max(on_hand_units)
        from fact_order_lines join dim_class using(class_id)
        join fact_inventory_weekly using(class_id)
        where class_name=$name and order_date between $d-55 and $d and week_end=$d
    """,
        {"name": row["class_name"], "d": db.as_of_date()},
    ).iloc[0]
    outlook = pd.read_parquet(OUT / "class_weekly.parquet")
    g = outlook[outlook.class_name == row["class_name"]].sort_values("week_end")
    assert len(g) == 8
    missing = (g.forecast / price).cumsum() - stock
    assert row["week_end"] == str(g.loc[missing >= 0, "week_end"].iloc[0].date())
    assert row["risk"] == pytest.approx(missing.iloc[-1] * price)
    assert result["risk"] == pytest.approx(sum(r["risk"] for r in result["classes"]))
