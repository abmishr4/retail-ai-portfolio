import pandas as pd

from demand_forecast.api import forecast
from demand_forecast.features import features
from demand_forecast.pipeline import OUT


def test_ground_truth():
    b = pd.read_parquet(OUT / "backtest.parquet")
    errors = b[["published", "naive"]].sub(b.actual, axis=0).abs().groupby(b.division).sum()
    assert (errors["published"] < errors.naive).sum() >= 3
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
    from demand_forecast.class_split import split
    from retail_core import db

    result = reorder()
    rows = {r["class_name"]: r for r in result["classes"]}
    classes = set(db.query("select class_name from dim_class").class_name)
    assert set(rows) == classes and len(rows) == len(result["classes"])
    assert not result["excluded"]
    daily = pd.read_parquet(OUT / "forecast_daily.parquet")
    outlook = split(daily)
    assert set(outlook.class_name) == classes
    inputs = db.query(
        """
        select class_name, sum(sales)/sum(units) price,
            sum(units) filter(where fulfillment_type!='DROP_SHIP') / sum(units) share,
            (select sum(on_hand_units) from fact_inventory_snapshot i
              where i.sku_id in (select sku_id from dim_product p where p.class_id=c.class_id)) stock,
            (select on_hand_units from fact_inventory_weekly w where w.class_id=c.class_id and week_end=$d) alt
        from dim_class c join fact_order_lines using(class_id)
        where order_date between $d-55 and $d group by c.class_id,class_name
    """,
        {"d": db.as_of_date()},
    ).set_index("class_name")
    assert set(inputs.index) == classes
    risk = weekly = count = 0
    for name, x in inputs.iterrows():
        row = rows[name]
        g = outlook[outlook.class_name == name].sort_values("week_end")
        assert len(g) == 8
        assert row["on_hand_units"] == x.stock
        assert row["vendor_share"] == pytest.approx(1 - x.share)
        units = g.forecast * x.share / x.price
        missing = max(0, units.sum() - x.stock) * x.price
        assert row["risk"] == pytest.approx(missing)
        risk += missing
        weekly += max(0, units.sum() - x.alt) * x.price
        left = x.stock
        for i, (date, qty) in enumerate(zip(g.week_end, units, strict=True)):
            if qty >= left:
                assert row["week_end"] == date.date().isoformat()
                assert row["weeks_supply"] == pytest.approx(i + left / qty)
                count += 1
                break
            left -= qty
        else:
            assert row["week_end"] is None
            assert row["weeks_supply"] == pytest.approx(8 * x.stock / units.sum())
    assert result["count"] == count
    assert result["risk"] == pytest.approx(risk)
    assert result["weekly_risk"] == pytest.approx(weekly)


def test_nothing_runs_out():
    from demand_forecast.reorder import summarize

    frame = pd.DataFrame(
        dict(
            week_end=pd.date_range("2026-12-05", periods=8, freq="7D"),
            class_name="A",
            stock_units=10,
            on_hand_units=200,
            weekly_units=50,
            aur=2,
            vendor_share=0,
        )
    )
    result = summarize(
        pd.concat(
            [
                frame,
                frame.assign(class_name="B", on_hand_units=100),
                frame.assign(class_name="C", stock_units=0, vendor_share=1),
            ],
            ignore_index=True,
        )
    )
    assert result["count"] == result["risk"] == 0
    assert result["highlight"] + " " + result["headline"] == "Stock covers eight weeks of forecast demand."
    shortage = summarize(frame.assign(on_hand_units=20, aur=5018))
    assert shortage["highlight"] + " " + shortage["headline"] == "$301K in sales at risk from stock shortages."
    assert result["weekly_risk"] == 120
    assert result["excluded"] == ["C"]
    assert [r["class_name"] for r in result["classes"]] == ["B", "A"]
