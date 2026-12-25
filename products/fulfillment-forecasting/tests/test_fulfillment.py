import numpy as np
import pandas as pd

from fulfillment_forecast.api import read
from fulfillment_forecast.pipeline import inputs, maturity, reconcile
from retail_core import db


def test_ground_truth():
    for level, g in read("backtest").groupby("level"):
        if level in ["chain", "region"]:
            assert (g.forecast - g.actual).abs().sum() < (g.naive - g.actual).abs().sum()


def test_gates_and_totals():
    d = read("forecast")
    stores = inputs()[0]
    cut = pd.Timestamp(db.as_of_date())
    active = stores[(stores.open_date <= cut) & (stores.close_date.isna() | (stores.close_date > cut))]
    expected = set(active.index[(cut - active.open_date).dt.days < 365])
    assert set(d.loc[d.method == "gated_profile", "series_id"]) == expected
    wide = d.pivot(index="date", columns="series_id", values="forecast")
    assert len(wide) == 56
    for region, g in active.groupby("region"):
        np.testing.assert_allclose(wide[g.index].sum(axis=1), wide[region], rtol=0.001)


def test_boundary():
    cut = pd.Timestamp(db.as_of_date())
    s = pd.DataFrame(
        dict(open_date=cut - pd.to_timedelta([364, 365], unit="D"), close_date=pd.NaT, region="West", size=[0.75, 1.0]),
        index=["a", "b"],
    )
    m = maturity(s, cut)
    assert m.method.tolist() == ["gated_profile", "stack"]
    result = reconcile(pd.DataFrame({"b": [1.0] * 56}), pd.DataFrame({"West": [10.0] * 56}), m)
    assert (result.a < result.b).all()
    np.testing.assert_allclose(result.sum(axis=1), 10)


def test_staffing():
    from fulfillment_forecast.api import staffing

    daily = read("forecast")
    daily = daily[daily.level == "store"]
    nodes = inputs()[1]
    default = staffing()
    assert default["units_per_hour"] == 30
    assert [p["days"] for p in default["periods"]] == [7, 28]
    for period, faster in zip(default["periods"], staffing(60)["periods"], strict=True):
        days = period["days"]
        expected = daily.pivot(index="date", columns="series_id", values="forecast").head(days).sum() / 30
        extra = expected - nodes[expected.index].tail(28).mean() * days / 30
        assert period["count"] == (extra > 0).sum()
        np.testing.assert_allclose([period["extra"], faster["extra"] * 2], extra.clip(lower=0).sum())
        rows = pd.DataFrame(period["stores"]).set_index("series_id")
        assert rows.extra.is_monotonic_decreasing
        np.testing.assert_allclose(rows.extra, extra[rows.index])

        np.testing.assert_allclose(period["hours"], expected.sum())
        np.testing.assert_allclose(period["change"], expected.sum() / (expected - extra).sum() - 1)
    hours = daily.groupby("date").forecast.sum().head(28) / 30
    np.testing.assert_allclose([r["hours"] for r in default["daily"]], hours)
    assert default["peak"] == hours.idxmax().date().isoformat()
    assert default["combined_error"] < default["store_error"]


def test_same_region_spares():
    from fulfillment_forecast.staffing import same_region_spares

    plan = pd.DataFrame(
        dict(region=["East", "West", "East", "East"], extra=[3, -5, -1, 0], store_name=["A", "B", "C", "D"])
    )
    assert [r["store_name"] for r in same_region_spares(plan)] == ["C"]
    assert same_region_spares(plan.iloc[:2]) == []
    assert same_region_spares(plan.assign(extra=1)) == []
