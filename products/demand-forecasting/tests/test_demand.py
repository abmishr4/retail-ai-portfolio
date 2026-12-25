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
