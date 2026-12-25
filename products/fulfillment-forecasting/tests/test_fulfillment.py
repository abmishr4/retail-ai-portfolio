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
