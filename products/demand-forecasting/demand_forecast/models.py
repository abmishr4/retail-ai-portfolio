import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from .features import features


def fit(x, y, prior=None):
    trees = [
        XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.08, n_jobs=2, random_state=42),
        RandomForestRegressor(n_estimators=48, min_samples_leaf=3, max_features=0.8, n_jobs=1, random_state=42),
    ]
    dates = x.index.unique().sort_values()
    oof = np.full((len(x), 2), np.nan)
    for train, test in TimeSeriesSplit(5).split(dates):
        a = x.index.isin(dates[train])
        b = x.index.isin(dates[test])
        for i, m in enumerate(trees):
            oof[b, i] = m.fit(x[a], y[a]).predict(x[b])
    valid = np.isfinite(oof[:, 0])
    if prior is not None:
        oof = np.column_stack([oof, prior])
    meta = Ridge(positive=True, fit_intercept=False).fit(oof[valid], y[valid])
    return [m.fit(x, y) for m in trees], meta


def predict(models, x, prior=None):
    trees, meta = models
    inputs = np.column_stack([m.predict(x) for m in trees])
    return np.maximum(
        0, np.column_stack([inputs, meta.predict(inputs if prior is None else np.column_stack([inputs, prior]))])
    )


def forecast(x, y, horizon):
    train = features(x.loc[y.index], y).iloc[364:]
    ratio = y.shift(1).rolling(56).sum() / y.shift(365).rolling(56).sum()
    prior = y.shift(364) * ratio.fillna(1)
    models = fit(train, y.iloc[364:], prior.iloc[364:])
    importance = dict(zip(train.columns, models[0][0].feature_importances_.astype(float), strict=True))
    future = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon)
    history = y.reindex(y.index.union(future))
    growth = y.iloc[-56:].sum() / y.iloc[-420:-364].sum()
    rows = []
    for date in future:
        past = history.loc[:date].tail(365)
        record = features(x.loc[past.index], past).tail(1)
        values = predict(models, record, [growth * past.iloc[0]])[0]
        history.loc[date] = values[-1]
        rows.append([growth * past.iloc[0], *values])
    return pd.DataFrame(rows, index=future, columns=["naive", "boost", "forest", "stack"]), importance
