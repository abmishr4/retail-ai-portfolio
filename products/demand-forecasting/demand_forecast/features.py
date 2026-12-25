import json

import numpy as np
import pandas as pd

from retail_core import db


def calendar():
    x = db.query("""select date,fiscal_week,fiscal_day_of_week,day_of_year
    from dim_calendar order by date""").set_index("date")
    x.index = pd.to_datetime(x.index)
    angle = x.pop("day_of_year") * 2 * np.pi / 365.25
    x["sin"] = np.sin(angle)
    x["cos"] = np.cos(angle)
    x["trend"] = np.arange(len(x))
    for event in json.loads((db.data_dir() / "external_events.json").read_text()):
        # Weather outcomes and realized multipliers are unavailable at issuance.
        if event["type"] != "weather":
            x[event["name"]] = ((x.index >= event["start"]) & (x.index <= event["end"])).astype(int)
    return x


def promotions(x, division):
    plans = db.query(
        """select start_date,end_date,discount_pct,
        case when scope='CLASS' then 1.0/(select count(*) from dim_class where division_name=?)
        else 1 end weight from dim_promotion where scope='ALL'
        or (scope='DIVISION' and scope_value=?) or (scope='CLASS' and scope_value in
        (select class_name from dim_class where division_name=?))""",
        [division] * 3,
    )
    x["promo"] = 0.0
    for p in plans.itertuples():
        x.loc[p.start_date : p.end_date, "promo"] += p.discount_pct * p.weight
    return x


def features(x, y):
    x = x.copy()
    for lag in (7, 14, 28, 364):
        x[f"lag{lag}"] = y.shift(lag)
    for window in (7, 28, 56):
        x[f"mean{window}"] = y.shift(1).rolling(window).mean()
    return x
