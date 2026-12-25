import pandas as pd

from .pipeline import OUT


def reorder():
    weekly = pd.read_parquet(OUT / "class_weekly.parquet").sort_values("week_end")
    weeks = weekly.week_end.nunique()
    rows = []
    for name, g in weekly.groupby("class_name"):
        stock = g.on_hand_units.iloc[0] * g.aur.iloc[0]
        cumulative = g.forecast.cumsum()
        hit = g[cumulative >= stock]
        supply = weeks * stock / cumulative.iloc[-1]
        end = None
        if not hit.empty:
            week = hit.iloc[0]
            end = week.week_end.date().isoformat()
            supply = len(g) - len(hit) + 1 - (cumulative.loc[week.name] - stock) / week.forecast
        rows.append(
            dict(
                class_name=name,
                weeks_supply=float(supply),
                week_end=end,
                risk=float(max(0, cumulative.iloc[-1] - stock)),
            )
        )
    rows.sort(key=lambda r: r["weeks_supply"])
    exposed = [r for r in rows if r["week_end"]]
    return dict(weeks=weeks, risk=sum(r["risk"] for r in exposed), classes=exposed or rows[:6])
