"""Describe historical orders against the published bundle, once per order and anchor."""

import pandas as pd


def comparison(stats):
    """Hold the product mix fixed at the distribution of matched orders."""
    paired = stats.dropna(subset=["with_avg", "without_avg"])
    weights = paired.matches
    if not weights.sum():
        return dict(with_avg=None, without_avg=None, difference=None)
    yes = float(paired.with_avg.dot(weights) / weights.sum())
    no = float(paired.without_avg.dot(weights) / weights.sum())
    gap = float((paired.with_avg - paired.without_avg).dot(weights) / weights.sum())
    return dict(with_avg=round(yes, 2), without_avg=round(no, 2), difference=round(gap, 2))


def measure(con, recs, cat):
    bundle = recs.loc[recs.section == "bundle", ["anchor_style_id", "rec_style_id"]]
    con.register("bundle", bundle)
    stats = con.execute("""
        with orders as (
            select order_id, sum(sales) as amount, list(style_id) as styles
            from basket group by order_id
        ), cases as (
            select b.style_id, b.order_id, amount,
                   bool_or(list_contains(styles, rec_style_id)) as included
            from basket b join orders using(order_id)
            join bundle on b.style_id = anchor_style_id
            group by b.style_id, b.order_id, amount
        )
        select style_id, count(*) as cases, countif(included) as matches,
               avg(amount) filter(included) as with_avg,
               avg(amount) filter(not included) as without_avg
        from cases group by style_id
    """).df()
    con.unregister("bundle")
    prices = bundle.rec_style_id.map(cat.list_price).groupby(bundle.anchor_style_id).sum()
    cases, matches = int(stats.cases.sum()), int(stats.matches.sum())
    result = {"overall": dict(cases=cases, matches=matches,
                              rate=matches / cases if cases else None, **comparison(stats))}
    for row in stats.itertuples():
        result[str(row.style_id)] = dict(
            cases=row.cases, matches=row.matches, rate=row.matches / row.cases,
            with_avg=None if pd.isna(row.with_avg) else round(row.with_avg, 2),
            without_avg=None if pd.isna(row.without_avg) else round(row.without_avg, 2),
            difference=None if pd.isna(row.with_avg - row.without_avg)
            else round(row.with_avg - row.without_avg, 2),
            total=round(float(cat.at[row.style_id, "list_price"] + prices[row.style_id]), 2),
        )
    return result
