"""Describe historical orders against the published bundle, once per order and anchor."""

import pandas as pd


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
        from cases group by grouping sets ((style_id), ())
    """).df()
    con.unregister("bundle")
    prices = bundle.rec_style_id.map(cat.list_price).groupby(bundle.anchor_style_id).sum()
    result = {}
    for row in stats.itertuples():
        yes = None if pd.isna(row.with_avg) else round(row.with_avg, 2)
        no = None if pd.isna(row.without_avg) else round(row.without_avg, 2)
        key = "overall" if pd.isna(row.style_id) else str(row.style_id)
        result[key] = dict(cases=row.cases, matches=row.matches,
                           rate=row.matches / row.cases if row.cases else None,
                           with_avg=yes, without_avg=no,
                           difference=None if yes is None or no is None else round(yes - no, 2))
        if key != "overall":
            result[key]["total"] = round(float(cat.at[row.style_id, "list_price"] + prices[row.style_id]), 2)
    return result
