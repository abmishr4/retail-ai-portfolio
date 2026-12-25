import json

from analytics_sql.api import picks, read, scorecard
from retail_core import db

truth = json.loads((db.data_dir() / "ground_truth.json").read_text())


def test_gaps():
    selling = set(
        db.query(
            """select style_id from fact_order_lines where channel='STORE'
    and order_date between ?-89 and ? group by style_id having sum(sales)>0""",
            [db.as_of_date()] * 2,
        ).style_id
    )
    actual = set(truth["online_assortment_gaps"]["style_ids"]) & selling
    found = set(read("assortment-gaps").style_id)
    print(len(actual), len(found), len(actual & found))
    assert len(actual & found) / len(actual) >= 0.95
    assert len(actual & found) / len(found) >= 0.90


def test_picks():
    top = [s["store_id"] for s in picks()["stores"][:5]]
    print(top)
    assert len(set(top) & set(truth["short_picks"]["hot_spot_stores"])) >= 4


def test_scorecard():
    totals = scorecard()["totals"]
    assert len(totals) == 10
    for row in totals:
        ty = next(t for t in totals if t["period"] == row["period"] and t["vintage"] == "TY")
        column = "date" if row["vintage"] == "TY" else "date_ly"
        sales = db.scalar(
            f"""select sum(sales) from fact_order_lines where order_date in
        (select {column} from dim_calendar where date between cast(? as date) and cast(? as date))""",
            [ty["first_day"][:10], ty["last_day"][:10]],
        )
        assert round(sales * 100) == round(row["enterprise"] * 100)
