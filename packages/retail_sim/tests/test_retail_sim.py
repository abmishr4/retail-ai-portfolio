import json
from datetime import date

import duckdb
import pandas as pd
import pytest

from retail_sim import SimConfig, build
from retail_sim.calendar import build_calendar, fiscal_year_end, fiscal_year_start


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim")
    build(SimConfig(scale=0.03), out, verbose=False)
    return out


def test_fiscal_calendar_known_dates():
    assert fiscal_year_start(2023) == date(2023, 1, 29)
    assert fiscal_year_end(2023) == date(2024, 2, 3)  # 53-week year
    assert fiscal_year_start(2026) == date(2026, 2, 1)
    cal = build_calendar(2023, 2024)
    assert cal.loc[cal.fiscal_year == 2023, "fiscal_week"].max() == 53
    assert cal.loc[cal.fiscal_year == 2024, "fiscal_week"].max() == 52
    row = cal[cal.date == pd.Timestamp("2024-11-29")].iloc[0]  # Black Friday 2024
    assert (row.date - row.date_ly).days == 364


def test_deterministic(small, tmp_path):
    build(SimConfig(scale=0.03), tmp_path, verbose=False)
    a = pd.read_parquet(small / "fact_order_lines.parquet")
    b = pd.read_parquet(tmp_path / "fact_order_lines.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_referential_integrity(small):
    con = duckdb.connect()
    v = lambda t: f"'{small / (t + '.parquet')}'"  # noqa: E731
    orphans = con.execute(f"""
        select count(*) from {v('fact_order_lines')} l
        left join {v('dim_product')} p using (sku_id) where p.sku_id is null""").fetchone()[0]
    assert orphans == 0
    bad_sales = con.execute(f"select count(*) from {v('fact_order_lines')} where abs(sales - unit_price*units) > 0.011").fetchone()[0]
    assert bad_sales == 0
    short = con.execute(f"select count(*) from {v('fact_shipment_lines')} where fulfilled_units + short_units != allocated_units").fetchone()[0]
    assert short == 0


def test_online_gap_styles_not_sold_online(small):
    truth = json.loads((small / "ground_truth.json").read_text())
    gaps = truth["online_assortment_gaps"]
    lines = pd.read_parquet(small / "fact_order_lines.parquet")
    online_gap = lines[(lines.channel == "ONLINE") & lines.style_id.isin(gaps["style_ids"])
                       & (pd.to_datetime(lines.order_date) >= pd.Timestamp(gaps["gap_start"]))]
    assert online_gap.empty


def test_no_sales_outside_style_window(small):
    lines = pd.read_parquet(small / "fact_order_lines.parquet")
    prod = pd.read_parquet(small / "dim_product.parquet")[["sku_id", "launch_date", "discontinue_date"]]
    m = lines.merge(prod, on="sku_id")
    d = pd.to_datetime(m.order_date)
    assert (d >= pd.to_datetime(m.launch_date)).all()
    disc = pd.to_datetime(m.discontinue_date)
    assert ((disc.isna()) | (d < disc)).all()


def test_catalog_passes_private_denylist(small):
    """Generated names must not match the local private denylist (skipped where it is absent, e.g. CI)."""
    import re
    from pathlib import Path
    deny = Path(__file__).resolve().parents[3] / ".leak-denylist"
    if not deny.exists():
        pytest.skip("no private denylist on this machine")
    pats = [re.compile(x[5:]) if x.startswith("(?-i)") else re.compile(x, re.I)
            for x in (ln.strip() for ln in deny.read_text(encoding="utf-8").splitlines()) if x and not x.startswith("#")]
    prod = pd.read_parquet(small / "dim_product.parquet")
    stores = pd.read_parquet(small / "dim_store.parquet")
    text = " | ".join(set(prod.style_name) | set(prod.class_name) | set(prod.brand) | set(stores.store_name) | set(stores.dma))
    assert not [p.pattern for p in pats if p.search(text)]
