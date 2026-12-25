"""Order and order-line generation (vectorized).

Daily order counts come from a Poisson process whose rate combines trend,
weekday pattern, holiday/weather events and store maturity. Each order gets an
anchor class drawn from a day-specific class mix (seasonality x promotions x
planted drivers), then extra lines drawn from planted complements, planted
style partners, or the general mix. Replenishment and upgrade journeys are
generated separately so customer-level patterns are recoverable.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .catalog import COMPLEMENTS, DC_NODES, DROP_SHIP_NODE, REGIONS
from .events import POST_SEASON, season_curve

CHANNEL_WEIGHTS = {"Organic Search": 0.30, "Paid Search": 0.25, "Email": 0.15,
                   "Direct": 0.15, "Paid Social": 0.08, "SMS": 0.07}


def _sample_rows(cum: np.ndarray, rows: np.ndarray, rng: np.random.Generator, chunk: int = 200_000) -> np.ndarray:
    """Inverse-CDF sampling where each item uses its own row of a cumulative matrix."""
    out = np.empty(len(rows), dtype=np.int32)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        u = rng.random(len(r), dtype=np.float32)[:, None]
        out[s:s + chunk] = (cum[r] < u).sum(1)
    return np.minimum(out, cum.shape[1] - 1)


def _cum(w: np.ndarray) -> np.ndarray:
    w = np.maximum(w, 1e-12)
    c = np.cumsum(w, axis=1)
    return (c / c[:, -1:]).astype(np.float32)


class OrderGenerator:
    def __init__(self, cfg, rng, cal, classes, styles, skus, stores, customers, events, promos, gaps):
        self.cfg, self.rng = cfg, rng
        self.dates = pd.date_range(cfg.start, cfg.end, freq="D")
        self.nd = len(self.dates)
        self.doy = self.dates.day_of_year.to_numpy()
        self.classes, self.styles, self.skus = classes, styles, skus
        self.stores, self.customers = stores, customers
        self.events, self.promos, self.gaps = events, promos, gaps
        self.nc = len(classes)
        self.cls_index = {n: i for i, n in enumerate(classes["class_name"])}
        self.driver_start = pd.Timestamp(cfg.end - timedelta(days=cfg.driver_window_days - 1))
        self._prep()

    # ------------------------------------------------------------------ setup
    def _prep(self):
        c = self.classes
        pop = np.array([1.4 if d in ("Apparel", "Footwear") else 1.0 for d in c["division_name"]])
        pop *= 12 / np.sqrt(c["base_price"].to_numpy())  # cheaper classes sell more units
        season = np.stack([season_curve(p, self.doy) for p in c["season_profile"]], axis=1)
        self.base_w = season * pop[None, :]
        # Promotions: price flag and class-mix lift per (day, class).
        self.promo_disc = np.zeros((self.nd, self.nc), dtype=np.float32)
        lift = np.ones((self.nd, self.nc), dtype=np.float32)
        div = c["division_name"].to_numpy()
        for p in self.promos.itertuples():
            a = max(0, (p.start_date - self.dates[0]).days)
            b = min(self.nd, (p.end_date - self.dates[0]).days + 1)
            if b <= a:
                continue
            if p.scope == "CLASS":
                cols = [self.cls_index[p.scope_value]]
            elif p.scope == "DIVISION":
                cols = list(np.where(div == p.scope_value)[0])
            else:
                cols = list(range(self.nc))
            for k in cols:
                self.promo_disc[a:b, k] = np.maximum(self.promo_disc[a:b, k], p.discount_pct)
                lift[a:b, k] = np.maximum(lift[a:b, k], p.planted_lift)
        self.base_w = self.base_w * lift
        # Region-specific class multipliers from weather / seasonal events.
        self.region_mult = np.ones((len(REGIONS), self.nd, self.nc), dtype=np.float32)
        self.store_day = np.ones((len(REGIONS), self.nd))
        self.online_day = np.ones((len(REGIONS), self.nd))
        for e in self.events:
            a = max(0, (pd.Timestamp(e["start"]) - self.dates[0]).days)
            b = min(self.nd, (pd.Timestamp(e["end"]) - self.dates[0]).days + 1)
            if b <= a:
                continue
            regs = [REGIONS.index(r) for r in e["regions"]] if e["regions"] else range(len(REGIONS))
            for r in regs:
                self.store_day[r, a:b] *= e["store_mult"]
                self.online_day[r, a:b] *= e["online_mult"]
                for cl in e["classes"] or []:
                    self.region_mult[r, a:b, self.cls_index[cl]] *= e["class_mult"]
        # Planted driver: online Small Appliances demand falls in the final window.
        self.online_class_mult = np.ones((self.nd, self.nc), dtype=np.float32)
        dw = self.dates >= self.driver_start
        self.online_class_mult[dw, self.cls_index["Small Appliances"]] = 0.72
        # Channel weights by day (Email weight cut in the driver window).
        self.channels = list(CHANNEL_WEIGHTS)
        cw = np.tile(np.array(list(CHANNEL_WEIGHTS.values())), (self.nd, 1))
        cw[dw, self.channels.index("Email")] *= 0.6
        self.channel_w = cw
        self.channel_factor = cw.sum(1) / cw[0].sum()
        # Style lookups.
        st = self.styles
        self.style_class = st["class_id"].to_numpy() - 100
        self.style_launch = st["launch_date"].to_numpy()
        self.style_disc = st["discontinue_date"].fillna(pd.Timestamp("2100-01-01")).to_numpy()
        self.class_styles, self.class_style_p, self.class_evergreen = [], [], []
        for k in range(self.nc):
            idx = np.where(self.style_class == k)[0]
            w = 1.0 / st["popularity_rank"].to_numpy()[idx] ** 0.9
            self.class_styles.append(idx)
            self.class_style_p.append(w / w.sum())
            ev = idx[st["evergreen"].to_numpy()[idx]]
            self.class_evergreen.append(ev[np.argsort(st["popularity_rank"].to_numpy()[ev])])
        sku_style = self.skus["style_id"].to_numpy() - st["style_id"].min()
        order = np.argsort(sku_style, kind="stable")
        self.sku_sorted = self.skus["sku_id"].to_numpy()[order]
        counts = np.bincount(sku_style, minlength=len(st))
        self.sku_start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.sku_count = counts
        self.gap_styles = set(self.gaps["style_idx"]) if len(self.gaps) else set()
        self.gap_start = pd.Timestamp(self.cfg.end - timedelta(days=90))

    # ---------------------------------------------------------------- skeleton
    def _order_skeleton(self):
        cfg, rng = self.cfg, self.rng
        t = np.arange(self.nd) / 365.0
        dow = self.dates.day_of_week.to_numpy()  # Mon=0
        wk_store = np.array([0.85, 0.82, 0.85, 0.92, 1.1, 1.38, 1.2])[dow]
        wk_online = np.array([1.12, 1.05, 1.0, 0.98, 0.93, 0.9, 1.04])[dow]
        holiday_ramp = 1 + 0.55 * np.exp(-0.5 * ((self.doy - 352) / 14.0) ** 2)
        noise = rng.lognormal(0, 0.07, self.nd)

        st = self.stores
        size = st["size_tier"].map({"small": 0.7, "medium": 1.0, "large": 1.4}).to_numpy()
        open_ = st["open_date"].to_numpy()
        close = st["close_date"].fillna(pd.Timestamp("2100-01-01")).to_numpy()
        d = self.dates.to_numpy()[:, None]
        is_open = (d >= open_[None, :]) & (d < close[None, :])
        age = (d - open_[None, :]).astype("timedelta64[D]").astype(float)
        maturity = np.clip(0.55 + 0.45 * age / 365.0, 0.55, 1.0)
        reg = st["region"].map({r: i for i, r in enumerate(REGIONS)}).to_numpy()
        lam_store = (cfg.store_orders_per_store_day * cfg.scale * size[None, :] * is_open * maturity
                     * (1.02 ** t)[:, None] * wk_store[:, None] * holiday_ramp[:, None]
                     * self.store_day[reg].T * noise[:, None])
        n_store = rng.poisson(lam_store)
        sd, ss = np.nonzero(n_store)
        reps = n_store[sd, ss]
        store_day_idx = np.repeat(sd, reps)
        store_idx = np.repeat(ss, reps)

        reg_share = self.customers["region"].value_counts(normalize=True).reindex(REGIONS).fillna(0).to_numpy()
        lam_on = (cfg.online_orders_per_day * cfg.scale * reg_share[None, :] * (1.08 ** t)[:, None]
                  * wk_online[:, None] * holiday_ramp[:, None] * self.online_day.T
                  * self.channel_factor[:, None] * noise[:, None])
        n_on = rng.poisson(lam_on)
        od, orr = np.nonzero(n_on)
        reps = n_on[od, orr]
        on_day_idx = np.repeat(od, reps)
        on_region = np.repeat(orr, reps)

        n_s, n_o = len(store_day_idx), len(on_day_idx)
        orders = pd.DataFrame({
            "day_idx": np.concatenate([store_day_idx, on_day_idx]),
            "channel": np.array(["STORE"] * n_s + ["ONLINE"] * n_o),
            "store_idx": np.concatenate([store_idx, np.full(n_o, -1)]),
            "region_idx": np.concatenate([reg[store_idx], on_region]),
        })
        orders["customer_idx"] = self._assign_customers(orders)
        return orders

    def _assign_customers(self, orders):
        rng, cust = self.rng, self.customers
        out = np.full(len(orders), -1, dtype=np.int64)
        w = cust["activity_weight"].to_numpy()
        home = cust["home_store_id"].to_numpy() - 101
        creg = cust["region"].map({r: i for i, r in enumerate(REGIONS)}).to_numpy()
        is_store = orders["channel"].to_numpy() == "STORE"
        known = rng.random(len(orders)) < np.where(is_store, 0.45, 0.88)
        for s in np.unique(orders["store_idx"][is_store]):
            rows = np.where(is_store & known & (orders["store_idx"].to_numpy() == s))[0]
            pool = np.where(home == s)[0]
            if len(rows) and len(pool):
                out[rows] = rng.choice(pool, size=len(rows), p=w[pool] / w[pool].sum())
        for r in range(len(REGIONS)):
            rows = np.where(~is_store & known & (orders["region_idx"].to_numpy() == r))[0]
            pool = np.where(creg == r)[0]
            if len(rows) and len(pool):
                out[rows] = rng.choice(pool, size=len(rows), p=w[pool] / w[pool].sum())
        return out

    # ------------------------------------------------------------------ lines
    def _class_weights(self, channel: str, region: int) -> np.ndarray:
        w = self.base_w * self.region_mult[region]
        if channel == "ONLINE":
            w = w * self.online_class_mult
            w[:, self.classes["drop_ship"].to_numpy()] *= 1.8
        else:
            w[:, self.classes["drop_ship"].to_numpy()] *= 0.5
        return w

    def _sample_classes(self, orders: pd.DataFrame, use_pref: bool) -> np.ndarray:
        rng = self.rng
        out = np.empty(len(orders), dtype=np.int32)
        cdiv = self.classes["division_name"].to_numpy()
        pref = np.full(len(orders), "", dtype=object)
        has_c = orders["customer_idx"].to_numpy() >= 0
        pref[has_c] = self.customers["preferred_division"].to_numpy()[orders["customer_idx"].to_numpy()[has_c]]
        use = has_c & (rng.random(len(orders)) < 0.55) if use_pref else np.zeros(len(orders), bool)
        for ch in ("STORE", "ONLINE"):
            for r in range(len(REGIONS)):
                g = (orders["channel"].to_numpy() == ch) & (orders["region_idx"].to_numpy() == r)
                if not g.any():
                    continue
                w = self._class_weights(ch, r)
                rows = np.where(g & ~use)[0]
                out[rows] = _sample_rows(_cum(w), orders["day_idx"].to_numpy()[rows], rng)
                for dv in np.unique(cdiv):
                    rows = np.where(g & use & (pref == dv))[0]
                    if len(rows):
                        out[rows] = _sample_rows(_cum(w * (cdiv == dv)[None, :]),
                                                 orders["day_idx"].to_numpy()[rows], rng)
        return out

    def _sample_styles(self, cls: np.ndarray, day_idx: np.ndarray, online: np.ndarray) -> np.ndarray:
        rng = self.rng
        out = np.empty(len(cls), dtype=np.int64)
        for k in np.unique(cls):
            rows = np.where(cls == k)[0]
            out[rows] = rng.choice(self.class_styles[k], size=len(rows), p=self.class_style_p[k])
        return self._fix_styles(out, cls, day_idx, online)

    def _invalid(self, style, day_idx, online):
        d = self.dates.to_numpy()[day_idx]
        bad = (d < self.style_launch[style]) | (d >= self.style_disc[style])
        if self.gap_styles:
            gap = np.isin(style, list(self.gap_styles)) & online & (d >= self.gap_start.to_datetime64())
            bad |= gap
        return bad

    def _fix_styles(self, style, cls, day_idx, online):
        rng = self.rng
        for _ in range(6):
            bad = np.where(self._invalid(style, day_idx, online))[0]
            if not len(bad):
                return style
            for k in np.unique(cls[bad]):
                rows = bad[cls[bad] == k]
                style[rows] = rng.choice(self.class_styles[k], size=len(rows), p=self.class_style_p[k])
        bad = np.where(self._invalid(style, day_idx, online))[0]
        for i in bad:  # fall back to the most popular evergreen style that is online
            for s in self.class_evergreen[cls[i]]:
                if s not in self.gap_styles:
                    style[i] = s
                    break
        return style

    # --------------------------------------------------------------- journeys
    def _journeys(self, partners_by_style):
        """Replenishment and upgrade journeys: (lines, orders) with fixed styles."""
        rng = self.rng
        cust = self.customers
        nC = len(cust)
        recs = []  # (day_idx, customer_idx, channel, style_idx, journey)
        truth_repl, truth_upg = [], []
        for k, c in enumerate(self.classes.itertuples()):
            if pd.isna(c.replenish_days):
                continue
            n = int(0.025 * nC)
            members = rng.choice(nC, size=n, replace=False)
            fav = self.class_evergreen[k][: max(3, len(self.class_evergreen[k]) // 2)]
            for m in members:
                cyc = c.replenish_days * rng.uniform(0.8, 1.2)
                style = int(rng.choice(fav))
                t = rng.uniform(0, cyc)
                days = []
                while t < self.nd:
                    days.append(int(t))
                    t += rng.gamma(8, cyc / 8)
                if c.season_profile != "flat":
                    days = [d for d in days if 0.6 < season_curve(c.season_profile, np.array([self.doy[d]]))[0]]
                if len(days) < 2:
                    continue
                ch = "ONLINE" if rng.random() < 0.55 else "STORE"
                for d in days:
                    recs.append((d, m, ch, style, "replenish"))
                truth_repl.append({"customer_id": int(cust["customer_id"].iat[m]), "class_name": c.class_name,
                                   "style_idx": style, "cycle_days": round(cyc, 1), "n_purchases": len(days)})
        tiered = [k for k, c in enumerate(self.classes.itertuples()) if pd.isna(c.replenish_days)]
        tier = self.styles["tier"].to_numpy()
        for m in rng.choice(nC, size=int(0.03 * nC), replace=False):
            k = int(rng.choice(tiered))
            idx = self.class_evergreen[k]
            good, up = idx[tier[idx] == "good"], idx[tier[idx] != "good"]
            if not len(good) or not len(up):
                continue
            d0 = int(rng.integers(0, max(1, self.nd - 200)))
            d1 = d0 + int(rng.integers(45, 150))
            ch = "ONLINE" if rng.random() < 0.6 else "STORE"
            g, u = int(rng.choice(good)), int(rng.choice(up))
            recs.append((d0, m, ch, g, "upgrade_first"))
            recs.append((d1, m, ch, u, "upgrade_second"))
            truth_upg.append({"customer_id": int(cust["customer_id"].iat[m]), "class_name": self.classes["class_name"].iat[k],
                              "first_style_idx": g, "upgrade_style_idx": u, "days_between": d1 - d0})
        j = pd.DataFrame(recs, columns=["day_idx", "customer_idx", "channel", "style_idx", "journey"])
        return j, truth_repl, truth_upg

    # ------------------------------------------------------------------- main
    def generate(self, partners_by_style: dict[int, int]):
        rng = self.rng
        orders = self._order_skeleton()
        orders["journey"] = ""
        j, truth_repl, truth_upg = self._journeys(partners_by_style)
        home = self.customers["home_store_id"].to_numpy() - 101
        creg = self.customers["region"].map({r: i for i, r in enumerate(REGIONS)}).to_numpy()
        j_orders = pd.DataFrame({
            "day_idx": j["day_idx"].to_numpy(), "channel": j["channel"].to_numpy(),
            "store_idx": np.where(j["channel"] == "STORE", home[j["customer_idx"]], -1),
            "region_idx": creg[j["customer_idx"]], "customer_idx": j["customer_idx"].to_numpy(),
            "journey": j["journey"].to_numpy(),
        })
        # A journey store purchase at a closed store moves online.
        st_open = self.stores["open_date"].to_numpy()
        st_close = self.stores["close_date"].fillna(pd.Timestamp("2100-01-01")).to_numpy()
        js = j_orders["store_idx"].to_numpy()
        jd = self.dates.to_numpy()[j_orders["day_idx"].to_numpy()]
        closed = (js >= 0) & ((jd < st_open[np.maximum(js, 0)]) | (jd >= st_close[np.maximum(js, 0)]))
        j_orders.loc[closed, "channel"] = "ONLINE"
        j_orders.loc[closed, "store_idx"] = -1

        orders["_style"] = -1
        j_orders["_style"] = j["style_idx"].to_numpy()
        orders = pd.concat([orders, j_orders], ignore_index=True)
        orders = orders.sort_values(["day_idx", "channel"], kind="stable").reset_index(drop=True)
        orders["order_id"] = np.arange(50_000_001, 50_000_001 + len(orders))
        online = orders["channel"].to_numpy() == "ONLINE"
        day = orders["day_idx"].to_numpy()

        # Anchor lines for regular orders; journey orders carry their fixed style.
        is_j = orders["journey"].to_numpy() != ""
        reg_rows = np.where(~is_j)[0]
        anchor_style = orders["_style"].to_numpy().astype(np.int64)
        a_cls = self._sample_classes(orders.iloc[reg_rows], use_pref=True)
        anchor_style[reg_rows] = self._sample_styles(a_cls, day[reg_rows], online[reg_rows])
        anchor_cls = self.style_class[anchor_style]
        # Journey styles can fall outside their selling window or an online gap: fix those.
        anchor_style = self._fix_styles(anchor_style, anchor_cls, day, online)
        anchor_cls = self.style_class[anchor_style]
        orders = orders.drop(columns="_style")

        # Extra lines.
        n_extra = np.where(is_j, rng.binomial(1, 0.25, len(orders)), np.minimum(rng.poisson(1.15, len(orders)), 6))
        o_rep = np.repeat(np.arange(len(orders)), n_extra)
        u = rng.random(len(o_rep))
        e_cls = np.full(len(o_rep), -1, dtype=np.int32)
        e_sty = np.full(len(o_rep), -1, dtype=np.int64)
        a_cls_rep = anchor_cls[o_rep]
        comp_map = {self.cls_index[k]: [self.cls_index[x] for x in v] for k, v in COMPLEMENTS.items()}
        has_comp = np.array([k in comp_map for k in range(self.nc)])
        m_comp = (u < 0.28) & has_comp[a_cls_rep]
        for k in np.unique(a_cls_rep[m_comp]):
            rows = np.where(m_comp & (a_cls_rep == k))[0]
            e_cls[rows] = rng.choice(comp_map[k], size=len(rows))
        part = np.array([partners_by_style.get(int(s), -1) for s in anchor_style[o_rep]])
        m_part = (u >= 0.28) & (u < 0.42) & (part >= 0)
        e_sty[m_part] = part[m_part]
        e_cls[m_part] = self.style_class[part[m_part]]
        m_rand = e_cls < 0
        if m_rand.any():
            sub = orders.iloc[o_rep[m_rand]]
            e_cls[m_rand] = self._sample_classes(sub, use_pref=False)
        need = e_sty < 0
        e_sty[need] = self._sample_styles(e_cls[need], day[o_rep[need]], online[o_rep[need]])
        e_sty = self._fix_styles(e_sty, e_cls, day[o_rep], online[o_rep])

        lines = pd.DataFrame({
            "order_pos": np.concatenate([np.arange(len(orders)), o_rep]),
            "style_idx": np.concatenate([anchor_style, e_sty]),
            "line_kind": np.concatenate([np.where(is_j, "journey", "anchor"),
                                         np.where(m_comp, "complement", np.where(m_part, "partner", "random"))]),
        })
        lines = lines.sort_values(["order_pos"], kind="stable").reset_index(drop=True)
        lines = self._price_lines(lines, orders)
        orders, lines = self._fulfillment(orders, lines)
        return orders, lines, {"replenishment": truth_repl, "upgrades": truth_upg}

    def _price_lines(self, lines, orders):
        rng = self.rng
        sty = lines["style_idx"].to_numpy()
        pos = lines["order_pos"].to_numpy()
        day = orders["day_idx"].to_numpy()[pos]
        cls = self.style_class[sty]
        cnt = self.sku_count[sty]
        lines["sku_id"] = self.sku_sorted[self.sku_start[sty] + (rng.random(len(sty)) * cnt).astype(int)]
        repl = self.classes["replenish_days"].notna().to_numpy()[cls]
        lines["units"] = np.where(repl, rng.choice([1, 2, 3], len(sty), p=[0.6, 0.3, 0.1]),
                                  rng.choice([1, 2, 3], len(sty), p=[0.83, 0.13, 0.04]))
        list_price = self.styles["list_price"].to_numpy()[sty]
        unit_cost = self.styles["unit_cost"].to_numpy()[sty]
        disc = self.promo_disc[day, cls].astype(float)
        promo = (disc > 0) & (rng.random(len(sty)) < 0.85)
        # Clearance: discontinuing styles and post-season seasonal stock.
        d = self.dates.to_numpy()[day]
        to_disc = (self.style_disc[sty] - d).astype("timedelta64[D]").astype(float)
        clear = (to_disc >= 0) & (to_disc < 63)
        doy = self.doy[day]
        prof = self.classes["season_profile"].to_numpy()[cls]
        for p, (a, b) in POST_SEASON.items():
            in_win = (prof == p) & (((doy >= a) & (doy <= b)) | ((b > 365) & (doy <= b - 365)))
            clear |= in_win & (rng.random(len(sty)) < 0.5)
        clear &= ~promo
        online = orders["channel"].to_numpy()[pos] == "ONLINE"
        # Planted driver: deeper coupons on Small Appliances in the final window (AUR trade-down).
        sa = (cls == self.cls_index["Small Appliances"]) & (d >= self.driver_start.to_datetime64())
        coupon = ~promo & ~clear & (rng.random(len(sty)) < np.where(sa, 0.4, np.where(online, 0.12, 0.05)))
        rate = np.where(promo, disc, np.where(clear, rng.uniform(0.35, 0.6, len(sty)), np.where(coupon, 0.15, 0.0)))
        lines["price_type"] = np.where(promo | coupon, "PROMO", np.where(clear, "CLEARANCE", "REGULAR"))
        lines["unit_price"] = np.round(list_price * (1 - rate), 2)
        lines["unit_cost"] = unit_cost
        lines["list_price"] = list_price
        lines["sales"] = np.round(lines["unit_price"] * lines["units"], 2)
        lines["cost"] = np.round(lines["unit_cost"] * lines["units"], 2)
        return lines

    def _fulfillment(self, orders, lines):
        rng = self.rng
        n = len(orders)
        online = orders["channel"].to_numpy() == "ONLINE"
        # Marketing channel for online orders (day-specific weights).
        cum = _cum(self.channel_w)
        mc = _sample_rows(cum, orders["day_idx"].to_numpy(), rng)
        orders["marketing_channel"] = np.where(online, np.array(self.channels)[mc], None)
        # Fulfillment: ship-to-home from DC, BOPIS at home store, ship-from-store in region.
        cust = self.customers
        st = self.stores
        r = rng.random(n)
        ftype = np.where(r < 0.62, "SHIP_TO_HOME", np.where(r < 0.88, "BOPIS", "SHIP_FROM_STORE"))
        ftype = np.where(online, ftype, "IN_STORE")
        ci = orders["customer_idx"].to_numpy()
        home = np.where(ci >= 0, cust["home_store_id"].to_numpy()[np.maximum(ci, 0)] - 101, -1)
        d = self.dates.to_numpy()[orders["day_idx"].to_numpy()]
        open_ = st["open_date"].to_numpy()
        close = st["close_date"].fillna(pd.Timestamp("2100-01-01")).to_numpy()
        reg = orders["region_idx"].to_numpy()
        sfs = st["ship_from_store"].to_numpy()
        st_reg = st["region"].map({x: i for i, x in enumerate(REGIONS)}).to_numpy()
        node = np.full(n, -1, dtype=np.int64)
        is_store = ~online
        node[is_store] = st["store_id"].to_numpy()[orders["store_idx"].to_numpy()[is_store]]
        # Pickup / ship-from-store need an open store in the region.
        need = online & (ftype != "SHIP_TO_HOME")
        rows = np.where(need)[0]
        cand_home = home[rows]
        ok_home = (cand_home >= 0)
        ok_home[ok_home] &= (d[rows][ok_home] >= open_[cand_home[ok_home]]) & (d[rows][ok_home] < close[cand_home[ok_home]])
        for i, row in enumerate(rows):
            if ftype[row] == "BOPIS" and ok_home[i]:
                node[row] = st["store_id"].iat[cand_home[i]]
                continue
            pool = np.where((st_reg == reg[row]) & (d[row] >= open_) & (d[row] < close)
                            & (sfs if ftype[row] == "SHIP_FROM_STORE" else True))[0]
            if len(pool):
                node[row] = st["store_id"].iat[int(rng.choice(pool))]
            else:
                ftype[row] = "SHIP_TO_HOME"
        sth = online & (ftype == "SHIP_TO_HOME")
        node[sth] = np.where(reg[sth] == REGIONS.index("West"), DC_NODES["West"], DC_NODES["East"])
        orders["fulfillment_type"] = ftype
        orders["fulfillment_node"] = node
        # Drop-ship classes ship from the vendor regardless of order fulfillment.
        cls = self.style_class[lines["style_idx"].to_numpy()]
        drop = self.classes["drop_ship"].to_numpy()[cls] & online[lines["order_pos"].to_numpy()]
        drop &= rng.random(len(lines)) < 0.8
        lines["fulfillment_type"] = np.where(drop, "DROP_SHIP", ftype[lines["order_pos"].to_numpy()])
        lines["fulfillment_node"] = np.where(drop, DROP_SHIP_NODE, node[lines["order_pos"].to_numpy()])
        return orders, lines


def pick_partners(rng, styles, classes, n_pairs: int = 250) -> dict[int, int]:
    """Planted style-level 'bought together' pairs (index -> index)."""
    cls_of = styles["class_id"].to_numpy() - 100
    names = classes["class_name"].tolist()
    ever = styles["evergreen"].to_numpy()
    rank = styles["popularity_rank"].to_numpy()
    idx = {n: i for i, n in enumerate(names)}
    out: dict[int, int] = {}
    cand = np.where(ever & (rank <= 12))[0]
    for a in rng.permutation(cand)[: n_pairs]:
        cname = names[cls_of[a]]
        target_cls = [idx[x] for x in COMPLEMENTS.get(cname, [])] or [cls_of[a]]
        k = int(rng.choice(target_cls))
        pool = np.where(ever & (cls_of == k) & (np.arange(len(styles)) != a))[0]
        if len(pool):
            out[int(a)] = int(rng.choice(pool))
    return out


_ = date
