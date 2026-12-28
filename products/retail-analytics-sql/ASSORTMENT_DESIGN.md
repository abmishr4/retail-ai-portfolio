# Assortment history: design of the M1A prototype and the M1C simulation

**Two parts.** Sections 1 to 14 describe M1A.1, a reconstruction around the frozen retailer. The [M1C section](#m1c-controlled-synthetic-business-simulation) describes a separate forward simulation with its own history.

**Status of M1A.1: isolated prototype, not integrated.** Nothing in the live report, its pipeline or its API uses this code. It writes no files. The retailer is fictional, and every history described here is a **synthetic reconstruction, not observed history**.

Code: `analytics_sql/assortment/`. Tests: `tests/test_assortment_simulation.py`.

```python
from analytics_sql.assortment.contracts import AssortmentConfig
from analytics_sql.assortment.simulation import generate

history = generate(AssortmentConfig(days=120, seed=7, reserve=2))   # four tables, in memory
```

## 1. Business objective

The current report finds products that sell in stores but are missing online today. It can't say how long a product has been missing, whether its store stock was growing or shrinking, whether the gap has happened before, or whether it was intended.

M1A defines four datasets that could answer those questions, and tests whether they can be built around the existing data without changing any of it. It does not estimate lost sales or rank products. Gross product opportunity and net incremental revenue are different measures, and neither is calculated here.

## 2. Existing data limitations

| What exists | What is missing |
|---|---|
| Stock by SKU and location for one day, 2026-11-28 | Any earlier day by SKU |
| Weekly stock by class | SKU detail. It was generated separately and disagrees with the snapshot (section 8) |
| Catalog state today, with `offline_since` for 213 SKUs | Earlier gaps, restorations, publication dates and reasons |
| Every sale and shipment | Receipts, transfers, stock losses, and which stock is marked down |

Two properties of the frozen data shape everything below:

- **Sales are spread across nearly all stores.** Of 5,288 SKUs sold in stores over 24 months, only 34 sold in a single region.
- **The snapshot's list of stores is unrelated to where a SKU sells.** Stores with no row for a SKU today make a constant fifth of its store sales, right up to today:

  | Days before the as-of date | 0-6 | 7-27 | 28-90 | 91-365 | 366-730 |
  |---|---|---|---|---|---|
  | Units sold by stores with no row today | 19.7% | 19.9% | 19.9% | 19.8% | 19.8% |

  If those stores had really dropped the SKU, the share would fall toward zero.

## 3. Dataset contracts and grain

`contracts.py` is the only place columns and types are declared.

| Dataset | Grain | Main content |
|---|---|---|
| `inventory_daily` | business_date × sku_id | Opening, receipts, adjustments, consumption and closing stock for stores and distribution centers (DCs); clearance; stores open, carrying and stocked; available units and stores above reserve at 0 to 5 |
| `catalog_availability` | sku_id × effective_from | `is_active`, `is_online`, `is_purchasable`, `restriction_category`, original start, episode number |
| `onboarding_history` | sku_id × effective_from | One of ten generic stages |
| `publication_events` | sku_id × event_date | Previous and new status, event type, days in the previous state |

**Reserves are taken store by store**, `SUM(MAX(on_hand - reserve, 0))`, before adding up. Storing units and store counts at each reserve from 0 to 5 avoids keeping every SKU-store-day.

### Provenance

Four words, from strongest to weakest:

| Word | Meaning | Examples |
|---|---|---|
| `observed` | Stated by a frozen table, or a plain sum of its rows | A gap that starts at `offline_since`; units sold |
| `derived` | Follows from observed facts by a rule, with nothing assumed | Inactive after `discontinue_date`; the removal event at `offline_since` |
| `reconstructed` | An assumption that fills history the sources don't record | Online from launch until something says otherwise; first publication on the launch date |
| `simulated` | Invented by a random draw | Extra gaps, restrictions, onboarding stages, stock before today |

A fact and its explanation are labeled separately:

| Dataset | Columns |
|---|---|
| Catalog | `state_provenance` for the state over the whole interval; `restriction_provenance` for its reason; `observed_today` when today's catalog row confirms the last day |
| Onboarding | `provenance` for the stage; `catalog_provenance` for the catalog state behind it |
| Events | `event_provenance` for the change and its date; `type_provenance` for the label; `previous_state_provenance`, which also qualifies the duration |
| Offline episodes | `provenance` for the gap; `restriction_provenance` for its reason |
| Inventory | By column, in `INVENTORY_PROVENANCE`. Stock on the as-of date equals the observed snapshot |

For example, a recorded gap with an invented "store only" reason is `observed` with a `simulated` restriction. A recorded removal that only counts as a repeat because of an invented earlier gap is a `derived` event with a `simulated` label. No publication event is ever `observed`, because no source records one.

## 4. Temporal semantics

- "Today" is `retail_core.db.as_of_date()`. The system clock is never read.
- **Everything is decided on one fixed horizon: the 731 days ending on the as-of date.** `days` only chooses how much is returned. Availability, onboarding and events are generated for the horizon and then cut.
- Random draws are looked up by key (seed, SKU, store, day) and not drawn in sequence, so neither the window nor the batch size can shift them.
- Intervals include `effective_from` and exclude `effective_to`. An empty `effective_to` means still open.
- Units are consumed on the order date, when stock is committed. Short-picked units never left the shelf and are not consumed.

**What a shorter window changes:** only `effective_from`, which moves up to the first day returned. `interval_from` keeps the original start, and episode numbers, event labels and durations are those of the horizon.

**What stays unknown at any window length:** anything before the horizon.

| Case | Treatment |
|---|---|
| State began before the returned window, inside the horizon | Start is known: `interval_from` is earlier than `effective_from`. Not censored |
| State began before the horizon | `left_censored`. `interval_from` is the first day of the horizon, the latest the start can be |
| SKU already online when the horizon opens | No first-publication event |
| SKU listed before the horizon | `history_is_partial`: an earlier gap may exist, so a "removal" may be a repeat |
| Previous state began before the horizon | Duration is given, with `duration_is_minimum` true |
| Already offline when the horizon opens, then goes online | `publication_history_unknown`, not a first publication |
| Several gaps | `removal`, then `repeat_removal`; `offline_episodes()` numbers them |
| Never published | No event. The gap appears in `offline_episodes()` |
| Still offline today | No closing event. Marked `right_censored`; days so far include today |
| Discontinued | `discontinuation`, kept apart from `removal` |
| Temporary purchase hold | Page stays online but not purchasable, so there is no event |

Some diagnostics describe the returned window and do change with it, such as the clearance count in section 9 and the units in section 7.

## 5. Simulation methodology

**Stock.** Each unit is a lot with an arrival day and an end day. The end is known: the day it was consumed, or "still here" for today's snapshot. Only the arrival is simulated, drawn backward using the SKU's average holding time (stock ÷ units leaving per day over 56 days, steadied by its class) and moved to a replenishment day every 7, 14 or 28 days, or 56 for intermittent SKUs. A unit arrives at least a day before it is sold, unless it sold on the first day the store could carry it. Stock on any day is the number of open lots.

**Which stores carried a SKU** (`ranging_method="evidence"`, the default):

1. Today's stores are exactly the snapshot's rows.
2. A store with a row carried the SKU since the later of the SKU's launch and the store's opening.
3. A store that sold the SKU but has no row today also carried it, until its last recorded sale. It then sold through and stopped.
4. Discontinued SKUs and closed stores can't have a row. Stores that sold the SKU carried it; others are drawn at the rate seen today.
5. Items supplied by vendors are never carried as store stock.

**Distribution patterns.** Each style is proposed one pattern: stable, expanding, contracting, regional rollout or seasonal. A pattern is applied to a SKU only if none of its sales contradicts it. Otherwise the rules above apply. `ranging_method="pattern"` applies every pattern regardless and shows the conflict as pass-through. It exists to demonstrate the contract, not for reporting.

**Availability.** Launch, discontinuation and `offline_since` are taken as given. Extra gaps are proposed at random before looking at sales, then refused if any online order contradicts them (section 10).

**Onboarding.** Stages are fitted around the catalog. No cause is read from sales; some gaps are deliberately `Unknown`.

**Events.** Derived only from catalog intervals, so the two can't disagree. The validator checks this with separate logic.

## 6. Eligibility assumptions

- A SKU has inventory rows from launch until the day before discontinuation.
- A store counts as open from `open_date` until the day before `close_date`. Stocked ≤ carrying ≤ open always holds.
- `is_purchasable` means the catalog allowed a purchase. It does not mean the item was in stock.
- No commercial eligibility or classification is assigned. That belongs to M1B.
- A historical maximum of store distribution must later be an expanding maximum up to each date. It is not calculated here, and section 7 explains why this data can't support it.

### Clearance

No source says which stock is marked down. Only the price type of each sale is recorded, so four things are kept apart:

| Question | Where | Provenance |
|---|---|---|
| Did it sell at a clearance price? | `clearance_sales_units`, by day | observed |
| How much stock is on clearance now? | `clearance_units` = stock × clearance share of store units sold in the last 28 days | simulated, a proxy |
| Can the proxy tell? | `clearance_known`; `uncertain` in `diagnostics.clearance_status()` when nothing sold in those 28 days | derived |
| Can customers buy it online today? | `is_purchasable` in the catalog. Unrelated to clearance | reconstructed; today's value matches the catalog |

**Why the live report shows 21 clearance SKUs and the prototype shows no clearance stock.** The report's "Clearance" queue means *at least one clearance sale in the last 90 days*. Those 21 SKUs sold 65 units that way, the last on 2026-09-30. The proxy looks at the last 28 days, when the whole retailer had no clearance sales. Of the 21, 15 have sold only at other prices since, and 6 have not sold in stores at all and are marked uncertain. Both statements are correct and are not forced to match.

The proxy assumes stock is marked down in the same proportion as recent sales, and the same in every store. It reacts late when a markdown starts or ends, and it can't see marked-down stock that isn't selling.

## 7. Historical reconstruction limitations

### Store distribution

Share of units consumed at stores over 24 months:

| | Carried, has a row today | Carried, store closed or SKU discontinued | Carried, **known only from its own sales** | Vendor-supplied | Unsupported |
|---|---|---|---|---|---|
| Store sales | 75.8% | 5.0% | 18.3% | 0.8% | 8 units |
| Online orders fulfilled by stores | 75.3% | 4.3% | 19.9% | 0.6% | 4 units |
| Stable | 76.4% | 3.8% | 19.4% | 0.4% | 1 unit |
| Contracting | 76.3% | 5.1% | 18.1% | 0.6% | 7 units |
| Expanding | 75.8% | 5.1% | 18.4% | 0.7% | 0 |
| Regional rollout | 77.1% | 3.0% | 19.0% | 0.9% | 3 units |
| Seasonal | 71.6% | 8.4% | 17.6% | 2.4% | 1 unit |
| **All** | **75.7%** | **4.8%** | **18.7%** | **0.8%** | **12 units** |

Rows are labeled by the pattern *proposed*, which for most SKUs was refused.

Pass-through is the last two columns. In M1A it was 23.8%; it is now 0.8%, nearly all vendor items, which stores never stock. The 12 other units sold on the first day the store could carry the SKU, in a store with no row today.

**This does not make the store history credible.** The fall is true by construction: a store is said to have carried a SKU because it sold it. The mismatch in section 2 has moved, not gone. It now shows up as a decline that never happened:

| Average active, non-vendor SKU | 730 days ago | 365 | 90 | 28 | Today |
|---|---|---|---|---|---|
| Stores carrying | 55.7 | 52.7 | 47.9 | 45.8 | 44.6 |
| Of those, inferred from sales | 8.8 | 6.7 | 3.0 | 1.2 | 0 |

**Don't read "stores once carrying" against "stores carrying now" from this history.** Every SKU would appear to have lost about a fifth of its stores. `stores_carrying_inferred` shows how much of any count rests on this inference.

### Distribution patterns

| Pattern | SKUs proposed | Contradicted by sales | Compatible | Compatible and informative | Expected by chance |
|---|---|---|---|---|---|
| Regional rollout | 345 | 344 | 1 | 0 | 0.0 |
| Expanding | 875 | 871 | 4 | 0 | 1.3 |
| Contracting | 1,153 | 1,051 | 102 | 11 | 5.0 |
| Seasonal | 819 | 501 | 318 | 16 | 2.6 |

"Compatible" can simply mean the SKU sells too little to tell. "Informative" means at least three sales were expected in the store-days the pattern removes. The chance column assumes a steady pace of sales. Real sales rise and fall with seasons and launches, so the small excess for contracting and seasonal is not evidence of real exits. **No distribution pattern is treated as credible.**

### Other limits

- **It knows the future.** See section 10.
- **Stock-outs aren't modeled as lost sales.** Every recorded sale is served, so the history can't show demand that was missed.
- **Losses are assumed** to be 1% of units consumed at stores that carry the SKU. DC losses and transfers between stores are not simulated.
- **One spell per store and SKU.** A store that stopped and restarted a SKU is shown as carrying it throughout.

## 8. Inventory reconciliation strategy

The identity holds for every SKU and day, for stores and DCs:

`closing = opening + receipts + adjustments - consumption`

Because stock is a count of lots, it can't go negative, and today's total matches the snapshot without a balancing entry. The only adjustment is the simulated loss.

| Check on 24 months | Result |
|---|---|
| Store and DC balance, opening equals yesterday's close, negatives | 0 violations in 3,538,901 rows |
| Store stock today | 99,864 units, equal to the snapshot for every SKU |
| DC stock today | 94,828 units, equal to the snapshot for every SKU |
| Available units today at reserves 0 to 5, and stores carrying | Equal to the snapshot for every SKU |
| Consumption by SKU and day | Equal to the frozen transactions |

**Weekly class table: not reconciled, by decision.** Over 105 week-ends:

| Measure | Value |
|---|---|
| Reconstructed store stock ÷ weekly table, average | 78% (range 59% to 94%) |
| On the as-of date | 99,864 against 170,399 (59%) |
| Snapshot including DCs, as-of date | 194,692 (114%) |
| Sum of absolute class-week differences ÷ weekly total | 46% |
| Correlation of the weekly totals | 0.60 |
| Median correlation within a class | 0.61 |

The snapshot itself differs from the weekly table on the same day, so no reconstruction can match both. They should not appear side by side as one measure.

**Catalog boundary: documented, not fixed.** 213 SKUs have `offline_since` 2026-08-31, but their last online order is on 2026-08-29. The order generator stops one day before the catalog says the gap begins. Intervals use the catalog's date.

## 9. Scenario coverage

Support: A existing data, B compatible reconstruction, C needs a separate evaluation simulation (M1C), D needs a change to the shared retailer.

Designation says what may be believed:

- **credible:** read from the frozen tables.
- **demonstration:** generated without contradicting them, but invented. Fit to show a report working.
- **contradicted:** proposed, and refused every time.
- **deferred:** the contract supports it and the frozen sales don't. Left to M1C, whatever survived here.

Counts are SKUs, for seed 7 over 24 months.

| # | Scenario | Support | Designation | Proposed | Contradicted | Generated | Credible |
|---|---|---|---|---|---|---|---|
| 1 | Strong seller, substantial stock | A | credible | | | 198 | 198 |
| 2 | Strong seller, constrained | A | credible | | | 2 | 2 |
| 3 | Regional distribution | C | **deferred** | 345 | 344 | 1 | 0 |
| 4 | Contracting distribution | B | demonstration | 1,153 | 1,051 | 102 | 0 |
| 5 | Partial style availability | B | demonstration | 269 | 233 | 36 | 0 |
| 6 | Newly introduced (last 90 days) | A | credible | | | 56 | 56 |
| 7 | Clearance sales in the window | A | credible | | | 2,954 | 2,954 |
| 8 | Awaiting photography | B | demonstration | | | 32 | 0 |
| 9 | Ready to publish | B | demonstration | | | 22 | 0 |
| 10 | Restored online | B | demonstration | 2,601 | 2,491 | 110 | 0 |
| 11 | Recurring gap | B | demonstration | 1,662 | 1,619 | 12 | 0 |
| 12 | Intentional exclusion | B | demonstration | | | 6 | 0 |

In rows 5, 10 and 11, proposed and contradicted count SKU-level gaps, so a SKU can count more than once. Row 11's 12 SKUs have an invented gap before the real one.

**Also deferred to M1C:** expanding distribution (871 of 875 contradicted) and an onboarding delay after launch (all 59 proposals contradicted, because new products sell online almost at once). The contracts hold all three deferred scenarios, and tests cover them. `diagnostics.deferred_scenarios()` lists them.

Counts of invented scenarios move with the seed. Intentional exclusion, for example, is 6, 17 and 12 SKUs for seeds 7, 8 and 9.

## 10. Future-information and selection-bias risks

**Passing every check shows that the data agrees with itself. It is not evidence that any estimate made from it is accurate.** This history is a reconstruction suited to demonstrating reports.

### How gaps are accepted

- **A proposal** is one style and one date range. A "recurring" style makes up to three proposals, each judged alone.
- **It is kept** only if the frozen data has no online order for any affected SKU on any day of the range, it ends before the style's life or recorded gap does, and it is at least 14 days from another gap. It is kept whole or refused whole.
- **It is proposed before sales are read.** No gap is placed because sales were zero.

| Unit | Proposed | Kept |
|---|---|---|
| Proposals | 753 | 33 (4.4%) |
| Styles | 503 | 33 |
| SKU-level intervals | 3,680 | 122: 110 offline gaps and 12 purchase holds |

The 110 gaps add 110 removals and 110 restorations. The 213 recorded gaps add 213 removals.

| Segment | Proposals | Kept | Rate |
|---|---|---|---|
| Sales velocity, slowest quarter | 189 | 17 | 9.0% |
| Second quarter | 188 | 13 | 6.9% |
| Third quarter | 188 | 3 | 1.6% |
| **Fastest quarter** | 188 | **0** | **0.0%** |
| Product age 0-90 days | 88 | 2 | 2.3% |
| 91-365 days | 41 | 0 | 0.0% |
| 366-730 days | 25 | 0 | 0.0% |
| Over 730 days | 599 | 31 | 5.2% |
| Style of 1-4 SKUs | 425 | 13 | 3.1% |
| 5-8 SKUs | 190 | 14 | 7.4% |
| 9 or more SKUs | 138 | 6 | 4.3% |
| Gap up to 14 days | 172 | 17 | 9.9% |
| 15-28 days | 264 | 13 | 4.9% |
| Over 28 days | 317 | 3 | 0.9% |
| Partial style | 101 | 16 | 15.8% |
| Temporary | 134 | 5 | 3.7% |
| Recurring | 330 | 10 | 3.0% |
| Temporary hold | 129 | 2 | 1.6% |
| Onboarding delay | 59 | 0 | 0.0% |

Velocity is order days per SKU per week. **Kept gaps describe slow sellers, short gaps and parts of styles.** Some segments hold few proposals, so their rates are rough.

### Other risks

- **Future information.** Stock levels, holding times and past store lists all use facts from after the date they describe. Don't use this history as point-in-time features to test a forecast. The clearance proxy uses only trailing sales, but it multiplies reconstructed stock, so it carries the same problem.
- **No demand under a gap.** A kept gap has no orders because it was only allowed where there were none. Using it to test a lost-sales estimate would be circular.
- **Zero online orders does not mean unavailable.** The median SKU has a 66-day spell with none.
- **Invented reasons.** Onboarding stages and restrictions are random. Any pattern between stage and sales is chance.
- **Target leakage.** A channel ratio used to estimate a missing product must leave that product out of both the numerator and the denominator. This is for the later estimator milestone.

## 11. Performance measurements

Measured on one Windows laptop, each run in its own process. The 731-day run was repeated three times with nearly the same timing.

| Window | Load | Generate | Validate | Peak process memory | Inventory rows | Parquet (zstd) |
|---|---|---|---|---|---|---|
| 35 days | 0.4 s | 1.4 s | 0.5 s | 0.45 GB | 173,046 | 0.78 MB |
| 120 days | 0.4 s | 1.7 s | 0.6 s | 0.45 GB | 592,218 | 2.51 MB |
| 731 days | 0.4 s | 3.3 s | 1.7 s | **0.86 GB** (2.2 GB in M1A) | 3,538,901 | 14.83 MB |

At 731 days the other tables have 6,448 catalog rows, 9,668 onboarding rows and 1,296 events, about 0.1 MB together. File sizes were measured in memory; nothing was written.

**What reduced memory:** building SKUs in batches of 100, filling the final arrays in place, 16-bit store counts, and validating a tenth of the SKUs at a time.

| Batch size | Generate | Peak memory, generate and validate |
|---|---|---|
| 100 (default) | 3.3 s | 0.86 GB |
| 500 | 4.2 s | 0.96 GB |
| 1,500 | 4.7 s | 1.21 GB |
| All SKUs | 4.9 s | 1.91 GB |

- `inventory_batches()` yields the rows without holding them all. Peak memory was then 0.45 GB, no more than loading the source tables. The rows are identical at every batch size.
- **Pipeline impact (sum of measured steps):** about 6.5 seconds with writing, or 4% of the three-minute target.
- Short windows take longer than in M1A (1.7 s against 1.1 s for 120 days) because the whole horizon is always worked out.
- **SKU-store-day alternative (extrapolated, not measured):** about 303 million rows and 585 MB.

## 12. Shared dependencies

Reads through `retail_core.db`: `dim_product`, `dim_store`, `dim_online_catalog`, `fact_inventory_snapshot`, `fact_order_lines`, `fact_shipment_lines`. No shared code was changed and no package was added. `data/ground_truth.json` is never opened.

## 13. Deferred work

**M1B, integration:** where the tables are stored and registered, commercial classification, and how simulated history is labeled wherever it is shown.

**M1C, separate evaluation simulation.** Now built, and described in its own section below. The estimator comparison was not part of it and is still to do. The original list:

- Regional and expanding distribution, onboarding delays, and gaps for busy products.
- Store distribution that sales actually follow. Historical maximum against current distribution can only be shown credibly there.
- Demand that continues while a product is unavailable, and gaps placed without regard to sales.
- A fair comparison of four estimators: seven-day online penetration, current online-to-store ratio, a store-sales baseline, and a peer-only ratio that leaves out the target products.

## 14. Decisions requiring product-owner approval

1. **Historical store counts.** Recommended: leave them out of any M1B screen, because the decline they show is an artifact. If shown, show `stores_carrying_inferred` beside them.
2. **Simulated reasons for real gaps.** Recommended: show them only with a "simulated" label, or leave them out.
3. **Clearance.** Recommended: label the report's queue "sold on clearance in the last 90 days", and show current clearance stock only as a proxy with its uncertain cases.
4. **The weekly class table.** Recommended: keep it for its current use and never combine it with this history.
5. **The one-day catalog boundary.** Recommended: leave it frozen and documented.
6. **M1C as a separate environment.** Approved and built; see the M1C section.

---

# M1C: controlled synthetic business simulation

**Status: in use for two labeled examples.** The report's "Missing online" tab shows them through `assortment/examples.py`, which reads the observable tables only. Everything else here is isolated. This is a second, separate world for testing methods, not a replacement for the retailer behind the live report. It borrows that retailer's product and store identities and invents its own history. Every number in it is an invented assumption, and no commercial result was used to set one.

Code: `analytics_sql/assortment/controlled/`. Tests: `tests/test_assortment_controlled.py`.

```python
from analytics_sql.assortment.controlled.config import ControlledConfig
from analytics_sql.assortment.controlled.observable import simulate
from analytics_sql.assortment.controlled.evaluation import simulate_with_truth     # evaluation code only

seen = simulate(ControlledConfig(seed=11))                    # seven tables, in memory
seen, truth = simulate_with_truth(ControlledConfig(seed=11))  # the same seven, and what really happened
```

## C1. How it differs from the M1A.1 reconstruction

| | M1A.1 reconstruction | M1C simulation |
|---|---|---|
| Direction | Backward, from today's stock and frozen sales | Forward, one day at a time |
| Sales | The frozen retailer's | Its own. They never match the live report |
| Matches today's stock and catalog | Yes | No, by design |
| Store distribution | Inferred, and mostly contradicted by sales | Decided first; sales follow from it |
| Gaps | Only where there were no orders | Placed without regard to sales |
| Demand during a gap | Unknown | Known, on the evaluation side only |
| Point-in-time features | Not valid | Valid |
| Use | Show how a report could look | Test whether a method works |

## C2. Forward architecture

| Module | Job |
|---|---|
| `world` | Reads `dim_product`, `dim_store` and `dim_promotion` (scope, dates and discount). No fact table |
| `plan` | Decisions and customer taste: launches, store ranges, catalog, onboarding, demand rates |
| `engine` | The daily loop: stock, customers, orders |
| `observable` | The seven tables a business would have |
| `evaluation` | The hidden truth and the paired counterfactual. Evaluation code only |
| `validation` | `validate` uses observable tables only. `reconcile` checks them against the truth |
| `diagnostics` | Summaries and scenario coverage |

The plan is built first, but the engine reads each decision only on its day. It looks ahead at one thing, the calendar season, which everybody knows. Launch and discontinuation dates come from the product table, and clearance starts 28 to 70 days before a product ends. A business plans these too. Active products without an end date get an invented one, so that some are on clearance today.

## C3. Dataset contracts and grain

Names start with `controlled_` in `Observable.tables()`, and every row has a `simulation` column such as `controlled-s11-h731`.

| Table | Grain | Holds |
|---|---|---|
| `inventory_daily` | date, SKU | Stock and every movement at stores and DCs, units left at reserves 1 to 5, and counts of stores assigned, carrying, stocked, above each reserve and selling |
| `store_transactions` | date, SKU, store, price type | Units, price, sales |
| `online_transactions` | date, SKU, shipping node | Units, price, sales |
| `store_assortment` | SKU, store, start | Intended range. End dates are exclusive |
| `catalog_availability` | SKU, start | Active, online, purchasable, restriction, offline episode |
| `onboarding_history` | SKU, start | One of ten stages |
| `publication_events` | SKU, date | Derived from the catalog, with the M1A.1 rules |

Five ideas about stores are kept apart: **assigned** (meant to carry it), **carrying** (assigned, or still selling off), **stocked** (has a unit), **above reserve**, and **selling** (sold one that day). An intermittent product can be assigned to 53 stores and stocked in 49.

## C4. Timeline and order of events

- The history ends on `as_of_date()`, 2026-11-28, and covers up to 731 days. A 119-day warm-up runs first and is not returned, so that opening stock has worked through.
- `days` cuts what is returned and changes nothing in it. `horizon` changes the length of the world, so it makes a different one.
- Each day runs in this order:

1. Calendar and prices
2. Stores join or leave a range
3. Deliveries arrive
4. The catalog state is read
5. Store customers buy
6. Waiting customers retry, then new online customers arrive
7. Online orders are checked against the stock that can be promised
8. Customers who were turned away substitute, go to a store, wait or give up
9. Online orders leave a DC, then stores with stock above the reserve
10. Shelf losses
11. Store and vendor orders, from sales seen up to tonight
12. After closing, exited stores return stock and ended products are cleared out
13. The day is recorded

A delivery can be sold the day it arrives. An order placed tonight arrives 2 to 5 days later from a DC, or 21 to 35 days later from a vendor.

## C5. Business assumptions

All are settings in `ControlledConfig` or constants in the code.

| Area | Assumption |
|---|---|
| Reserve | 2 units a store, adjustable from 0 to 5, for everything or by class |
| Replenishment | Weekly. A store holds a shelf minimum plus 14 days of expected sales |
| Vendors | Deliver 60% to 100% of an order. 8% of styles have four months of short supply |
| Shelf losses | 0.02% a day for each unit |
| Sell-through | A store that leaves a range sells what is left at clearance for 28 days, then returns it |
| Clearance | 40% off, and demand rises by 1.6 times. The buyers stop ordering |
| Interruptions | One every two years for a typical style; 6% of styles have eight times as many |
| Launch delays | 40% of launches are held at one onboarding stage |
| Drop-ship items | Online only, sent by the vendor, and never out of stock |

## C6. Inventory mechanics

```
stores: close = open + deliveries + first deliveries - store sales - online orders picked - losses - returns - disposals
DCs:    close = open + vendor deliveries + returns and diverted deliveries - sent to stores - online orders - disposals
```

- Every movement has its own column, and there is no balancing entry. Stock on its way to a store is counted once, as in transit.
- Orders use a 28-day smoothed average of **observed** sales. The first order uses the buyers' expectation, which is the true rate with a random error. Unmet demand never reaches the replenishment logic.
- The reserve is taken store by store before adding up. It applies to online orders only: a store may sell its last unit.
- `clearance_units` is real marked-down stock here, not the M1A.1 proxy.

## C7. Distribution mechanics

Median stores with stock, seed 11, 24 months:

| Pattern | SKUs | Now | Highest to date | Now ÷ highest |
|---|---|---|---|---|
| Chain-wide | 1,809 | 52 | 54 | 0.96 |
| Regional | 770 | 15 | 15 | 0.97 |
| Selected stores | 692 | 15 | 15 | 1.00 |
| Expanding | 467 | 50 | 51 | 0.98 |
| Contracting | 491 | 15 | 54 | 0.28 |
| Seasonal | 452 | 16 | 54 | 0.29 |
| Intermittent | 167 | 49 | 55 | 0.91 |

These are the 4,848 SKUs on sale today that stores can carry. The other 461 of the 5,309 had ended by then (365) or are drop-ship and have no stores (96).

**The pair that matters.** In one class, SKU 200518 is in 13 stores and was never in more. SKU 200416 is in 13 stores and was in 57. Today's stock cannot tell them apart; the running maximum can. There are 232 such pairs with the same class and store count (13 to 17 stores now, peaks of up to 17 against more than 50). The pattern name is hidden, so a report has to work this out from the observable tables.

A low ratio alone does not mean decline: seasonal products look the same out of season.

## C8. Catalog and onboarding mechanics

The function that places gaps is given no demand rate, so best sellers are hit as often as slow ones:

| Online demand | SKUs with a gap |
|---|---|
| Slowest quarter | 73% |
| Second | 71% |
| Third | 70% |
| Fastest quarter | 70% |

These are separate facts: a product record exists, is active, is online, can be bought, is in stock, and is restricted. A purchase hold leaves the page online and blocks the sale.

Coverage at full scale, seed 11. **Thin** means fewer than 20 styles, too few for conclusions about that scenario alone.

| # | Scenario | Styles | SKUs | Open today | Fastest-quarter SKUs | Status |
|---|---|---|---|---|---|---|
| 1 | In stores before online | 65 | 351 | 2 | 22 | supported |
| 2 | Delayed by photography | 11 | 54 | 0 | 2 | **thin** |
| 3 | Awaiting content | 68 | 203 | 27 | 25 | supported |
| 4 | Ready but unpublished | 11 | 57 | 2 | 5 | **thin** |
| 5 | Missing sizes or colors | 217 | 709 | 62 | 69 | supported |
| 6 | Temporary interruption | 312 | 1,564 | 36 | 100 | supported |
| 7 | Recurring interruption | 55 | 282 | 16 | 23 | supported |
| 8 | Missing, later published | 91 | 473 | 0 | 31 | supported |
| 9 | Intentional exclusion | 27 | 148 | 142 | 10 | supported |
| 10 | Clearance | 40 | 212 | 42 | 9 | supported |
| 11 | Discontinuation | 76 | 365 | 0 | 0 | supported |
| 12 | Unexplained | 290 | 1,277 | 79 | 92 | supported |

Rows 2 and 4 are thin because few styles launch inside the window, and launches are where those delays occur. The high-demand version of row 2 rests on 2 SKUs. Raising `delay_share` or pooling seeds fixes this; the default was left alone.

## C9. Demand generation

- Each SKU has a store rate and an online rate, built from class, style, size and price. The online share is drawn separately from popularity, so strong-in-stores, weak-online products exist, and the reverse.
- Season, promotion, day of week, weekly noise, regional taste and store size move the rates. 10% of styles are sparse and 5% are emerging.
- Online demand does not depend on whether the item is listed. Store demand arises only where a store carries the item.
- Each draw is looked up by seed, SKU, store and day, so the same customers turn up whatever the catalog or stock does.
- The observed online share by class has a median of 46%, with a range of 34% to 67% between the 10th and 90th percentiles. Nothing was adjusted to suit an estimator, and none has been run on it.

## C10. Customer substitution

What an online customer does when a purchase can't take place. **These shares are invented, and they drive every commercial result.**

| Cause | Substitute | Go to a store | Wait | Give up |
|---|---|---|---|---|
| Not on the site | 35% | 15% | 10% | 40% |
| Restricted or on hold | 35% | 25% | 5% | 35% |
| Out of stock | 30% | 15% | 20% | 35% |

These are intentions, and they can fail:

- **Substitute:** another listed item with stock, in the same class, at half to twice the price. 60% look within the style first. If the item found does not qualify, the sale is lost.
- **Store:** one open store is tried. It must have a unit on the shelf.
- **Wait:** one retry for the same SKU after 7 to 28 days. Requests still waiting on the as-of date are `unresolved`.

Each prevented unit ends exactly one way. Seed 11, warm-up included, in fictional money:

| Outcome | Units | Value of what was wanted | Value of what was bought |
|---|---|---|---|
| Prevented | 654,092 | 25.67M | 11.06M |
| Substituted | 201,292 | 7.76M | 7.68M |
| Shifted to a store | 73,056 | 2.83M | 2.83M |
| Recovered later | 13,805 | 0.54M | 0.55M |
| Lost | 365,055 | 14.51M | 0 |
| Unresolved | 884 | 0.03M | 0 |

By cause: 487,193 units not on the site, 138,305 restricted and 28,594 out of stock.

## C11. Commercial measures and the counterfactual

| Measure | Source | Caution |
|---|---|---|
| Prevented, substituted, shifted, recovered, lost, unresolved | `evaluation.measures` | Hidden from any report |
| Online sales after a publication | `diagnostics.after_publication` | Observable, and **not** incremental |
| Net incremental revenue | `evaluation.paired_effect` | True only inside this model |

`paired_effect` runs the same customers twice, with and without the gaps of the SKUs you name, and compares all sales in their classes.

**Example:** every SKU in the lowest-numbered class that had a temporary interruption, 44 SKUs, full horizon, all their gaps removed.

| | Value |
|---|---|
| Online demand prevented, at the wanted price | 12,138 |
| Change in sales of those SKUs | +9,334 |
| Change in the rest of the class | -4,323 |
| **Net change** | **+5,011** |

The net effect is 41% of the prevented demand. That share follows from the invented responses above and says nothing about a real business.

**Limits of the counterfactual:**

- It removes all of a SKU's gaps while on sale, deliberate exclusions included.
- Replenishment responds too, so a small part of the change is stock moving, not customers.
- Effects of separate SKUs do not add up, because substitutes compete. Test a group as a group.
- It covers revenue, not margin or the cost of publishing.

## C12. Truth isolation

- Nothing under `observable`, `engine`, `plan`, `world` or `config` imports `evaluation`. A test checks it.
- Observable columns carry no pattern, scenario, cause or demand. Unexplained gaps show the stage "Unknown".
- Asking for the truth attaches a recorder to the same run. A test shows the observable tables are identical either way.
- The code never opens `ground_truth.json` or reads the promotion table's `planted_lift`, and it writes no files.
- **This guards against mistakes, not intent.** Anyone with the code and seed can regenerate the truth, and `Plan` holds hidden rates. Method code should be given the seven tables and nothing else.

**For M3:** develop on some seeds and keep others, or the last months, untouched until the final test. Every truth table has a SKU key, so results can be split by style, class, division, gap episode, speed, stock, distribution, gap length and lifecycle.

## C13. Reproducibility and causality

| Claim | How it is tested |
|---|---|
| Same seed, same tables; another seed, another valid world | Exact comparison |
| Batch size, returned window and other classes change nothing | Exact comparison |
| No global random state, and inputs unchanged | Compared before and after |
| Nothing changes before its cause | Six changes are made 45 days before the end: catalog, demand, stores leaving, stores joining, clearance and promotions. All earlier rows stay identical |
| Orders follow sales | After a demand jump, DC deliveries can't change for 21 days |

At full scale, seeds 11 and 12 both pass every check. Results move a lot between seeds: prevented units are 654,092 and 913,332. Don't draw conclusions from one seed.

## C14. Performance

One Windows laptop, running on battery. All 5,309 SKUs that were on sale in the 24 months.

| Run | Time | Peak memory | Inventory rows |
|---|---|---|---|
| 90 days | 7.8 s | 0.28 GB | 445,054 |
| 180 days | 12.0 s | 0.49 GB | 884,713 |
| 365 days | 20.0 s | 0.81 GB | 1,780,270 |
| 731 days | 47.4 s | 1.09 GB | 3,538,901 |
| 731 days, with truth | 40.4 s | 1.44 GB | 3,538,901 |

- Each 731-day run had its own process. The three shorter runs shared one, so their memory is a running peak.
- The 731-day runs were timed once each. Recording the truth adds work, so the faster time with it shows how much this machine varies: allow 40 to 50 seconds.
- All checks add 6.9 seconds. Simulating and checking takes about 55 seconds, or 30% of the three-minute target.
- The seven tables come to 54.9 MB as Parquet (zstd), measured in memory. `inventory_daily` is 37.7 MB of that.
- Time grows roughly in line with days. Classes can be run separately with identical results.

Full-scale run, on request only: `python -m analytics_sql.assortment.controlled [days]`.

## C15. Known limitations

- Store demand exists only where a product is carried, so the effect of putting it in more stores can't be measured.
- A waiting customer retries once. A store shopper tries one store. Neither returns another way.
- A store shopper who finds an empty shelf is counted as unmet store demand, with no substitution.
- Substitution stays inside a class, and online demand is national.
- A store has one planned stay in a range, except for seasonal products. There are no transfers between stores, customer returns or competitor effects.
- Substitute purchases count as observed sales of the substitute, so its own online history is slightly inflated while a neighbor is missing. A real retailer has the same problem, and a method has to cope with it.

## C16. Future M1B integration

- Keep the two histories apart. The live report describes the frozen retailer, and mixing in M1C stock or sales would make its numbers disagree with each other.
- If M1C results are shown, show them as a method test, labeled "simulated", with the seed named.
- If stored, use a separate folder and the `controlled_` prefix. Never store the truth in `data/*.parquet`.
- M1B can reuse the contracts, `diagnostics.peak_stores` and the publication-event rules, which work on both worlds.

## C17. Decisions requiring product-owner review

1. **Customer response shares (C10).** Recommended: accept them for testing, and report every later result under at least two alternative sets.
2. **Pattern shares and gap frequency.** Recommended: accept.
3. **Default reserve of 2 units.** Recommended: accept. Stock that can be promised falls from 674,138 units with no reserve to 346,728 at 2 and 52,392 at 5.
4. **Thin scenarios.** Recommended: pool several seeds in M3 instead of raising the launch-delay share.
5. **Which seeds are held back for the final test.** Recommended: choose them before any estimator is written.
