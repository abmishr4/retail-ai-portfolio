"""Simulation settings. Every run with the same config produces identical data."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    # History window. The end date is the "as-of" date every demo anchors to,
    # so results never depend on the day the generator is run.
    start: date = date(2023, 1, 29)   # first day of fiscal 2023
    end: date = date(2026, 11, 28)    # a Saturday (fiscal week end)
    # scale multiplies order volume and customer counts. 1.0 is the published
    # dataset (~1.9M order lines); tests use ~0.03.
    scale: float = 1.0
    n_stores: int = 60
    base_customers: int = 60_000
    # Average orders per store per day and online orders per day at scale 1.0.
    store_orders_per_store_day: float = 6.0
    online_orders_per_day: float = 260.0
    # Planted-signal switches (documented in ground_truth.json).
    driver_window_days: int = 42
    extra: dict = field(default_factory=dict)

    @property
    def n_customers(self) -> int:
        return max(500, int(self.base_customers * min(1.0, max(self.scale, 0.05))))
