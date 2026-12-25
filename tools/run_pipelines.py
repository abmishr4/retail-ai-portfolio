"""Run every product's batch pipeline in dependency order.

A product joins by exposing `<package>.pipeline:run()` that writes to
artifacts/<slug>/. Products without a pipeline are skipped.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "packages" / "retail_sim", ROOT / "packages" / "retail_core", ROOT / "web",
          *sorted((ROOT / "products").glob("*"))]:
    sys.path.insert(0, str(p))

# Order matters: next-purchase reads also-bought; fulfillment reads demand forecasts.
ORDER = ["also_bought", "next_purchase", "catsearch_rank", "demand_forecast", "fulfillment_forecast", "analytics_sql"]


def main(only: list[str] | None = None) -> None:
    for pkg in ORDER:
        if only and pkg not in only:
            continue
        try:
            mod = importlib.import_module(f"{pkg}.pipeline")
        except ModuleNotFoundError as e:
            if pkg in str(e):
                print(f"- {pkg}: no pipeline yet, skipped")
                continue
            raise
        t = time.time()
        mod.run()
        # Optional scoring against the planted truth, shown on the product's metrics tab.
        if importlib.util.find_spec(f"{pkg}.planted"):
            importlib.import_module(f"{pkg}.planted").main()
        print(f"+ {pkg}: done in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
