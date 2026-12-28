"""Full-scale benchmark and diagnostics, run by hand: python -m analytics_sql.assortment.controlled [days]. Writes nothing."""
from __future__ import annotations

import sys
import time

from . import diagnostics
from .config import HORIZON, ControlledConfig
from .evaluation import simulate_with_truth
from .validation import failures, reconcile, validate
from .world import load_world


def main() -> None:
    world, clock = load_world(), time.perf_counter()
    cfg = ControlledConfig(horizon=(days := int(sys.argv[1]) if len(sys.argv) > 1 else HORIZON), days=days)
    obs, truth = simulate_with_truth(cfg, world)
    print(f"{cfg.simulation_id}: simulated in {time.perf_counter() - clock:.1f} s; failed checks: {failures(validate(obs, world) | reconcile(obs, truth, world))}")
    for name, table in (diagnostics.observed(obs, world) | diagnostics.hidden(obs, truth, world)).items():
        print(f"\n{name}\n{table.to_string()}")


if __name__ == "__main__":
    main()
