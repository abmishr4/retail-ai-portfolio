"""python -m retail_sim --out data --scale 1.0"""
import argparse

from .build import build
from .config import SimConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic retailer dataset.")
    ap.add_argument("--out", default="data")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build(SimConfig(seed=a.seed, scale=a.scale), a.out)


if __name__ == "__main__":
    main()
