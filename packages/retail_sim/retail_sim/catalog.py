"""Product hierarchy, stores and customers for a fictional general-merchandise retailer.

All names (brands, store names, products) are invented for this demo.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

# (division, department, class, base_price, season_profile, noun, replenish_days, drop_ship)
CLASSES = [
    ("Apparel", "Womens Apparel", "Womens Tops", 32, "flat", "Tee", None, False),
    ("Apparel", "Womens Apparel", "Womens Bottoms", 45, "flat", "Jean", None, False),
    ("Apparel", "Womens Apparel", "Dresses", 58, "summer", "Dress", None, False),
    ("Apparel", "Mens Apparel", "Mens Tops", 30, "flat", "Crew Tee", None, False),
    ("Apparel", "Mens Apparel", "Mens Bottoms", 48, "flat", "Chino", None, False),
    ("Apparel", "Mens Apparel", "Mens Polos", 40, "summer", "Polo", None, False),
    ("Apparel", "Outerwear", "Jackets", 95, "winter", "Jacket", None, False),
    ("Apparel", "Outerwear", "Fleece", 55, "winter", "Fleece Pullover", None, False),
    ("Apparel", "Outerwear", "Rainwear", 70, "spring", "Rain Shell", None, False),
    ("Apparel", "Kids Apparel", "Kids Tops", 18, "bts", "Kids Tee", None, False),
    ("Apparel", "Kids Apparel", "Kids Bottoms", 22, "bts", "Kids Jogger", None, False),
    ("Apparel", "Kids Apparel", "Kids Outerwear", 45, "winter", "Kids Puffer", None, False),
    ("Footwear", "Womens Footwear", "Womens Sneakers", 75, "flat", "Sneaker", None, False),
    ("Footwear", "Womens Footwear", "Womens Sandals", 45, "summer", "Sandal", None, False),
    ("Footwear", "Womens Footwear", "Womens Boots", 110, "winter", "Ankle Boot", None, False),
    ("Footwear", "Mens Footwear", "Mens Sneakers", 80, "flat", "Runner", None, False),
    ("Footwear", "Mens Footwear", "Mens Boots", 120, "winter", "Work Boot", None, False),
    ("Footwear", "Mens Footwear", "Mens Sandals", 40, "summer", "Slide", None, False),
    ("Footwear", "Kids Footwear", "Kids Sneakers", 50, "bts", "Kids Sneaker", None, False),
    ("Footwear", "Kids Footwear", "Kids Sandals", 28, "summer", "Kids Sandal", None, False),
    ("Footwear", "Socks & Care", "Socks", 12, "flat", "Sock 6-Pack", 120, False),
    ("Footwear", "Socks & Care", "Shoe Care", 10, "flat", "Shoe Cleaner Kit", None, False),
    ("Home & Kitchen", "Kitchen", "Cookware", 85, "holiday", "Skillet Set", None, False),
    ("Home & Kitchen", "Kitchen", "Kitchen Utensils", 18, "flat", "Utensil Set", None, False),
    ("Home & Kitchen", "Kitchen", "Small Appliances", 110, "holiday", "Blender", None, False),
    ("Home & Kitchen", "Bed & Bath", "Bedding", 75, "flat", "Sheet Set", None, False),
    ("Home & Kitchen", "Bed & Bath", "Bath Towels", 28, "flat", "Towel Set", None, False),
    ("Home & Kitchen", "Bed & Bath", "Pillows", 35, "flat", "Pillow", None, False),
    ("Home & Kitchen", "Home Decor", "Wall Decor", 45, "holiday", "Framed Print", None, False),
    ("Home & Kitchen", "Home Decor", "Candles", 16, "holiday", "Candle", None, False),
    ("Home & Kitchen", "Home Decor", "Storage", 30, "bts", "Storage Bin", None, False),
    ("Home & Kitchen", "Pantry & Cleaning", "Coffee & Tea", 14, "flat", "Coffee Beans", 30, False),
    ("Home & Kitchen", "Pantry & Cleaning", "Cleaning Supplies", 9, "flat", "Cleaner", 45, False),
    ("Home & Kitchen", "Pantry & Cleaning", "Water Filters", 25, "flat", "Filter 3-Pack", 75, False),
    ("Outdoor & Garden", "Outdoor Cooking", "Grills", 320, "summer", "Gas Grill", None, True),
    ("Outdoor & Garden", "Outdoor Cooking", "Grill Accessories", 22, "summer", "Grill Tool Set", None, False),
    ("Outdoor & Garden", "Outdoor Cooking", "Grill Fuel", 19, "summer", "Charcoal Bag", 30, False),
    ("Outdoor & Garden", "Patio", "Patio Furniture", 420, "summer", "Patio Set", None, True),
    ("Outdoor & Garden", "Patio", "Outdoor Lighting", 35, "summer", "String Lights", None, False),
    ("Outdoor & Garden", "Patio", "Patio Decor", 28, "summer", "Outdoor Rug", None, False),
    ("Outdoor & Garden", "Garden", "Garden Tools", 30, "spring", "Pruner", None, False),
    ("Outdoor & Garden", "Garden", "Planters", 24, "spring", "Planter", None, False),
    ("Outdoor & Garden", "Garden", "Lawn Fertilizer", 32, "spring", "Lawn Food", 45, False),
    ("Outdoor & Garden", "Outdoor Seasonal", "Snow Tools", 40, "winter", "Snow Shovel", None, False),
    ("Outdoor & Garden", "Outdoor Seasonal", "Coolers", 55, "summer", "Cooler", None, False),
    ("Outdoor & Garden", "Outdoor Seasonal", "Patio Heaters", 180, "winter", "Patio Heater", None, True),
]

COST_RATIO = {"Apparel": 0.46, "Footwear": 0.52, "Home & Kitchen": 0.55, "Outdoor & Garden": 0.58}

BRANDS = {
    "Apparel": ["Larkspur Lane", "Northvale", "Juniper Row", "Saltmarsh"],
    "Footwear": ["Stridewell", "Pebblestep", "Ridgeway Works", "Bounce Lab"],
    "Home & Kitchen": ["Hearthfield", "Linenwood", "Kettle & Crumb", "Brindlecot"],
    "Outdoor & Garden": ["Emberline", "Greenhollow", "Patio Haus", "Frostnettle"],
}
PRIVATE_LABEL = "House Basics"
TIERS = {"good": 0.7, "better": 1.0, "best": 1.55}
ADJECTIVES = ["Classic", "Essential", "Everyday", "Signature", "Heritage", "Lightweight",
              "Premium", "Compact", "Ultra", "Relaxed", "Studio", "Coastal", "Summit", "Urban"]
COLORS = ["Black", "Navy", "Grey", "White", "Olive", "Sand", "Red", "Blue", "Green", "Charcoal"]

# Class pairs bought together on purpose (planted ground truth for recommenders).
COMPLEMENTS = {
    "Grills": ["Grill Accessories", "Grill Fuel"],
    "Cookware": ["Kitchen Utensils"],
    "Small Appliances": ["Coffee & Tea"],
    "Bedding": ["Pillows", "Bath Towels"],
    "Womens Sneakers": ["Socks"],
    "Mens Sneakers": ["Socks"],
    "Kids Sneakers": ["Socks"],
    "Womens Boots": ["Shoe Care"],
    "Mens Boots": ["Shoe Care"],
    "Patio Furniture": ["Outdoor Lighting", "Patio Decor"],
    "Garden Tools": ["Planters"],
    "Womens Tops": ["Womens Bottoms"],
    "Mens Tops": ["Mens Bottoms"],
    "Kids Tops": ["Kids Bottoms"],
    "Jackets": ["Fleece"],
}

# (DMA, state, census region)
DMAS = [
    ("Boston", "MA", "Northeast"), ("New York", "NY", "Northeast"),
    ("Philadelphia", "PA", "Northeast"), ("Pittsburgh", "PA", "Northeast"),
    ("Washington", "DC", "South"), ("Atlanta", "GA", "South"), ("Charlotte", "NC", "South"),
    ("Orlando", "FL", "South"), ("Tampa", "FL", "South"), ("Nashville", "TN", "South"),
    ("Chicago", "IL", "Midwest"), ("Columbus", "OH", "Midwest"), ("Detroit", "MI", "Midwest"),
    ("Minneapolis", "MN", "Midwest"), ("Kansas City", "MO", "Midwest"),
    ("Denver", "CO", "West"), ("Phoenix", "AZ", "West"), ("Salt Lake City", "UT", "West"),
    ("Seattle", "WA", "West"), ("Portland", "OR", "West"), ("Sacramento", "CA", "West"),
]
REGIONS = ["Northeast", "South", "Midwest", "West"]
STORE_SUFFIXES = ["Commons", "Crossing", "Station", "Plaza", "Market", "Square", "Park", "Village"]
DC_NODES = {"East": 901, "West": 902}
DROP_SHIP_NODE = 950


def build_classes() -> pd.DataFrame:
    rows = []
    div_ids = {d: i + 1 for i, d in enumerate(dict.fromkeys(c[0] for c in CLASSES))}
    dept_ids = {d: i + 1 for i, d in enumerate(dict.fromkeys(c[1] for c in CLASSES))}
    for i, (div, dept, cls, price, season, noun, repl, drop) in enumerate(CLASSES):
        rows.append({
            "class_id": 100 + i, "class_name": cls, "department_id": 10 + dept_ids[dept],
            "department_name": dept, "division_id": div_ids[div], "division_name": div,
            "base_price": float(price), "season_profile": season, "noun": noun,
            "replenish_days": repl, "drop_ship": drop, "cost_ratio": COST_RATIO[div],
        })
    return pd.DataFrame(rows)


def build_products(rng: np.random.Generator, classes: pd.DataFrame, start: date, end: date):
    """Styles (sellable products) and SKUs (style x color x size)."""
    span = (end - start).days
    styles, skus = [], []
    style_id, sku_id = 10_000, 200_000
    for c in classes.itertuples():
        n_styles = 26 if c.division_name in ("Apparel", "Footwear") else 22
        brands = BRANDS[c.division_name] + [PRIVATE_LABEL]
        sizes = (["S", "M", "L", "XL"] if c.division_name == "Apparel"
                 else ["6", "7", "8", "9", "10", "11"] if c.division_name == "Footwear" else ["OS"])
        order = rng.permutation(n_styles)
        for k in range(n_styles):
            brand = brands[k % len(brands)]
            tier = "good" if brand == PRIVATE_LABEL else rng.choice(["good", "better", "best"], p=[0.3, 0.45, 0.25])
            price = round(c.base_price * TIERS[tier] * float(rng.lognormal(0, 0.12))) - 0.01
            price = max(price, 4.99)
            model = f"{brand[:2].upper()}{rng.integers(100, 999)}"
            adj = ADJECTIVES[rng.integers(len(ADJECTIVES))]
            # 70% evergreen, 18% launched during history, 12% discontinued during history.
            r = rng.random()
            launch = start - timedelta(days=int(rng.integers(30, 900)))
            discontinue = None
            if r > 0.70 and r <= 0.88:
                launch = start + timedelta(days=int(rng.integers(60, span - 60)))
            elif r > 0.88:
                discontinue = start + timedelta(days=int(rng.integers(150, span - 30)))
            styles.append({
                "style_id": style_id, "class_id": c.class_id, "brand": brand, "tier": tier,
                "style_name": f"{brand} {adj} {c.noun} {model}", "model_number": model,
                "list_price": price, "unit_cost": round(price * c.cost_ratio * float(rng.uniform(0.9, 1.1)), 2),
                "launch_date": launch, "discontinue_date": discontinue,
                "popularity_rank": int(order[k]) + 1,
                "evergreen": r <= 0.70,
            })
            n_colors = 1 + int(rng.random() < 0.5) + int(rng.random() < 0.2)
            for color in rng.choice(COLORS, size=n_colors, replace=False):
                for size in sizes:
                    skus.append({"sku_id": sku_id, "style_id": style_id, "color": str(color), "size": size})
                    sku_id += 1
            style_id += 1
    styles = pd.DataFrame(styles)
    for c in ("launch_date", "discontinue_date"):
        styles[c] = pd.to_datetime(styles[c])
    return styles, pd.DataFrame(skus)


def build_stores(rng: np.random.Generator, n_stores: int, start: date, end: date) -> pd.DataFrame:
    rows = []
    span = (end - start).days
    dma_weights = rng.uniform(0.6, 1.6, len(DMAS))
    dma_idx = rng.choice(len(DMAS), size=n_stores, p=dma_weights / dma_weights.sum())
    dma_idx[: len(DMAS)] = np.arange(len(DMAS))  # every market gets at least one store
    per_dma: dict[str, int] = {}
    for i in range(n_stores):
        dma, state, region = DMAS[dma_idx[i]]
        k = per_dma[dma] = per_dma.get(dma, -1) + 1  # nth store in this market: keeps names unique
        suffix = STORE_SUFFIXES[(int(dma_idx[i]) + k) % len(STORE_SUFFIXES)]
        suffix += f" {k // len(STORE_SUFFIXES) + 1}" if k >= len(STORE_SUFFIXES) else ""
        open_date = start - timedelta(days=int(rng.integers(500, 6000)))
        close_date = None
        if i >= n_stores - 6:      # six new stores open during the history
            open_date = start + timedelta(days=int(rng.integers(120, span - 200)))
        elif i in (7, 23):         # two stores close
            close_date = start + timedelta(days=int(rng.integers(400, span - 60)))
        rows.append({
            "store_id": 101 + i,
            "store_name": f"{dma} {suffix}",
            "dma": dma, "state": state, "region": region,
            "dc_zone": "West" if region == "West" else "East",
            "size_tier": rng.choice(["small", "medium", "large"], p=[0.3, 0.45, 0.25]),
            "open_date": open_date, "close_date": close_date,
            "ship_from_store": bool(rng.random() < 0.7),
        })
    stores = pd.DataFrame(rows)
    for c in ("open_date", "close_date"):
        stores[c] = pd.to_datetime(stores[c])
    return stores


def build_customers(rng: np.random.Generator, n: int, stores: pd.DataFrame, start: date) -> pd.DataFrame:
    store_w = stores["size_tier"].map({"small": 0.7, "medium": 1.0, "large": 1.4}).to_numpy()
    home = rng.choice(len(stores), size=n, p=store_w / store_w.sum())
    pref = rng.dirichlet([0.9] * 4, size=n)
    divisions = list(BRANDS)
    cust = pd.DataFrame({
        "customer_id": np.arange(1_000_001, 1_000_001 + n),
        "home_store_id": stores["store_id"].to_numpy()[home],
        "dma": stores["dma"].to_numpy()[home],
        "region": stores["region"].to_numpy()[home],
        "loyalty_tier": rng.choice(["Member", "Plus"], size=n, p=[0.78, 0.22]),
        "preferred_division": np.array(divisions)[pref.argmax(1)],
        "price_sensitivity": np.round(rng.beta(2, 3, size=n), 3),
        "email_opt_in": rng.random(n) < 0.65,
        "sms_opt_in": rng.random(n) < 0.3,
        "activity_weight": rng.lognormal(0, 0.9, size=n),
    })
    return cust
