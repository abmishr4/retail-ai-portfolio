"""The rules layer on a tiny hand-made catalog."""
from also_bought.rules import Candidate, Selection

RULES = {"n_recs": 4, "price_ceiling_ratio": 1.5, "max_same_class": 1, "brand_penalty": 0.04}


def _item(style_id, price=10.0, class_id=2, brand="B", name=None, **flags):
    return {"style_id": style_id, "list_price": price, "class_id": class_id, "brand": brand,
            "style_name": name or f"{brand} Item{style_id} X{style_id}",
            "is_active": True, "is_online": True, "dc_units": 5, **flags}


def test_rules_block_with_reasons_and_diversify():
    items = {i["style_id"]: i for i in [
        _item(1, class_id=1, brand="A", name="A Classic Tee A1"),
        _item(2, price=16.0), _item(3, is_online=False), _item(4, dc_units=0),
        _item(5, class_id=1, brand="A", name="A Classic Tee A5"),
        _item(6, class_id=1, brand="C"), _item(7, class_id=1, brand="D"),
        _item(8, brand="B"), _item(9, brand="B"), _item(10, brand="E"),
    ]}
    sel = Selection(items[1], items, RULES)
    scores = {2: .99, 3: .98, 4: .97, 5: .96, 6: .9, 7: .89, 8: .8, 9: .79, 10: .77}
    sel.add([Candidate(s, v, "co_purchase") for s, v in scores.items()])
    assert {c.style_id: why for c, why in sel.blocked} == {
        2: "price_ceiling", 3: "offline", 4: "out_of_stock", 5: "near_duplicate", 7: "class_cap"}
    # 10 overtakes 9 because brand B is already represented.
    assert [c.style_id for c in sel.chosen] == [6, 8, 10, 9]


def test_shrinkage_and_weak_pair_rejection():
    import pandas as pd
    import pytest

    from also_bought.engine import Recommender
    from also_bought.pipeline import load_config
    from also_bought.scoring import score_pairs

    cfg = load_config()
    cfg["scoring"].update(min_lift=1.6, prior_orders=15, min_pair_orders=12)
    cat = pd.DataFrame([_item(i, recent_units=10) for i in range(1, 5)]).set_index("style_id", drop=False).rename_axis(None)
    pairs = pd.DataFrame({"anchor_style_id": [1]*3, "rec_style_id": [2, 3, 4],
                          "co_count": [15, 11, 30], "lift": [3, 11, 10], "confidence": [.15, .11, .3]})
    classes = pd.DataFrame({"anchor_class_id": [2], "rec_class_id": [2], "class_lift": [2.]})
    scored = score_pairs(pairs, classes, cat.class_id, cfg["scoring"])
    assert scored.set_index("rec_style_id").at[2, "adjusted_lift"] == pytest.approx((15+15)/(5+15))
    engine = Recommender(cat, scored, classes, cfg)
    assert [candidate.style_id for candidate in engine.pairs[1]] == [4]


def test_basket_repeats_a_category_only_when_no_other_fits():
    import pandas as pd

    from also_bought.engine import Recommender
    from also_bought.pipeline import load_config

    cfg = load_config()
    cfg["scoring"]["min_lift"] = 1.8
    cat = pd.DataFrame([_item(1, class_id=1), _item(2, class_id=2), _item(3, class_id=2), _item(4, class_id=2), _item(5, class_id=3)])
    cat = cat.assign(recent_units=10, division_name="D", class_name="C").set_index("style_id", drop=False).rename_axis(None)
    pairs = pd.DataFrame({"anchor_style_id": [1] * 3, "rec_style_id": [2, 3, 4], "co_count": [50] * 3,
                          "confidence": [.3, .2, .1], "lift": [5.] * 3, "adjusted_lift": [3.] * 3, "score": [.9, .8, .7]})

    def basket(other_lift):
        classes = pd.DataFrame({"anchor_class_id": [1, 1], "rec_class_id": [2, 3], "class_lift": [4., other_lift]})
        return [c.style_id for c in Recommender(cat, pairs, classes, cfg).recommend(1).chosen[:3]]

    assert basket(1.21) == [2, 5, 3]   # another category qualifies, so it comes before a repeat
    assert basket(1.19) == [2, 3, 4]   # below the 1.2 minimum, so repeating is allowed
