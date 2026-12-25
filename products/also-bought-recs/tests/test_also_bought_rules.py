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
