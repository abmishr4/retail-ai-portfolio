"""Roll-up, graph checks and the run lock on tiny hand-made inputs."""
import pandas as pd
import pytest

from catsearch_rank.lock import AlreadyRunning, run_lock
from catsearch_rank.signals import roll_up
from catsearch_rank.taxonomy import Taxonomy


def _tax(edges):
    nodes = pd.DataFrame({
        "category_id": [1, 2, 3, 4, 5, 6], "title": ["Home", "Dept A", "Dept B", "Shared", "Only A", "Only B"],
        "url_path": ["/"] * 6, "class_id": [None, None, None, 100, 101, 102], "is_active": [True] * 6})
    return Taxonomy.from_frames(nodes, pd.DataFrame(edges, columns=["parent_id", "child_id"]))


DAG = [(1, 2), (1, 3), (2, 4), (2, 5), (3, 4), (3, 6)]


def test_shared_leaf_is_counted_once():
    tax = _tax(DAG)
    lines = pd.DataFrame({"order_id": [1, 1, 2, 3], "class_id": [100, 101, 100, 102], "sales": [10.0, 5.0, 7.0, 2.0]})
    out = roll_up(lines, tax.membership())
    assert tax.leaves(1) == {4, 5, 6}
    assert out.loc[1, "sales"] == 24.0                       # not 41: the shared leaf is under both departments
    assert out.loc[2, "sales"] + out.loc[3, "sales"] == 41.0
    assert out.loc[1, "orders"] == 3 and out.loc[2, "orders"] == 2  # an order with two leaves is one order


def test_cycle_detection():
    assert not _tax(DAG).has_cycle()
    assert _tax(DAG + [(4, 2)]).has_cycle()


def test_lock_refuses_a_second_run(tmp_path):
    path = tmp_path / ".lock"
    with run_lock(path, 60):
        with pytest.raises(AlreadyRunning), run_lock(path, 60):
            pass
    assert not path.exists()
