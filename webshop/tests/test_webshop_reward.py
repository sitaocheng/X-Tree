"""Tests for the X-Tree bonus (scorer) and its group gate (transform)."""

import json
import os
import sys

import numpy as np
import pytest

WEBSHOP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [WEBSHOP, os.path.dirname(WEBSHOP)]

from recipe.xtree_reward import transform  # noqa: E402
from recipe.xtree_reward.scorer import XTreeScorer  # noqa: E402

WEIGHTS_PATH = os.path.join(WEBSHOP, "trees", "webshop_weights.json")
with open(WEIGHTS_PATH) as f:
    W = json.load(f)["weights"]

GOAL = {"size": "small", "color": "black"}
ITEM = "click[b09k3nqxls]"


@pytest.fixture(scope="module")
def sc():
    return XTreeScorer(WEIGHTS_PATH)


def w(*keys):
    return W["|".join(keys)]


def test_tree_loads(sc):
    assert len(sc.nodes) == 48
    assert all(len(k) >= 2 for k, _ in sc.nodes)


def test_keys_are_typed_against_the_goal(sc):
    keys = sc.keys(["search[red shirt]", ITEM, "click[small]", "click[teal]", "click[buy now]"], GOAL)
    assert keys == ["search<query>", "click<item>", "click<option-size>", "click<option>", "click<buy>"]


def test_goal_options_buy_scores_node_weight(sc):
    acts = ["search[x]", ITEM, "click[small]", "click[black]", "click[buy now]"]
    full = w("search<query>", "click<item>", "click<option-size>", "click<option-color>", "click<buy>")
    assert sc.score(acts, GOAL) == pytest.approx(full)


def test_option_recall_gate(sc):
    half = sc.score(["search[x]", ITEM, "click[small]", "click[buy now]"], GOAL)
    assert half == pytest.approx(0.5 * w("search<query>", "click<item>", "click<option-size>", "click<buy>"))
    assert sc.score(["search[x]", ITEM, "click[buy now]"], GOAL) == 0.0          # skips every option
    assert sc.score(["search[x]", ITEM, "click[teal]", "click[buy now]"], GOAL) == 0.0  # wrong option
    no_opts = sc.score(["search[x]", ITEM, "click[buy now]"], None)
    assert no_opts == pytest.approx(w("search<query>", "click<item>", "click<buy>"))


def test_progress_gate_skips_non_goal_options(sc):
    acts = ["search[x]", ITEM, "click[teal]", "click[black]", "click[buy now]"]
    node = w("search<query>", "click<item>", "click<option>", "click<option-color>", "click<buy>")
    assert sc.score(acts, {"color": "black"}) == pytest.approx(node * 4 / 5)


def test_novelty_gate_pays_each_node_once(sc):
    acts = ["search[x]", ITEM, "click[small]", "click[black]", "click[buy now]"]
    assert sc.score(acts + acts, GOAL) == pytest.approx(sc.score(acts, GOAL) / 2)


def test_require_available(sc):
    acts = ["search[x]", ITEM, "click[small]", "click[black]", "click[buy now]"]
    real = sc.score(acts, GOAL, [True] * 5)
    assert real == sc.score(acts, GOAL)
    faked = sc.score(acts, GOAL, [True, True, False, True, True])
    assert faked < real
    assert "click<noop>" in sc.keys(acts, GOAL, [True, True, False, True, True])


def test_junk_and_empty(sc):
    assert sc.score([], GOAL) == 0.0
    assert sc.score(["hello", "click[next >]"], GOAL) == 0.0


def test_availability_from_infos():
    rows = [{"active_masks": True}] * 5 + [{"active_masks": False}]
    results = {"clickables": ["back to search", "next >", "b09k3nqxls"]}
    item = {"clickables": ["back to search", "< prev", "navy | white", "small", "buy now"]}
    infos = [
        {"executed_action": "search[x]", "available_actions": results},
        {"executed_action": "click[navy]", "available_actions": results},        # not on the results page
        {"executed_action": "click[b09k3nqxls]", "available_actions": item},
        {"executed_action": "click[navy]", "available_actions": item},           # option is 'navy | white'
        {"executed_action": "click[buy now]", "available_actions": {"clickables": []}},
        {"executed_action": "click[stale]", "available_actions": {"clickables": []}},  # inactive
    ]
    acts, avail = transform.episode_actions(rows, infos)
    assert acts == ["search[x]", "click[navy]", "click[b09k3nqxls]", "click[navy]", "click[buy now]"]
    assert avail == [True, False, True, False, True]
    first = transform.episode_actions([{"active_masks": True}], [{"executed_action": "click[buy now]"}])[1]
    assert first == [False]
    missing = transform.episode_actions([{"active_masks": True}] * 2,
                                        [{"executed_action": "search[x]"}, {"executed_action": "click[navy]"}])[1]
    assert missing == [True, True]


class _Stub:
    def __init__(self, val):
        self.val = val

    def score(self, actions, goal_options=None, available=None):
        return self.val


def _apply(bonus, rewards, uid):
    cfg = {"weights": "stub", "l0": 0.75, "wref": 0.85, "scale": 10.0}
    transform._SCORERS["stub"] = _Stub(bonus)
    n = len(rewards)
    return transform.apply_xtree_reward(cfg, np.array(rewards, np.float32), np.array(uid, dtype=object),
                                        [[{"active_masks": True}]] * n,
                                        [[{"executed_action": "search[x]"}]] * n)


def test_group_gate():
    rewards = [0, 0, 10, 10, 10, 0, 0, 0, 0, 0]
    out = _apply(0.5, rewards, ["A", "A", "B", "B", "C", "C", "D", "D", "D", "D"])
    assert np.allclose(out[:2], 0.75 * 10 * 0.5)            # no wins: full lambda
    assert np.allclose(out[2:4], 10.0)                      # all wins: lambda 0
    lam_c = 0.75 * (1 - 0.5 / 0.85)                         # half wins
    assert np.allclose(out[4:6], [10 + lam_c * 5, lam_c * 5])


def test_bonus_stays_below_a_win():
    out = _apply(1.0, [0, 0], ["A", "A"])
    assert np.allclose(out, 7.5)
