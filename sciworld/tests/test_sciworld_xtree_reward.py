import json
import types

import numpy as np
import pytest
from conftest import SW, load

xr = load("rlvmr_files/rlvmr/xtree_reward.py", "xtree_reward")

# a -> b is a level-1 skill; (a -> b) -> c is a level-2 skill that contains it
INDEX = {("a",): 0, ("b",): 0, ("c",): 0, ("a", "b"): 1, ("a", "b", "c"): 2}


def episode(actions, scores, valid=None, pad=0):
    valid = valid or [True] * len(actions)
    steps = [{"active_masks": True, "is_action_valid": v, "task_score": float(s),
              "full_output": f"<planning>p</planning>\n<action>{a}</action>"}
             for a, s, v in zip(actions, scores, valid)]
    return steps + [{"active_masks": False} for _ in range(pad)]


def test_single_node_pays_one_plus_gamma_depth():
    assert xr.episode_bonus(episode(["a", "b", "x"], [0, 10, 100]), INDEX) == 1.5


def test_nested_node_pays_the_difference():
    # (a b) fires first for 1.5; (a b c) then pays 2.0 - 1.5
    assert xr.episode_bonus(episode(["a", "b", "c"], [0, 10, 100]), INDEX) == 2.0


def test_each_node_pays_once_per_episode():
    ep = episode(["a", "b", "a", "b"], [0, 10, 20, 100])
    assert xr.episode_bonus(ep, INDEX) == 1.5


def test_progress_gate_spans_the_node():
    assert xr.episode_bonus(episode(["a", "b", "x"], [0, 0, 100]), INDEX) == 0.0
    # the score rises inside the span, not on the last command
    assert xr.episode_bonus(episode(["a", "b", "x"], [10, 10, 100]), INDEX) == 1.5


def test_invalid_step_and_first_action_only():
    ep = episode(["a", "b", "x"], [0, 10, 100], valid=[True, False, True])
    assert xr.episode_bonus(ep, INDEX) == 0.0
    ep = episode(["a", "b", "x"], [0, 10, 100])
    ep[1]["full_output"] = "<action>q</action><action>b</action>"
    assert xr.episode_bonus(ep, INDEX) == 0.0


def test_early_stop_on_partial_score_forfeits():
    assert xr.episode_bonus(episode(["a", "b", "x"], [0, 10, 50]), INDEX) == 0.0
    # a partial score at the 30-action budget keeps the bonus
    ep = episode(["a", "b"] + ["x"] * 28, [0, 10] + [50] * 28)
    assert xr.episode_bonus(ep, INDEX) == 1.5


def test_group_lambda():
    rewards = np.array([10.0] + [0.0] * 7 + [0.0] * 8 + [10.0] * 4 + [-1.0] * 4)
    groups = ["g1"] * 8 + ["g2"] * 8 + ["g3"] * 8
    lam = xr.group_lambda(rewards, groups, lambda0=0.75, w_ref=0.4)
    assert np.allclose(lam[:8], 0.75 * (1 - (1 / 8) / 0.4))
    assert np.allclose(lam[8:16], 0.75)
    assert np.allclose(lam[16:], 0.0)



def test_lambda_scopes_of_the_paper_runs():
    rewards = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # batch scope (1.5B): one weight from the batch win rate 1/8
    lam = xr.group_lambda(rewards, np.zeros(8, dtype=np.int64), lambda0=0.75, w_ref=0.4)
    assert np.allclose(lam, 0.75 * (1 - (1 / 8) / 0.4))
    # episode scope (3B, 7B): lambda0 after a loss, 0 after a win
    lam = xr.group_lambda(rewards, [f"t{i}" for i in range(8)], lambda0=0.75, w_ref=0.4)
    assert np.allclose(lam, [0.0] + [0.75] * 7)


def test_bonus_is_folded_into_the_episode_reward(tmp_path):
    tree = tmp_path / "tree.json"
    tree.write_text(json.dumps({"nodes": [
        {"id": "S0", "level": 1, "length": 2, "support": 5, "children": ["a", "b"], "actions": [["a", "b"]]},
        {"id": "S1", "level": 2, "length": 3, "support": 5, "children": ["S0", "c"], "actions": [["a", "b", "c"]]}]}))
    NS = types.SimpleNamespace
    cfg = NS(algorithm=NS(rlvmr=NS(xtree=NS(tree=str(tree), gamma=0.5, lambda0=0.75, w_ref=0.4))),
             env=NS(max_steps=30))
    trajs = [episode(["a", "b", "c"], [0, 10, 100], pad=2), episode(["a", "b", "c"], [0, 10, 100])]
    rewards = np.array([10.0, 0.0])
    xr.process_trajectory_xtree_rewards(trajs, cfg, rewards, groups=["g0", "g1"])
    assert rewards.tolist() == [10.0, 0.75 * 2.0]
    assert all(float(s["rlvmr_step_reward"]) == 0.0 for t in trajs for s in t if s["active_masks"])


def test_released_tree_index():
    index = xr.load_tree(f"{SW}/data/xtree_tree.json")
    skills = {t: lvl for t, lvl in index.items() if lvl > 0}
    assert len(skills) > 0 and max(skills.values()) == 6
    assert all(len(t) >= xr.MIN_NODE_LEN for t in skills)


@pytest.mark.parametrize("raw,norm", [("Look", "look around"), ("goto kitchen", "go to kitchen"),
                                      ("  `open  Door to hallway` ", "open door to hallway"),
                                      ("wait1", "wait1")])
def test_normalize_command(raw, norm):
    assert xr.normalize_command(raw) == norm
