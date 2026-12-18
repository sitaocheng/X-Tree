import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.synthetic import make_synthetic_corpus

from xtree.training.curriculum import mine_tree
from xtree.training.reward import action_matches, extract_actions


def _cfg():
    return {
        "_verbose": False,
        "miner": {
            "max_skills": 20,
            "min_frequency": 4,
            "mdl_lambda": 0.5,
            "max_skill_len": 8,
        },
        "parameterize": {"const_min_fraction": 0.8, "min_occurrences": 4},
    }


def test_mine_tree_parses_every_trajectory_into_nodes():
    trajs = make_synthetic_corpus(n=120, seed=11)
    source_trajs, result = mine_tree(trajs, _cfg(), only_successful=True)
    assert source_trajs and all(t.success for t in source_trajs)
    assert result.merge_log
    assert any(not result.symbols[sid].is_primitive for seq in result.merged_corpus for sid in seq)
    for traj, seq in zip(source_trajs, result.merged_corpus):
        assert sum(result.symbols[sid].length for sid in seq) == len(traj.steps)


def test_actions_match_across_quote_style_and_aliases():
    assert action_matches('click("12")', "click('12')")
    assert action_matches("type('14', 'Boston')", "fill('14', 'Boston')")
    assert not action_matches("click('12')", "click('13')")


def test_extract_actions_reads_json_steps_and_plain_calls():
    assert extract_actions('{"steps": [{"thought": "x", "action": "click(\'12\')"}]}') == ["click('12')"]
    assert extract_actions("I will do click('12') then fill('14', 'Boston')") == [
        "click('12')",
        "fill('14', 'Boston')",
    ]
