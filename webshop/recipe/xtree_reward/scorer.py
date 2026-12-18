"""X-Tree node bonus for one WebShop episode.

The executed actions are canonicalized as in mining, then matched greedily,
longest node first, against the tree's typed nodes. A matched node v pays
s_v * k_v, where s_v is its corpus success rate and k_v is the number of
goal-advancing steps it covers. The episode score is sum_v s_v * k_v / T,
times the fraction of the goal's option types the episode selected.

Rules:
  * an option click counts as typed only if its value matches a goal option;
  * a click the env ignored (target not on the page) becomes click<noop>;
  * each node pays at most once per episode.
"""

import json

from xtree.canonicalize import Canonicalizer
from xtree.envs.webshop_env import parse_command, refine_option_type
from xtree.trajectory import Step, Trajectory

_PRODUCTIVE = ("search<query>", "click<item>", "click<buy>")


class XTreeScorer:
    def __init__(self, weights_path):
        with open(weights_path) as f:
            weights = json.load(f)["weights"]
        nodes = {tuple(k.split("|")): float(w) for k, w in weights.items()}
        self.nodes = sorted(nodes.items(), key=lambda kv: -len(kv[0]))
        self._canon = Canonicalizer()

    def keys(self, action_strs, goal_options=None, available=None):
        acts = []
        for i, a in enumerate(action_strs):
            if not (isinstance(a, str) and a.strip()):
                continue
            act = parse_command(a)
            if available is not None and i < len(available) and not available[i] \
                    and act.action_type == "click":
                act.target["tag"] = "noop"
            elif isinstance(goal_options, dict) and goal_options:
                refine_option_type(act, goal_options)
            acts.append(act)
        if not acts:
            return []
        traj = Trajectory(task_id="score", task_family="webshop", utterance="",
                          steps=[Step(obs_summary={}, action=a) for a in acts], env_name="webshop")
        return list(self._canon.transform([traj])[0].keys)

    @staticmethod
    def option_recall(keys, goal_options):
        if not isinstance(goal_options, dict) or not goal_options:
            return 1.0
        required = {"-".join(str(t).strip().lower().split()) for t in goal_options}
        hit = {k[len("click<option-"):-1] for k in keys
               if k.startswith("click<option-") and k.endswith(">")}
        return len(required & hit) / len(required)

    def score(self, action_strs, goal_options=None, available=None):
        keys = self.keys(action_strs, goal_options, available)
        n = len(keys)
        if n == 0:
            return 0.0
        productive = [k.startswith("click<option-") or k in _PRODUCTIVE for k in keys]
        covered, fired, pos = 0.0, set(), 0
        while pos < n:
            hit = next(((seq, w) for seq, w in self.nodes
                        if tuple(keys[pos:pos + len(seq)]) == seq), None)
            if hit is None:
                pos += 1
                continue
            seq, w = hit
            if seq not in fired:
                fired.add(seq)
                covered += w * sum(productive[pos:pos + len(seq)])
            pos += len(seq)
        return covered / n * self.option_recall(keys, goal_options)
