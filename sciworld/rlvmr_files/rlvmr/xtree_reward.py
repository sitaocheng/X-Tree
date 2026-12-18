"""X-Tree skill bonus for RLVMR ScienceWorld rollouts (reward_type=xtree).

A mined node v fires on the turn where its grounded command tuple equals a suffix of the
episode's executed commands. It pays b_v = 1 + gamma * d_v (d_v = node level) once per
episode, only if the task score rose over the node's span. A node that contains an already
rewarded node pays the difference between its b_v and the largest b_v rewarded inside it.
An episode that stops early with a partial score forfeits its bonus.

The bonus sum B_i is folded into the episode reward before the GRPO normalization:
    R_i = R_outcome_i + lambda_g * B_i,   lambda_g = lambda0 * clip(1 - w_g / w_ref, 0, 1)
where w_g is the win fraction of the episodes in g. The paper runs set g by lambda_scope:
"batch" (1.5B) puts every episode of the batch in one g; "episode" (3B, 7B) makes each
episode its own g, so lambda_g = lambda0 after a loss and 0 after a win.
"""
import json
import re
from collections import defaultdict

import numpy as np
import torch

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
_SPACE_RE = re.compile(r"\s+")
WIN_REWARD = 10.0
MIN_NODE_LEN = 2  # single commands are primitives, not skills

_TREES = {}


def normalize_command(cmd):
    """Same canonical form as normalize_sw_command in sciworld/data/mine_tree.py."""
    s = str(cmd).strip().strip("`\"'").strip()
    s = _SPACE_RE.sub(" ", s.lower()).strip()
    if s == "look":
        return "look around"
    if s.startswith("goto "):
        return "go to " + s[len("goto "):]
    return s


def load_tree(path):
    """Compact tree -> {grounded command tuple: deepest level}."""
    if path not in _TREES:
        with open(path) as f:
            nodes = json.load(f)["nodes"]
        index = {}
        for n in nodes:
            for acts in n["actions"]:
                t = tuple(acts)
                index[t] = max(index.get(t, -1), int(n["level"]))
        _TREES[path] = index
    return _TREES[path]


def episode_bonus(trajectory, index, gamma=0.5, max_actions=30):
    """Sum of node bonuses in one episode (list of step dicts)."""
    max_len = max((len(k) for k in index), default=1)
    seen, paid = set(), []   # rewarded nodes; (start, end, b_v) of rewarded spans
    buf, buf_before = [], []  # executed commands; task score before each one
    prev_score, total = 0.0, 0.0
    active = [s for s in trajectory if s["active_masks"]]
    for step in active:
        cur_score = float(step.get("task_score", 0.0) or 0.0)
        if not step["is_action_valid"]:
            prev_score = cur_score
            continue
        # single-action rollouts execute the first <action> only
        acts = ACTION_RE.findall(step["full_output"])[:1]
        key = [normalize_command(a) for a in acts if str(a).strip()]
        if not key:
            prev_score = cur_score
            continue
        buf.extend(key)
        buf_before.extend([prev_score] * len(key))
        for L in range(min(max_len, len(buf)), 0, -1):  # longest match wins
            node = tuple(buf[-L:])
            if node not in index:
                continue
            if L >= MIN_NODE_LEN and cur_score > buf_before[-L] and node not in seen:
                b_v = 1.0 + gamma * index[node]
                start, end = len(buf) - L, len(buf)
                inner = max([v for (s, e, v) in paid if s >= start and e <= end] or [0.0])
                paid.append((start, end, b_v))
                total += max(0.0, b_v - inner)
                seen.add(node)
            break
        prev_score = cur_score
    if active:
        final = float(active[-1].get("task_score", 0.0) or 0.0)
        if len(active) < max_actions and 0.0 < final < 100.0:
            return 0.0  # stopped early on a partial score
    return total


def group_lambda(episode_rewards, groups, lambda0=0.75, w_ref=0.4):
    """Per-episode weight lambda_g, with w_g the win fraction of the episodes that share its id g."""
    wins, tot = defaultdict(int), defaultdict(int)
    for g, r in zip(groups, episode_rewards):
        tot[g] += 1
        wins[g] += int(r >= WIN_REWARD)
    return np.array([lambda0 * min(1.0, max(0.0, 1.0 - (wins[g] / tot[g]) / w_ref)) for g in groups])


def process_trajectory_xtree_rewards(trajectory_list, config, episode_rewards, groups):
    """Fold the X-Tree bonus into episode_rewards in place; the step channel stays empty."""
    cfg = config.algorithm.rlvmr.xtree
    index = load_tree(cfg.tree)
    lam = group_lambda(episode_rewards, groups, cfg.lambda0, cfg.w_ref)
    for i, trajectory in enumerate(trajectory_list):
        episode_rewards[i] += lam[i] * episode_bonus(trajectory, index, cfg.gamma, config.env.max_steps)
        for step in trajectory:
            if step["active_masks"]:
                step["rlvmr_step_reward"] = torch.tensor(0.0)
                step["rlvmr_tag_type"] = "none"
    return trajectory_list
