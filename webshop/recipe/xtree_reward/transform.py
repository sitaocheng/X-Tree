"""Add the gated X-Tree bonus to verl-agent episode rewards (Eq. 3).

    R = R_outcome + lambda_g * scale * b
    lambda_g = l0 * clip(1 - win_frac_g / wref, 0, 1)

R_outcome is verl-agent's WebShop reward (10 for a win, else 0), win_frac_g is
the win fraction of the episode's GRPO group, and b is the X-Tree node bonus
(scorer.py). Groups that win often receive no bonus. Called from
rollout_loop.multi_turn_loop on training rollouts only.
"""

import numpy as np

from .scorer import XTreeScorer

WON_REWARD = 10.0
_SCORERS = {}


def _scorer(weights_path):
    if weights_path not in _SCORERS:
        _SCORERS[weights_path] = XTreeScorer(weights_path)
    return _SCORERS[weights_path]


def _click_arg(action):
    a = action.strip()
    if a.lower().startswith("click[") and a.endswith("]"):
        return a[len("click["):-1].strip().lower()
    return None


def episode_actions(batch_rows, info_rows):
    """Executed actions of the active steps, and whether each click hit a target on the page.

    The page before step j is the clickable list recorded after step j-1; a
    click before any page is ignored by the env. Missing page data counts as available.
    """
    acts, avail = [], []
    prev, first = None, True
    for row, info in zip(batch_rows, info_rows):
        if not bool(row.get("active_masks", True)):
            continue
        a = info.get("executed_action")
        if isinstance(a, str) and a.strip():
            arg = _click_arg(a)
            if arg is None:
                ok = True
            elif first:
                ok = False
            elif isinstance(prev, dict) and isinstance(prev.get("clickables"), (list, tuple)):
                ok = arg in set(prev["clickables"])
            else:
                ok = True
            acts.append(a)
            avail.append(ok)
        prev = info.get("available_actions")
        first = False
    return acts, avail


def episode_goal_options(info_rows):
    for info in info_rows:
        go = info.get("goal_options")
        if isinstance(go, dict) and go:
            return go
    return None


def apply_xtree_reward(cfg, episode_rewards, uid_batch, total_batch_list, total_infos):
    """Return a copy of episode_rewards with the gated bonus added."""
    scorer = _scorer(cfg.get("weights"))
    l0 = float(cfg.get("l0", 0.75))
    wref = float(cfg.get("wref", 0.85))
    scale = float(cfg.get("scale", 10.0))

    rewards = np.asarray(episode_rewards, dtype=np.float32).copy()
    n = len(rewards)
    won = rewards >= WON_REWARD - 1e-6
    lam = np.zeros(n, dtype=np.float32)
    for uid in set(uid_batch):
        idx = np.array([i for i in range(n) if uid_batch[i] == uid])
        lam[idx] = l0 * float(np.clip(1.0 - float(won[idx].mean()) / wref, 0.0, 1.0))

    bonus = np.zeros(n, dtype=np.float32)
    for i in range(n):
        acts, avail = episode_actions(total_batch_list[i], total_infos[i])
        bonus[i] = scorer.score(acts, episode_goal_options(total_infos[i]), avail)

    dense = lam * scale * bonus
    print(f"[xtree_reward] n={n} win_frac={won.mean():.3f} lambda_mean={lam.mean():.3f} "
          f"bonus_mean={bonus.mean():.3f} dense_mean={dense.mean():.3f}")
    return rewards + dense
