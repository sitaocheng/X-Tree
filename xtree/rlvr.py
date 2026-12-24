"""Adaptive weight of the X-Tree bonus in online RLVR.

The bonus enters the episode reward as R = R_outcome + lambda_g * bonus, with
lambda_g = lambda0 * clip(1 - w_g / w_ref, 0, 1) and w_g the win fraction of the episodes
in g. Each environment decides what a win is and which episodes share a g:
ScienceWorld (sciworld/rlvmr_files/rlvmr/xtree_reward.py) and WebShop
(webshop/recipe/xtree_reward/transform.py).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Iterable, List


def adaptive_weight(won: Iterable[bool], groups: Iterable[Hashable],
                    lambda0: float, w_ref: float) -> List[float]:
    """lambda_g for each episode, with w_g the win fraction of the episodes that share its g."""
    won, groups = list(won), list(groups)
    assert len(won) == len(groups), (len(won), len(groups))
    wins, total = defaultdict(int), defaultdict(int)
    for g, w in zip(groups, won):
        total[g] += 1
        wins[g] += int(bool(w))
    return [lambda0 * min(1.0, max(0.0, 1.0 - (wins[g] / total[g]) / w_ref)) for g in groups]
