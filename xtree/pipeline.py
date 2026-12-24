"""Trajectories -> X-Tree: canonicalize, mine by X-Score, parameterize, name."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .miner import XTreeMiner, MineResult
from .canonicalize import Canonicalizer
from .parameterize import Parameterizer
from .purpose import PurposeGenerator
from .skill_library import SkillLibrary
from .trajectory import Trajectory


def _trajectory_mining_meta(
    trajectories: List[Trajectory],
    cfg: Dict[str, Any],
    method_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Corpus metadata stored with the tree."""
    from collections import Counter

    family_counts = Counter(t.task_family for t in trajectories)
    success_family_counts = Counter(t.task_family for t in trajectories if t.success)
    return {
        "n_trajectories": len(trajectories),
        "n_successful_trajectories": sum(bool(t.success) for t in trajectories),
        "family_counts": dict(sorted(family_counts.items())),
        "success_family_counts": dict(sorted(success_family_counts.items())),
        "trajectory_selection": dict(cfg.get("_trajectory_selection", {}) or {}),
        "method_config": dict(method_config or {}),
    }


# ---------------------------------------------------------------------------
# X-Tree
# ---------------------------------------------------------------------------
def mine_xtree(
    trajectories: List[Trajectory],
    cfg: Dict[str, Any],
    return_intermediate: bool = False,
):
    """Run the full X-Tree pipeline. ``cfg`` is the top-level config dict."""
    cc = cfg.get("canonicalize", {})
    mc = cfg.get("miner", {})
    pc = cfg.get("parameterize", {})

    # P1 -- canonicalize
    canon = Canonicalizer(label_max_tokens=cc.get("label_max_tokens", 3))
    canon_trajs = canon.transform(trajectories)

    # P2 -- X-Score merging
    miner = XTreeMiner(
        max_skills=mc.get("max_skills", 60),
        min_frequency=mc.get("min_frequency", 4),
        mdl_lambda=mc.get("mdl_lambda", 0.5),
        max_skill_len=mc.get("max_skill_len", 8),
        min_success_rate=mc.get("min_success_rate", 0.0),
        min_families=mc.get("min_families", 1),
        verbose=cfg.get("_verbose", True),
    )
    result: MineResult = miner.mine(canon_trajs)

    # P3 -- parameterize
    parm = Parameterizer(
        const_min_fraction=pc.get("const_min_fraction", 0.8),
        min_occurrences=pc.get("min_occurrences", 4),
    )
    pskills = parm.parameterize(result)

    # NL purpose strings
    PurposeGenerator().annotate(pskills)

    lib = SkillLibrary.from_skills(
        pskills,
        method="xtree",
        source="bpe",
        meta={
            **_trajectory_mining_meta(trajectories, cfg, mc),
            "alphabet_size": len(canon.vocab(canon_trajs)),
            "canonicalize": dict(cc),
            "miner": dict(mc),
            "merge_log": result.merge_log,
        },
    )
    if return_intermediate:
        return lib, {"canon": canon, "canon_trajs": canon_trajs, "result": result,
                     "pskills": pskills}
    return lib


def mine_tree(
    trajectories: List[Trajectory],
    cfg: Dict[str, Any],
    *,
    only_successful: bool = True,
) -> Tuple[List[Trajectory], MineResult]:
    """Mine one X-Tree over the trajectories (only the successful ones by default)."""

    source_trajs = [t for t in trajectories if (t.success or not only_successful)]
    if not source_trajs:
        raise ValueError("no trajectories left after filtering; cannot mine a tree")

    _lib, intermediate = mine_xtree(
        source_trajs,
        cfg,
        return_intermediate=True,
    )
    result: MineResult = intermediate["result"]
    return source_trajs, result
