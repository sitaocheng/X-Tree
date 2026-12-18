"""Re-mine the WebArena tree and compare it with the released merge log.

Runs only when the Go-Browse shards are in the local HuggingFace cache.
"""

import json
from pathlib import Path

import pytest

REFERENCE = Path(__file__).resolve().parent / "reference_merge_log.json"


def _cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    from gobrowse import HF_DATASET, N_SHARDS

    return all(
        isinstance(try_to_load_from_cache(HF_DATASET, f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet",
                                          repo_type="dataset"), str)
        for i in range(N_SHARDS)
    )


@pytest.mark.skipif(not _cached(), reason="Go-Browse data not in the local HF cache")
def test_tree_reproduces_reference():
    from build_data import DEFAULT_CONFIG
    from gobrowse import load_success_trajectories
    from xtree.config import load_config
    from xtree.training import mine_tree

    cfg = load_config(str(DEFAULT_CONFIG))
    cfg["_verbose"] = False
    trajs, _ = load_success_trajectories()
    ui = [t.ui_trajectory for t in trajs if t.ui_trajectory is not None]
    assert len(ui) == 7974
    _, tree = mine_tree(ui, dict(cfg), only_successful=True)

    assert sum(s.is_primitive for s in tree.symbols.values()) == 139
    assert json.loads(json.dumps(tree.merge_log)) == json.loads(REFERENCE.read_text())
