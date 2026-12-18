"""Mine the WebArena X-Tree and build the SFT and offline-RL data.

    python webarena/data/build_data.py --out-dir data/webarena

The successful Go-Browse trajectories are split in two disjoint halves. The
SFT half gives every official step (Go-Browse JSONL format). The tree is mined
over all UI-grounding trajectories; the RL half gives one row per node
occurrence in the final parse, levels 1-3 in one mixed-horizon pool. A node
that ends right before the terminal ``send_msg_to_user`` step also includes
that step, so RL trains when to stop and answer.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gobrowse import HF_DATASET, SuccessTrajectory, load_success_trajectories  # noqa: E402
from xtree.config import load_config  # noqa: E402
from xtree.training import mine_tree  # noqa: E402
from xtree.training.curriculum import SYSTEM_PROMPT, render_action  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gobrowse.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out-dir", default=os.environ.get("DATA_DIR", "data/webarena"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_verbose"] = False
    dc = cfg["data"]
    seed = int(dc["seed"])

    trajs, stats = load_success_trajectories()
    sft_idx, rl_idx = split_trajectories(len(trajs), dc["sft_trajectory_ratio"], seed)

    ui_idx = [i for i, t in enumerate(trajs) if t.ui_trajectory is not None]
    _, tree = mine_tree([trajs[i].ui_trajectory for i in ui_idx], dict(cfg), only_successful=True)
    tree_index = {raw: ti for ti, raw in enumerate(ui_idx)}

    sft_rows = sft_examples(trajs, sft_idx)
    rl_rows = node_examples(trajs, rl_idx, tree_index, tree, seed=seed)
    rng = random.Random(seed)
    rng.shuffle(sft_rows)
    rng.shuffle(rl_rows)
    rl_rows = [r for r in rl_rows if r]
    sft_train = sft_rows[: int(len(sft_rows) * dc["sft_train_ratio"])]
    rl_train = mixed_levels(rl_rows, dc["rl_levels"], dc["max_consec_run"], dc["mix_seed"])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sft_train.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    import pandas as pd

    pd.DataFrame(rl_train).to_parquet(out / "rl_train.parquet", index=False)

    manifest = {
        "hf_dataset": HF_DATASET,
        "load_stats": stats,
        "n_tree_trajectories": len(ui_idx),
        "n_primitives": sum(1 for s in tree.symbols.values() if s.is_primitive),
        "n_nodes": len(tree.skills),
        "n_sft_trajectories": len(sft_idx),
        "n_rl_trajectories": len(rl_idx),
        "n_sft_train": len(sft_train),
        "n_rl_train": len(rl_train),
        "rl_levels": dict(sorted(Counter(r["extra_info"]["level"] for r in rl_train).items())),
        "merge_log": tree.merge_log,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    summary = {k: v for k, v in manifest.items() if k != "merge_log"}
    print(json.dumps(summary, indent=2))


def split_trajectories(n: int, sft_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_sft = int(n * sft_ratio)
    return idx[:n_sft], idx[n_sft:]


def sft_examples(trajs: Sequence[SuccessTrajectory], indices: Sequence[int]) -> List[Dict[str, Any]]:
    rows = []
    for ti in indices:
        for row in trajs[ti].rows:
            sd = row.get("step_data", {})
            prompt, completion = messages(sd.get("prompt")), messages(sd.get("completion"))
            if prompt and completion:
                rows.append({
                    "traj_reward": float(row.get("traj_reward", 1.0)),
                    "step_data": {"prompt": prompt, "completion": completion},
                })
    return rows


def walk_parse(tree, sid: str, start: int, path: Tuple[str, ...]):
    """Yield (sid, start, path) for every node of one parse subtree."""
    sym = tree.symbols[sid]
    yield sid, start, path
    if sym.is_primitive or not sym.children:
        return
    left, right = sym.children
    yield from walk_parse(tree, left, start, path + (left,))
    yield from walk_parse(tree, right, start + tree.symbols[left].length, path + (right,))


def node_examples(trajs, indices, tree_index, tree, *, seed: int) -> List[Dict[str, Any]]:
    occurrences = []
    for raw_idx in sorted(set(indices)):
        ti = tree_index.get(raw_idx)
        if ti is None:
            continue
        offset = 0
        for sid in tree.merged_corpus[ti]:
            for occ in walk_parse(tree, sid, offset, (sid,)):
                occurrences.append((raw_idx,) + occ)
            offset += tree.symbols[sid].length
    random.Random(seed).shuffle(occurrences)

    rows: List[Dict[str, Any]] = []
    for raw_idx, sid, ui_start, path in occurrences:
        sym = tree.symbols[sid]
        if sym.is_primitive:
            continue
        t = trajs[raw_idx]
        example_id = f"rl-node-{len(rows):08d}"
        steps = t.ui_trajectory.steps[ui_start: ui_start + sym.length]
        actions = [render_action(s.action) for s in steps]
        raw_indices = list(t.ui_raw_indices[ui_start: ui_start + sym.length])
        # Append the terminal answer when it directly follows the node.
        term = raw_indices[-1] + 1
        if term == len(t.rows) - 1 and "send_msg_to_user" in t.actions[term]:
            actions.append(t.actions[term])
            raw_indices.append(term)
        # A row with an unrepairable action stays as None until after the shuffle.
        actions = sanitize_actions(actions)
        rows.append(actions and rl_row(t, example_id, sid, int(sym.level), list(path), actions, raw_indices))
    return rows


def rl_row(t: SuccessTrajectory, example_id, sid, level, path, actions, raw_indices) -> Dict[str, Any]:
    start = raw_indices[0]
    prompt = node_prompt(t, start, len(actions))
    observations = [
        compact_observation(messages(t.rows[ri].get("step_data", {}).get("prompt")))
        for ri in raw_indices
    ]
    return {
        "data_source": "gobrowse_xtree",
        "prompt": prompt,
        "ability": "web_agent_actions",
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(
                {"actions": actions, "horizon": len(actions), "skill_id": sid, "level": level},
                ensure_ascii=False,
            ),
        },
        "extra_info": {
            "example_id": example_id,
            "level": level,
            "skill_id": sid,
            "node_path": path,
            "task_id": t.task_id,
            "site": t.site,
            "start_index": start,
            "horizon": len(actions),
            "expected_actions": actions,
            "gold_observation_messages": observations,
        },
    }


def node_prompt(t: SuccessTrajectory, start: int, horizon: int) -> List[Dict[str, str]]:
    prompt = messages(t.rows[start].get("step_data", {}).get("prompt"))
    system = prompt[0]["content"] if prompt else SYSTEM_PROMPT
    user = prompt[1]["content"] if len(prompt) > 1 else ""
    idx = user.find("# Next action")
    context = user[:idx] if idx >= 0 else user
    # Wording kept verbatim from training so the released checkpoints match.
    user_content = (
        f"{context.rstrip()}\n\n"
        "# BPE curriculum target\n"
        f"Task family: {t.task_family}\n"
        f"Current step index: {start}\n"
        "Stage: node\n"
        f"Horizon: {horizon}\n"
        "Predict only the next executable action for this target. During "
        "offline RL, if that action exactly matches the gold action, the next "
        "gold observation will be appended and you will be asked for the next "
        "single action. The final reward is 1 only if all actions in this "
        "BPE-node horizon match exactly.\n\n"
        "# Output format\n"
        "{\"thought\": \"brief reasoning\", \"action\": \"browsergym action string\"}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


def compact_observation(prompt: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """The observation block of a step prompt, as the next user turn."""
    user = next((m["content"] for m in reversed(prompt) if m.get("role") == "user"), "")
    obs = observation_block(user) or user
    content = (
        f"{obs.rstrip()}\n\n"
        "# Next action\n"
        "The previous action was executed. Produce the next single browser "
        "action in the same JSON format."
    )
    return [{"role": "user", "content": content}]


def observation_block(user: str) -> str:
    start = -1
    for marker in ("# Current page Accessibility Tree", "# Current Page Accessibility Tree",
                   "# Current page", "# Observation"):
        start = user.find(marker)
        if start >= 0:
            break
    if start < 0:
        return ""
    ends = [user.find(m, start) for m in ("\n# Action Space", "\n# History of past actions", "\n# Next action")]
    ends = [i for i in ends if i >= 0]
    return user[start: min(ends) if ends else len(user)].strip()


def messages(value: Any) -> List[Dict[str, str]]:
    if not isinstance(value, list):
        return []
    return [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in value
        if isinstance(m, dict) and m.get("role") and m.get("content") is not None
    ]


_CALL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\(.*\)$", re.DOTALL)
_BID_MALFORMED_RE = re.compile(
    r"^\s*(?P<fn>click|dblclick|hover|focus|clear)"
    r"\s*\(\s*[\"']?\[?(?P<bid>[A-Za-z_-]*\d[A-Za-z0-9_-]*)\]?"
    r"(?:[\"']?|\\+)?\s*$",
    re.DOTALL,
)


def sanitize_actions(actions: List[str]):
    """Whitespace-normalize gold actions and repair truncated bid calls.

    Returns None when an action is still not an executable call.
    """
    out = []
    for action in actions:
        text = re.sub(r"\s+", " ", str(action).strip())
        text = re.sub(r"\s*\(\s*", "(", text)
        text = re.sub(r"\s*,\s*", ", ", text)
        text = re.sub(r"\s*\)\s*$", ")", text)
        if not _is_call(text):
            m = _BID_MALFORMED_RE.match(text)
            if not m:
                return None
            text = f"{m.group('fn')}({m.group('bid')!r})"
        out.append(text)
    return out


def _is_call(text: str) -> bool:
    if not _CALL_RE.match(text):
        return False
    try:
        ast.parse(text, mode="eval")
        return True
    except SyntaxError:
        return False


def max_run(actions: Sequence[str]) -> int:
    run = best = 1
    for a, b in zip(actions, actions[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def mixed_levels(rows, levels, max_consec_run: int, mix_seed: int) -> List[Dict[str, Any]]:
    """Union of the given levels without looping nodes, shuffled together."""
    import numpy as np

    pool = []
    for level in levels:
        pool += [r for r in rows
                 if r["extra_info"]["level"] == level
                 and max_run(r["extra_info"]["expected_actions"]) <= max_consec_run]
    perm = np.random.default_rng(mix_seed).permutation(len(pool))
    return [pool[i] for i in perm]


if __name__ == "__main__":
    main()
