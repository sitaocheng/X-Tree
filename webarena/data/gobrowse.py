"""Stream the successful trajectories of the Go-Browse WebArena release.

The HuggingFace dataset ``apurvaga/go-browse-wa`` is flat: one row per
(trajectory, step). A trajectory starts at ``step_number == 0`` and ends at
the row whose ``next_step_idx == -1``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

from xtree.envs.webarena_env import (
    ax_role_to_target,
    extract_goal,
    parse_action_string,
    parse_ax_tree,
    site_from_user,
)
from xtree.training.curriculum import normalize_action
from xtree.trajectory import Action, Step, Trajectory

HF_DATASET = "apurvaga/go-browse-wa"
N_SHARDS = 9

# UI-grounding verbs form the mining alphabet; noop and send_msg_to_user
# (stop) stay in the official step stream only.
KEEP_VERBS = {
    "click", "type", "select", "key", "navigate", "hover", "focus", "clear",
    "scroll", "drag", "upload",
}


@dataclass
class SuccessTrajectory:
    task_id: str
    task_family: str
    site: str
    goal: str
    rows: List[Dict[str, Any]]
    actions: List[str]            # one normalized action per official step
    ui_raw_indices: List[int]     # official step index of each UI step
    ui_trajectory: Optional[Trajectory]


def iter_rows(batch_size: int = 512) -> Iterator[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    for i in range(N_SHARDS):
        path = hf_hub_download(HF_DATASET, f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet", repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()


def iter_trajectories(rows) -> Iterator[List[Dict[str, Any]]]:
    cur: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("step_number", 0) == 0 and cur:
            yield cur
            cur = []
        cur.append(row)
        if row.get("next_step_idx", 0) == -1:
            yield cur
            cur = []
    if cur:
        yield cur


def parse_completion(completion) -> Dict[str, str]:
    content = completion[0].get("content", "") if completion else ""
    try:
        obj = json.loads(content)
        return {"thought": obj.get("thought", ""), "action_str": obj.get("action", "")}
    except Exception:
        m = re.search(r'"action"\s*:\s*"((?:[^"\\]|\\.)*)"', content)
        return {"thought": "", "action_str": m.group(1) if m else content[:200]}


def _user0(rows: List[Dict[str, Any]]) -> str:
    prompt = rows[0].get("step_data", {}).get("prompt") or [{}, {}]
    return prompt[1].get("content", "") if len(prompt) > 1 else ""


def build_ui_trajectory(rows: List[Dict[str, Any]], task_id: str) -> Optional[Trajectory]:
    """Mining trajectory over the UI-grounding steps, targets resolved on the AXTree."""
    user0 = _user0(rows)
    site = site_from_user(user0)
    goal = extract_goal(user0)
    task_family = f"webarena/{site}"

    steps = []
    for r in rows:
        prompt = r.get("step_data", {}).get("prompt", []) or []
        user = prompt[1].get("content", "") if len(prompt) > 1 else ""
        comp = parse_completion(r.get("step_data", {}).get("completion", []))
        act = parse_action_string(comp["action_str"])
        if act["verb"] not in KEEP_VERBS:
            continue

        ax = parse_ax_tree(user)
        bid = act.get("bid")
        if bid is not None and bid in ax:
            target = ax_role_to_target(ax[bid]["role"], ax[bid]["name"], bid)
        elif bid is not None:
            target = {"id": str(bid), "tag": "element"}
        else:
            target = {"tag": "element"}

        args = {}
        if act["verb"] == "type":
            args["text"] = act.get("text") or ""
        elif act["verb"] == "select":
            args["option"] = act.get("option") or ""
        elif act["verb"] == "key":
            args["key"] = act.get("key") or ""

        action = Action(
            action_type=act["verb"], target=target, args=args,
            raw={"fn": act["fn"], "action_str": comp["action_str"]},
        )
        obs = {
            "utterance": goal,
            "task_family": task_family,
            "state_key": task_family,
            "step_index": r.get("step_number", len(steps)),
        }
        steps.append(Step(obs_summary=obs, action=action, thought=comp["thought"]))

    if not steps:
        return None
    return Trajectory(
        task_id=task_id,
        task_family=task_family,
        utterance=goal,
        steps=steps,
        success=True,
        reward=float(rows[0].get("traj_reward", 1.0)),
        env_name="webarena",
        metadata={"site": site, "n_actions": len(steps)},
    )


def load_success_trajectories() -> Tuple[List[SuccessTrajectory], Dict[str, int]]:
    """All trajectories with ``traj_reward >= 1``, in dataset order."""
    out: List[SuccessTrajectory] = []
    stats = {"n_trajectories": 0, "n_success": 0, "n_success_no_ui": 0}
    for rows in iter_trajectories(iter_rows()):
        raw_index = stats["n_trajectories"]
        stats["n_trajectories"] += 1
        if float(rows[0].get("traj_reward", 0.0)) < 1.0:
            continue
        stats["n_success"] += 1
        task_id = f"webarena::{raw_index}"
        ui_traj = build_ui_trajectory(rows, task_id)

        actions, ui_raw_indices = [], []
        for ri, row in enumerate(rows):
            comp = parse_completion(row.get("step_data", {}).get("completion", []))
            action = normalize_action(comp.get("action_str", ""))
            actions.append(action)
            if parse_action_string(action).get("verb") in KEEP_VERBS:
                ui_raw_indices.append(ri)
        if ui_traj is None:
            stats["n_success_no_ui"] += 1
        elif len(ui_raw_indices) != len(ui_traj.steps):
            raise ValueError(f"UI step misalignment in {task_id}")

        user0 = _user0(rows)
        site = site_from_user(user0)
        out.append(SuccessTrajectory(
            task_id=task_id,
            task_family=f"webarena/{site}",
            site=site,
            goal=extract_goal(user0),
            rows=rows,
            actions=actions,
            ui_raw_indices=ui_raw_indices,
            ui_trajectory=ui_traj,
        ))
    return out, stats
