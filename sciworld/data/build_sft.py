#!/usr/bin/env python3
"""Build the ScienceWorld SFT warm-start rows (RLVMR cold-start format, one row per step).

Reproduces RLVMR's sciworld_prepare.py prompt: full prior-step history plus the last three
reasoning steps. Every step's thought is wrapped in one <planning> tag. Observations and the
task line come from the raw AgentTraj-L conversations, as in RLVMR.

    python sciworld/data/build_sft.py --out $DATA_DIR/sft/train.parquet
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts import load_templates  # noqa: E402
from xtree.trajectory import load_trajectories  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TRAJ_STEPS = 30  # RLVMR keeps trajectories with fewer than 30 steps


def action_cmd(step):
    raw = getattr(step.action, "raw", None) or {}
    return ((raw.get("action_str") if isinstance(raw, dict) else None) or "").strip()


def select_trajectories(trajs, num, seed=None, ids_file=None):
    """Explicit id list (SFT) or the first `num` short trajectories after a seeded shuffle (mining)."""
    if ids_file:
        with open(ids_file) as f:
            want = set(json.load(f)["task_ids"])
        by_id = {}
        for t in trajs:
            if str(t.task_id) in want and str(t.task_id) not in by_id:
                by_id[str(t.task_id)] = t
        missing = want - set(by_id)
        if missing:
            raise SystemExit(f"{len(missing)} ids not in corpus, e.g. {sorted(missing)[:3]}")
        return sorted(by_id.values(), key=lambda t: str(t.task_id))
    kept = [t for t in trajs if 0 < len(t.steps) < MAX_TRAJ_STEPS]
    kept.sort(key=lambda t: str(t.task_id))
    if seed is not None:
        random.Random(seed).shuffle(kept)
    return kept[:num]


def episode_rows(traj, conv, first_tpl, step_tpl):
    """One (prompt, response) per step; conv is the raw AgentTraj-L conversation."""
    task = (conv[2].get("value") or "").split("\n", 1)[0].strip()
    res = [{"obs": (conv[2 + 2 * k].get("value") or "").strip(),
            "reason": f"<planning>{(s.thought or '').strip()}</planning>",
            "action": action_cmd(s)} for k, s in enumerate(traj.steps)]
    rows, plan = [], "No plan."
    for i, r in enumerate(res):
        if i == 0:
            prompt = first_tpl.format(task_description=task, current_observation=r["obs"])
        else:
            hist = "\n".join(f"[Observation {j + 1}: '{res[j]['obs']}', Action {j + 1}: '{res[j]['action']}']"
                             for j in range(i))
            hist += "\n- recent reasoning process: \n"
            for j in range(i - min(3, i), i):
                hist += (f"[Observation {j + 1}: {res[j]['obs']}, output: "
                         f"'{res[j]['reason']} <action>{res[j]['action']}</action>']\n")
            prompt = step_tpl.format(task_description=task, step_count=i, history_length=i,
                                     action_history=hist, current_step=i + 1,
                                     current_observation=r["obs"], planning=plan)
        rows.append({"messages": [{"role": "user", "content": prompt},
                                  {"role": "assistant",
                                   "content": f"{r['reason']}\n<action>{r['action']}</action>\n"}]})
        m = re.search(r"<planning>(.*?)</planning>", r["reason"], re.DOTALL)
        if m:
            plan = m.group(1).strip()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/trajectories/scienceworld_agenttrajl_train.jsonl")
    ap.add_argument("--raw", default="data/trajectories/raw_agenttrajl/sciworld_train.json",
                    help="AgentTraj-L sciworld_train.json (ShareGPT conversations)")
    ap.add_argument("--ids", default=os.path.join(HERE, "sft_task_ids.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    first_tpl, step_tpl, _, _ = load_templates()
    with open(a.raw) as f:
        convs = {r.get("item_id"): r["conversations"] for r in json.load(f)}
    trajs = select_trajectories(load_trajectories(a.corpus), 0, ids_file=a.ids)
    rows = [r for t in trajs for r in episode_rows(t, convs[t.metadata["item_id"]], first_tpl, step_tpl)]

    import pandas as pd
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print(f"{len(trajs)} trajectories -> {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
