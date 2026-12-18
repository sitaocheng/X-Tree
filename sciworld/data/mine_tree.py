#!/usr/bin/env python3
"""Mine the X-Tree over the AgentTraj-L ScienceWorld corpus and write the compact tree.

Each node records its id, level (composition depth), length, support (occurrences in the
corpus), children, and the grounded command tuples it realizes. The RL bonus and the OPSD
bank renderer read this file.

    python sciworld/data/mine_tree.py --out sciworld/data/xtree_tree.json
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft import action_cmd, select_trajectories  # noqa: E402
from xtree.config import load_config  # noqa: E402
from xtree.trajectory import load_trajectories  # noqa: E402
from xtree.training import mine_tree  # noqa: E402

_SPACE_RE = re.compile(r"\s+")


def normalize_sw_command(cmd):
    """Canonical command: lowercase, single spaces, no wrapping quotes, ``look`` -> ``look around``,
    ``goto X`` -> ``go to X``. ``wait1`` and ``wait`` stay distinct (1 and 10 ticks)."""
    s = str(cmd).strip().strip("`\"'").strip()
    s = _SPACE_RE.sub(" ", s.lower()).strip()
    if s == "look":
        return "look around"
    if s.startswith("goto "):
        return "go to " + s[len("goto "):]
    return s


def compact_tree(source_trajs, mr):
    actions, support = collections.defaultdict(set), collections.Counter()

    def walk(sid, traj, off):
        s = mr.symbols[sid]
        cmds = tuple(normalize_sw_command(action_cmd(traj.steps[k])) for k in range(off, off + s.length))
        if all(cmds):
            actions[sid].add(cmds)
            support[sid] += 1
        if not s.is_primitive:
            for c in s.children or ():
                walk(c, traj, off)
                off += mr.symbols[c].length

    for ti, traj in enumerate(source_trajs):
        off = 0
        for sid in mr.merged_corpus[ti]:
            walk(sid, traj, off)
            off += mr.symbols[sid].length

    nodes = []
    for sid, acts in actions.items():
        s = mr.symbols[sid]
        nodes.append({"id": sid, "level": s.level, "length": s.length, "support": support[sid],
                      "children": [] if s.is_primitive else list(s.children or ()),
                      "actions": sorted(list(t) for t in acts)})
    return sorted(nodes, key=lambda n: (n["level"], n["id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/trajectories/scienceworld_agenttrajl_train.jsonl")
    ap.add_argument("--config", default="configs/scienceworld.yaml")
    ap.add_argument("--num-trajs", type=int, default=2120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sciworld/data/xtree_tree.json")
    a = ap.parse_args()

    trajs = select_trajectories(load_trajectories(a.corpus), a.num_trajs, a.seed)
    source_trajs, mr = mine_tree(trajs, dict(load_config(a.config)), only_successful=False)
    nodes = compact_tree(source_trajs, mr)
    with open(a.out, "w") as f:  # one node per line
        f.write('{"n_trajectories": %d, "nodes": [\n' % len(source_trajs))
        f.write(",\n".join(json.dumps(n) for n in nodes))
        f.write("\n]}\n")
    n_skill = sum(1 for n in nodes if n["level"] > 0)
    print(f"{len(source_trajs)} trajectories -> {n_skill} skills, {len(nodes) - n_skill} primitives -> {a.out}")


if __name__ == "__main__":
    main()
