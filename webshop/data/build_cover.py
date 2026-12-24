"""Select the 500 SFT warm-start trajectories ("cover500").

Pool: successful corpus trajectories. Stage A is a greedy set cover of the
product categories and the tree's primitive actions; stage B fills to the
target size from the least-filled category, in a seeded random order (seed 0).

    python webshop/data/build_cover.py --corpus $DATA_DIR/webshop_eto_train.jsonl \
        --out $DATA_DIR/cover500_ids.json
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from xtree.canonicalize import Canonicalizer  # noqa: E402
from xtree.config import load_config  # noqa: E402
from xtree.trajectory import load_trajectories  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tree", default=os.path.join(HERE, "..", "trees", "webshop_xtree.json"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "webshop.yaml"))
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cc = dict(load_config(a.config))["canonicalize"]
    with open(a.tree) as f:
        atoms = {k for s in json.load(f)["skills"] for k in s["primitive_keys"]}
    canon = Canonicalizer(label_max_tokens=cc["label_max_tokens"])
    pool = [t for t in load_trajectories(a.corpus) if t.success]
    keys = {t.task_id: set(ct.keys) & atoms for t, ct in zip(pool, canon.transform(pool))}
    fams = sorted({t.task_family for t in pool})
    universe = {("F", f) for f in fams} | {("A", k) for k in set().union(*keys.values())}

    # Stage A: greedy cover; ties go to the shorter trajectory.
    cand = [(t.task_id, {("F", t.task_family)} | {("A", k) for k in keys[t.task_id]}, len(t.steps))
            for t in pool]
    covered, picked = set(), []
    while covered != universe:
        best = max(cand, key=lambda c: (len(c[1] - covered), -c[2]))
        if not best[1] - covered:
            break
        picked.append(best[0])
        covered |= best[1]

    # Stage B: fill the least-filled category first.
    fam_of = {t.task_id: t.task_family for t in pool}
    rng = random.Random(a.seed)
    cnt = {f: 0 for f in fams}
    for tid in picked:
        cnt[fam_of[tid]] += 1
    pools = {f: sorted({t.task_id for t in pool if t.task_family == f} - set(picked)) for f in fams}
    for f in fams:
        rng.shuffle(pools[f])
    while len(picked) < a.target and any(pools.values()):
        f = min((f for f in fams if pools[f]), key=lambda x: (cnt[x], x))
        picked.append(pools[f].pop())
        cnt[f] += 1

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"task_ids": picked}, f, indent=1)
    print(f"{len(picked)} trajectories, per category {cnt} -> {a.out}")


if __name__ == "__main__":
    main()
