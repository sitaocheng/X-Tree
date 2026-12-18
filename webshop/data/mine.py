"""Mine the WebShop X-Tree and the per-node success weights of the RL bonus.

    python webshop/data/mine.py --corpus $DATA_DIR/webshop_eto_train.jsonl

Writes trees/webshop_xtree.json (48 nodes over 17 primitives) and
trees/webshop_weights.json: for each node, the success rate s_v of the corpus
trajectories that execute it.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from xtree.canonicalize import Canonicalizer  # noqa: E402
from xtree.config import load_config  # noqa: E402
from xtree.pipeline import mine_xtree  # noqa: E402
from xtree.trajectory import load_trajectories  # noqa: E402


def contains(seq, pat):
    n = len(pat)
    return any(seq[i:i + n] == pat for i in range(len(seq) - n + 1))


def node_weights(trajs, skills, cc):
    canon = Canonicalizer(label_max_tokens=cc["label_max_tokens"])
    keys = [list(ct.keys) for ct in canon.transform(trajs)]
    weights = {}
    for s in skills:
        pat = s["primitive_keys"]
        hits = [t.success for t, k in zip(trajs, keys) if contains(k, pat)]
        weights["|".join(pat)] = round(sum(hits) / len(hits), 3)
    return weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "webshop.yaml"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "trees"))
    a = ap.parse_args()

    cfg = dict(load_config(a.config))
    cfg["_verbose"] = False
    trajs = load_trajectories(a.corpus)
    os.makedirs(a.out_dir, exist_ok=True)
    lib_path = os.path.join(a.out_dir, "webshop_xtree.json")
    mine_xtree(trajs, cfg).save(lib_path)

    with open(lib_path) as f:
        skills = json.load(f)["skills"]
    out = {"base_success_rate": round(sum(t.success for t in trajs) / len(trajs), 3),
           "weights": node_weights(trajs, skills, cfg["canonicalize"])}
    with open(os.path.join(a.out_dir, "webshop_weights.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(skills)} nodes -> {a.out_dir}")


if __name__ == "__main__":
    main()
