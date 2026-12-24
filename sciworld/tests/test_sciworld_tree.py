import json
import os
import subprocess
import sys

import pytest
from conftest import ROOT, SW, load

TREE = f"{SW}/data/xtree_tree.json"
CORPUS = os.environ.get("SW_CORPUS", f"{ROOT}/data/trajectories/scienceworld_agenttrajl_train.jsonl")
RAW = os.environ.get("SW_RAW", f"{ROOT}/data/trajectories/raw_agenttrajl/sciworld_train.json")


def nodes():
    with open(TREE) as f:
        return {n["id"]: n for n in json.load(f)["nodes"]}


def test_tree_shape():
    tree = nodes()
    skills = [n for n in tree.values() if n["level"] > 0]
    assert len(skills) == 80
    assert max(n["length"] for n in skills) <= 8
    for n in skills:
        a, b = (tree[c] for c in n["children"])
        assert n["level"] == max(a["level"], b["level"]) + 1
        assert n["length"] == a["length"] + b["length"]
        for acts in n["actions"]:
            assert len(acts) == n["length"]
            assert acts[:a["length"]] in a["actions"] and acts[a["length"]:] in b["actions"]


def test_bank_matches_tree():
    tree = nodes()
    with open(f"{SW}/data/bank/skill_mapping.json") as f:
        mapping = json.load(f)
    for name, fn in mapping["skill_files"].items():
        text = open(f"{SW}/data/bank/{fn}").read()
        for line in text.splitlines():
            if line.startswith("- "):
                sid = line.split("  [")[1].split(",")[0]
                assert tree[sid]["level"] > 0


@pytest.mark.skipif(not os.path.exists(CORPUS), reason="AgentTraj-L corpus not available")
def test_remining_reproduces_the_tree():
    mine = load("data/mine_tree.py", "mine_tree")
    from xtree.config import load_config
    from xtree.trajectory import load_trajectories
    from xtree.pipeline import mine_tree

    trajs = mine.select_trajectories(load_trajectories(CORPUS), 2120, 0)
    source, mr = mine_tree(trajs, dict(load_config(f"{ROOT}/configs/scienceworld.yaml")),
                           only_successful=False)
    assert len(source) == 1673
    assert {n["id"]: n for n in mine.compact_tree(source, mr)} == nodes()


def _corpus_fields(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return [(r["task_id"], r["task_family"], r["utterance"], r["steps"], r["success"]) for r in rows]


@pytest.mark.skipif(not (os.path.exists(RAW) and os.path.exists(CORPUS)),
                    reason="raw AgentTraj-L file or corpus not available")
def test_corpus_build_reproduces_the_corpus(tmp_path):
    out = tmp_path / "corpus.jsonl"
    subprocess.run([sys.executable, f"{SW}/data/build_corpus.py", "--raw", RAW, "--out", str(out)], check=True)
    built, ref = _corpus_fields(out), _corpus_fields(CORPUS)
    assert len(built) == 2120
    assert built == ref
