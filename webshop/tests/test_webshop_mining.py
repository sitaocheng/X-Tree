"""Re-mine the shipped tree and weights. Needs the corpus from data/build_corpus.py."""

import json
import os
import subprocess
import sys

import pytest

WEBSHOP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(os.environ.get("DATA_DIR", ""), "webshop_eto_train.jsonl")


@pytest.mark.skipif(not os.path.exists(CORPUS), reason="set DATA_DIR to the dir of webshop_eto_train.jsonl")
def test_remine_reproduces_shipped_tree(tmp_path):
    subprocess.run([sys.executable, os.path.join(WEBSHOP, "data", "mine.py"),
                    "--corpus", CORPUS, "--out-dir", str(tmp_path)], check=True)
    for name in ("webshop_xtree.json", "webshop_weights.json"):
        with open(tmp_path / name) as f, open(os.path.join(WEBSHOP, "trees", name)) as g:
            assert json.load(f) == json.load(g), name
