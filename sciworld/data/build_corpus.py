#!/usr/bin/env python3
"""Build the ScienceWorld mining corpus from AgentTraj-L (AgentGym/AgentTraj-L, sciworld_train.json).

Each record becomes one Trajectory. Every gpt turn "Thought: ... Action: <cmd>" becomes one Step
whose action is ``parse_command(cmd)`` and whose observation is the next human turn.
The record id carries no task, so the task family comes from the task text: each family's
template is the set of tokens shared by >= 80 % of its ScienceWorld task descriptions
(``family_desc_index.json``), and the record goes to the family whose idf-weighted template
it contains best. All records are expert demonstrations and count as successful.

    python sciworld/data/build_corpus.py --raw data/trajectories/raw_agenttrajl/sciworld_train.json \
        --out data/trajectories/scienceworld_agenttrajl_train.jsonl
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from xtree.envs.scienceworld_env import LOCATIONS, TASK_IDS, parse_command  # noqa: E402
from xtree.trajectory import Step, Trajectory, save_trajectories  # noqa: E402

RAW_URL = "https://huggingface.co/datasets/AgentGym/AgentTraj-L/resolve/main/sciworld_train.json"
OBS_TRUNCATE = 600
MIN_CONFIDENCE = 0.5          # template containment below this -> task_family "unknown"
TEMPLATE_THRESHOLD = 0.8      # share of a family's descriptions a template token appears in
INDEX_VARIATIONS = 30         # train variations per family in the description index
_OBS_MARKER = "This room is called"  # the first room observation starts here
_TA_RE = re.compile(r"^\s*Thought:\s*(.*?)\s*Action:\s*(.*?)\s*$", re.S)
_STOP = set(
    "your task is to a an the of on in and or if it be as with by around located "
    "you also see for them they this that will can into onto from at some are then "
    "next first second third room".split())
_LOC_PHRASES = sorted(set(LOCATIONS) | {"green house"}, key=len, reverse=True)


def tokens(text):
    """Content tokens of a task text, without room names and numbers."""
    t = re.sub(r"(?i)^task description:\s*", "", text.strip()).lower()
    for phrase in _LOC_PHRASES:
        t = t.replace(phrase, " ")
    t = re.sub(r"\d+(\.\d+)?", " ", t)
    return set(w for w in re.findall(r"[a-z\-]+", t) if w not in _STOP and len(w) > 1)


def build_family_index(path):
    """Task descriptions of up to 30 spread train variations per family (needs scienceworld)."""
    from xtree.envs.scienceworld_env import SciWorldEnv

    env, refs = SciWorldEnv(env_step_limit=100), {}
    try:
        for fam in TASK_IDS:
            train = sorted(env.variation_splits(fam)["train"])
            if len(train) > INDEX_VARIATIONS:
                step = (len(train) - 1) / (INDEX_VARIATIONS - 1)
                train = sorted({train[round(i * step)] for i in range(INDEX_VARIATIONS)})
            refs[fam] = [(env.reset(fam, v)["task_desc"] or "").strip() for v in train or [0]]
    finally:
        env.close()
    with open(path, "w") as f:
        json.dump(refs, f, ensure_ascii=False)
    return refs


class FamilyMatcher:
    """Assign a task text to the family whose idf-weighted template it contains best.

    Containment separates sibling families that differ by one template token ("unknown
    substance", "renewable"); on a tie the larger template wins. Containment is rounded
    so float-summation order cannot break ties.
    """

    def __init__(self, refs):
        self.template = {}
        for fam, descs in refs.items():
            counts = Counter(w for d in descs for w in tokens(d))
            need = max(1, math.ceil(TEMPLATE_THRESHOLD * len(descs))) if descs else 1
            self.template[fam] = set(w for w, c in counts.items() if c >= need)
        df = Counter(w for toks in self.template.values() for w in toks)
        n = len(self.template)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.default_idf = math.log(n + 1) + 1

    def weight(self, toks):
        return sum(self.idf.get(w, self.default_idf) for w in toks)

    def match(self, text):
        rec = tokens(text)
        scored = []
        for fam, tmpl in self.template.items():
            if tmpl:
                inter = self.weight(rec & tmpl)
                containment = inter / self.weight(tmpl)
                scored.append(((round(containment, 9), inter), containment, fam))
        if not scored:
            return "unknown", 0.0
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][2], scored[0][1]


def to_trajectory(rec, matcher):
    conv = rec["conversations"]
    first = conv[2]["value"]
    idx = first.find(_OBS_MARKER)
    utterance = (first[:idx] if idx >= 0 else first).strip()
    family, confidence = matcher.match(utterance)
    mapped = confidence >= MIN_CONFIDENCE
    if not mapped:
        family = "unknown"
    steps = []
    for i in range(3, len(conv)):
        if conv[i]["from"] != "gpt":
            continue
        m = _TA_RE.match(conv[i]["value"])
        if not m:
            raise ValueError(f"malformed Thought/Action turn {i} in {rec.get('item_id')}")
        cmd = next((ln.strip() for ln in m.group(2).splitlines() if ln.strip()), "")
        obs = ""
        if i + 1 < len(conv) and conv[i + 1]["from"] == "human":
            obs = conv[i + 1]["value"].strip()
            if obs.lower().startswith("observation:"):
                obs = obs[len("observation:"):].strip()
        steps.append(Step(obs_summary={"observation": obs[:OBS_TRUNCATE], "score": 0},
                          action=parse_command(cmd), thought=m.group(1).strip()))
    if steps:
        steps[-1].action.raw["terminal"] = True
    return Trajectory(
        task_id=f"{family}/{rec.get('item_id')}", task_family=family, utterance=utterance,
        steps=steps, success=True, reward=1.0, env_name="scienceworld",
        metadata={"item_id": rec.get("item_id"), "family_mapped": mapped,
                  "mapping_confidence": round(float(confidence), 4)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/trajectories/raw_agenttrajl/sciworld_train.json",
                    help="AgentTraj-L sciworld_train.json (downloaded if absent)")
    ap.add_argument("--family-index", default=os.path.join(HERE, "family_desc_index.json"),
                    help="task descriptions per family (built with scienceworld if absent)")
    ap.add_argument("--out", default="data/trajectories/scienceworld_agenttrajl_train.jsonl")
    a = ap.parse_args()

    if not os.path.exists(a.raw):
        os.makedirs(os.path.dirname(os.path.abspath(a.raw)), exist_ok=True)
        urllib.request.urlretrieve(RAW_URL, a.raw)
    with open(a.raw) as f:
        records = json.load(f)
    if os.path.exists(a.family_index):
        with open(a.family_index) as f:
            refs = json.load(f)
    else:
        refs = build_family_index(a.family_index)
    matcher = FamilyMatcher(refs)

    trajs = [to_trajectory(rec, matcher) for rec in records]
    fallbacks = sum(1 for t in trajs for s in t.steps if s.action.args.get("fallback"))
    save_trajectories(trajs, a.out)
    n_mapped = sum(t.metadata["family_mapped"] for t in trajs)
    print(f"{len(trajs)} trajectories, {sum(len(t.steps) for t in trajs)} actions, "
          f"{n_mapped} with a task family, {fallbacks} unparsed commands -> {a.out}")


if __name__ == "__main__":
    main()
