"""Build the WebShop mining corpus from the ETO expert demonstrations.

Each ETO record becomes one Trajectory. The instruction is matched to its
WebShop goal, which gives the product category (task family) and the typed
goal options that turn click<option> into click<option-{type}>.

    python webshop/data/build_corpus.py --webshop-data $WEBSHOP_ROOT/data \
        --out $DATA_DIR/webshop_eto_train.jsonl
"""

import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from xtree.envs.webshop_env import parse_command, refine_option_type  # noqa: E402
from xtree.trajectory import Step, Trajectory, save_trajectories  # noqa: E402

ETO_URL = ("https://huggingface.co/datasets/agent-eto/eto-sft-trajectory/"
           "resolve/main/data/webshop_sft.json")
OBS_TRUNCATE = 600
_TURN_RE = re.compile(r"^\s*Thought:\s*(.*?)\s*Action:\s*(.*?)\s*$", re.S)
_PRICE_RE = re.compile(r",?\s*and price (?:lower|less) than [\d.]+ dollars\s*$", re.I)


def norm_instruction(text):
    t = " ".join(str(text).lower().split()).rstrip(".").strip()
    return _PRICE_RE.sub("", t).rstrip(".,; ").strip()


def typed_options(entry):
    out = {}
    for s in entry.get("options") or []:
        if ":" in s:
            k, v = s.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def instruction_of(first_obs):
    segs = [s.strip() for s in first_obs.split("[SEP]")]
    i = next(k for k, s in enumerate(segs) if s.lower().startswith("instruction"))
    body = [s for s in segs[i + 1:] if s]
    if body and body[-1].lower() == "search":
        body = body[:-1]
    return " ".join(body).strip()


def to_trajectory(rec):
    conv = rec["conversations"]
    steps = []
    for i in range(3, len(conv), 2):
        thought, cmd = _TURN_RE.match(conv[i]["value"]).groups()
        obs = conv[i + 1]["value"].strip() if i + 1 < len(conv) else ""
        steps.append(Step(obs_summary={"observation": obs[:OBS_TRUNCATE], "score": 0},
                          action=parse_command(cmd.strip()), thought=thought.strip()))
    steps[-1].action.raw["terminal"] = True
    reward = float(rec.get("reward", 0.0))
    return Trajectory(task_id=f"webshop/eto_{rec['id']}", task_family="unknown",
                      utterance=instruction_of(conv[2]["value"]), steps=steps,
                      success=reward == 1.0, reward=reward, env_name="webshop",
                      metadata={"eto_id": str(rec["id"]), "source_model": rec.get("source")})


def iter_json_array(path, chunk=1 << 24):
    """Stream the elements of a top-level JSON array (items_shuffle.json is 5.5 GB)."""
    dec = json.JSONDecoder()
    with open(path) as f:
        buf = f.read(chunk)
        pos = buf.index("[") + 1
        while True:
            while pos < len(buf) and buf[pos] in " \n\r\t,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                obj, pos = dec.raw_decode(buf, pos)
                yield obj
            except (json.JSONDecodeError, IndexError):
                more = f.read(chunk)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webshop-data", required=True,
                    help="WebShop data dir with items_human_ins.json and items_shuffle.json")
    ap.add_argument("--eto", default=None, help="cached webshop_sft.json (downloaded if absent)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    eto_path = a.eto or os.path.join(os.path.dirname(os.path.abspath(a.out)), "webshop_sft.json")
    if not os.path.exists(eto_path):
        urllib.request.urlretrieve(ETO_URL, eto_path)
    with open(eto_path) as f:
        records = json.load(f)

    goals = {}
    with open(os.path.join(a.webshop_data, "items_human_ins.json")) as f:
        for entries in json.load(f).values():
            for e in entries:
                goals.setdefault(norm_instruction(e.get("instruction", "")), e)
    category = {}
    for p in iter_json_array(os.path.join(a.webshop_data, "items_shuffle.json")):
        category.setdefault(p.get("asin"), p.get("category"))

    trajs = []
    for rec in records:
        t = to_trajectory(rec)
        goal = goals.get(norm_instruction(t.utterance))
        if goal:
            opts = typed_options(goal)
            t.task_family = category.get(goal.get("asin")) or "unknown"
            t.metadata["goal"] = {"asin": goal.get("asin"), "typed_options": opts}
            for st in t.steps:
                if st.action.target.get("tag") == "option":
                    refine_option_type(st.action, opts)
        trajs.append(t)
    save_trajectories(trajs, a.out)
    n_succ = sum(t.success for t in trajs)
    print(f"{len(trajs)} trajectories ({n_succ} successful), "
          f"{sum(len(t.steps) for t in trajs)} actions -> {a.out}")


if __name__ == "__main__":
    main()
