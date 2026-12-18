"""Render the cover500 trajectories as multi-turn SFT rows in the RL prompt format.

One row per expert step: the verl-agent WebShop prompt (history length 2) and
the response "<think>{thought}</think><action>{action}</action>". Observations
come untruncated from the raw ETO json; admissible actions are rebuilt from the
page text. Rows over --max-tokens are dropped and 5% are held out for val loss.

    python webshop/data/build_sft.py --corpus $DATA_DIR/webshop_eto_train.jsonl \
        --eto $DATA_DIR/webshop_sft.json --ids $DATA_DIR/cover500_ids.json \
        --tokenizer $MODEL_PATH --out-dir $DATA_DIR/sft
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from xtree.trajectory import load_trajectories  # noqa: E402

WEBSHOP_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e‑commerce environment.
Your task is to: {task_description}.
Your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

WEBSHOP_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e‑commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

_BUTTONS_ITEM = ["Back to Search", "< Prev", "Description", "Features", "Reviews", "Attributes", "Buy Now"]
_BUTTONS_RESULTS = ["Back to Search", "Next >", "< Prev"]
_ASIN_RE = re.compile(r"^[A-Z0-9]{10}$")
HISTORY_LENGTH = 2
PROMPT_CHAR_CAP = 13000  # verl-agent falls back to the no-history prompt above this


def strip_obs_prefix(text):
    t = text.strip()
    return t[len("Observation:"):].strip() if t.startswith("Observation:") else t


def format_obs(raw_obs, instruction):
    parts = [p.strip() for p in raw_obs.split("[SEP]") if p.strip()]
    try:
        idx = parts.index(instruction.strip())
        return " [SEP] ".join(f"'{p}'" for p in parts[idx + 1:])
    except ValueError:
        return raw_obs


def avail_actions(raw_obs, instruction, goal_option_types, expert_action):
    parts = [p.strip() for p in raw_obs.split("[SEP]") if p.strip()]
    try:
        parts = parts[parts.index(instruction.strip()) + 1:]
    except ValueError:
        pass
    low = [p.lower() for p in parts]
    acts = []
    if "buy now" in low:  # item page
        acts += [f"click[{b.lower()}]" for b in _BUTTONS_ITEM if b.lower() in low]
        if "< prev" in low:
            lo = low.index("< prev") + 1
            hi = next((i for i, p in enumerate(low) if p.startswith("price:")), len(parts))
            types = {t.lower() for t in goal_option_types}
            buttons = {b.lower() for b in _BUTTONS_ITEM}
            for c in (parts[lo:hi - 1] if hi - 1 > lo else []):  # drop the title
                if c.lower() not in types and c.lower() not in buttons:
                    acts.append(f"click[{c.lower()}]")
    elif any("total results:" in p for p in low):  # results page
        acts += [f"click[{b.lower()}]" for b in _BUTTONS_RESULTS if b.lower() in low]
        acts += [f"click[{p.lower()}]" for p in parts if _ASIN_RE.match(p)]
    else:  # search page
        acts.append("search[<your query>]")
    ea = expert_action.strip().lower()
    if ea.startswith("search[") and "search[<your query>]" not in acts:
        acts.insert(0, "search[<your query>]")
    elif ea.startswith("click[") and ea not in acts:
        acts.append(ea)
    return acts


def render(traj, raw_obs):
    ins = traj.utterance
    types = list((traj.metadata.get("goal") or {}).get("typed_options", {}))
    obs = [format_obs(o, ins) for o in raw_obs]
    acts = [st.action.raw.get("action_str", "") for st in traj.steps]
    rows = []
    for j, st in enumerate(traj.steps):
        avail = "\n".join(f"'{s}'," for s in avail_actions(raw_obs[j], ins, types, acts[j]))
        no_his = WEBSHOP_TEMPLATE_NO_HIS.format(task_description=ins, current_observation=obs[j],
                                                available_actions=avail)
        prompt = no_his
        if j > 0:
            m = min(HISTORY_LENGTH, j)
            hist = "\n".join(f"[Observation {k + 1}: '{obs[k]}', Action {k + 1}: '{acts[k]}']"
                             for k in range(j - m, j))
            prompt = WEBSHOP_TEMPLATE.format(task_description=ins, step_count=j, history_length=m,
                                             action_history=hist, current_step=j + 1,
                                             current_observation=obs[j], available_actions=avail)
            if len(prompt) > PROMPT_CHAR_CAP:
                prompt = no_his
        rows.append([{"role": "user", "content": prompt},
                     {"role": "assistant", "content": f"<think>{st.thought}</think><action>{acts[j]}</action>"}])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eto", required=True, help="raw ETO webshop_sft.json")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--tokenizer", required=True, help="Qwen2.5 model dir (length filter)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer

    with open(a.eto) as f:
        raw = {f"webshop/eto_{r['id']}": r for r in json.load(f)}
    with open(a.ids) as f:
        want = set(json.load(f)["task_ids"])
    rows = []
    for t in sorted((t for t in load_trajectories(a.corpus) if t.task_id in want), key=lambda t: t.task_id):
        conv = raw[t.task_id]["conversations"]
        rows += render(t, [strip_obs_prefix(conv[i]["value"]) for i in range(2, len(conv), 2)])

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    kept = [m for m in rows if len(tok.apply_chat_template(m, tokenize=True)) <= a.max_tokens]
    random.Random(0).shuffle(kept)
    n_val = int(len(kept) * a.val_frac)
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame({"messages": kept[n_val:]}).to_parquet(os.path.join(a.out_dir, "train.parquet"), index=False)
    pd.DataFrame({"messages": kept[:n_val]}).to_parquet(os.path.join(a.out_dir, "val.parquet"), index=False)
    print(f"{len(rows)} rows, {len(rows) - len(kept)} over {a.max_tokens} tokens dropped, "
          f"{len(kept) - n_val} train / {n_val} val -> {a.out_dir}")


if __name__ == "__main__":
    main()
