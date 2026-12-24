#!/usr/bin/env python3
"""Evaluate a served policy on an RLVMR ScienceWorld fold (G0/G1/G2 test pairs).

Uses RLVMR's ScienceWorld prompt and step loop: the multiple-choice prompt with the available actions,
a two-step observation history plus the last three outputs, one executed action per turn, and a
30-action budget. Decoding is greedy (temperature 0). The task line is ScienceWorld's task description
(taskDesc) of the episode. A completion without an <action> tag still steps its last 20 characters,
as RLVMR's projection does. SR counts episodes that reach score 100.

    python sciworld/eval/eval_sciworld.py --base-url http://127.0.0.1:8000/v1 --model policy \
        --fold 0 --out results/g0.json
"""
import argparse
import json
import os
import queue
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts import load_templates  # noqa: E402

ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
PLANNING_RE = re.compile(r"<planning>(.*?)</planning>", re.DOTALL)


class ChatModel:
    """OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, base_url, model, max_tokens=1024):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens

    def generate(self, prompt):
        import requests
        r = requests.post(self.url, timeout=120, json={
            "model": self.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": self.max_tokens})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def available_actions(env):
    up = env._env
    return (f"Valid_actions: {up.get_possible_actions()}, OBJ needs to be replaced with one "
            f"of the following objects: {up.get_possible_objects()}\n example: "
            f"<action>focus on door</action>")


def build_prompt(templates, task, buffer, planning, obs, avail, history_length=2):
    first_tpl, step_tpl = templates
    if not buffer:
        return first_tpl.format(task_description=task, current_observation=obs, available_actions=avail)
    start = len(buffer) - history_length
    hist = ""
    for j in range(start):
        hist += f"\n[Step {j + 1}, Action {j + 1}: '{buffer[j]['action']}']"
    for j, rec in enumerate(buffer[-history_length:]):
        n = start + j + 1
        hist += f"\n[Step {n}, Observation {n}: '{rec['text_obs']}', Action {n}: '{rec['action']}']"
    k = min(3, len(buffer))
    hist += "\n- recent reasoning process: \n"
    for j, rec in enumerate(buffer[-k:]):
        n = len(buffer) - k + j + 1
        hist += f"[Step {n}, output {n}: '{rec['full_output']}']\n"
    return step_tpl.format(task_description=task, step_count=len(buffer),
                           history_length=len(buffer[-history_length:]), action_history=hist.strip(),
                           current_step=len(buffer) + 1, current_observation=obs,
                           planning=planning, available_actions=avail)


def run_episode(env, templates, task_name, variation, model, max_actions=30):
    obs = env.reset(task_name, variation, simplifications="easy")
    task, cur_obs = obs.get("task_desc") or task_name, obs.get("observation", "")
    score, done, buffer, planning = int(obs.get("score", 0) or 0), False, [], "No plan."
    while not done and len(buffer) < max_actions:
        completion = model.generate(build_prompt(templates, task, buffer, planning, cur_obs,
                                                 available_actions(env)))
        m = PLANNING_RE.search(completion)
        if m:
            planning = m.group(1).strip()
        acts = [a.strip() for a in ACTION_RE.findall(completion) if a.strip()]
        cmd = acts[0] if acts else completion[-20:].strip()
        pre_obs = cur_obs
        obs, _, done = env.step(cmd)
        score = int(obs.get("score", score) or 0)
        cur_obs = obs.get("observation", "")
        buffer.append({"text_obs": pre_obs, "action": cmd, "full_output": completion})
    return {"task_name": task_name, "variation": variation, "score": score, "done": bool(done),
            "success": score >= 100, "actions": len(buffer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, choices=[0, 1, 2], required=True, help="G0, G1 or G2")
    ap.add_argument("--rlvmr-dir", default=os.environ.get("RLVMR_DIR"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from xtree.envs.scienceworld_env import SciWorldEnv
    _, _, first_tpl, step_tpl = load_templates(a.rlvmr_dir)
    idx_path = os.path.join(a.rlvmr_dir, "agent_system", "environments", "env_package", "sciworld",
                            "variations_idx", f"L{a.fold}_idx.json")
    with open(idx_path) as f:
        pairs = json.load(f)["test"]
    model = ChatModel(a.base_url, a.model)
    envs = [SciWorldEnv(env_step_limit=100) for _ in range(a.workers)]
    names = envs[0].task_names()
    pool = queue.Queue()
    for e in envs:
        pool.put(e)

    def one(pair):
        e = pool.get()
        try:
            return run_episode(e, (first_tpl, step_tpl), names[int(pair[0])], int(pair[1]), model)
        finally:
            pool.put(e)

    try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            results = list(ex.map(one, pairs))
    finally:
        for e in envs:
            e.close()
    sr = sum(r["success"] for r in results) / max(1, len(results))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"fold": f"G{a.fold}", "n_episodes": len(results), "success_rate": sr,
                   "results": results}, f, indent=1)
    print(f"G{a.fold}: SR {100 * sr:.1f} over {len(results)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
