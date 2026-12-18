"""Run the Go-Browse SolverAgent on WebArena tasks against an OpenAI-compatible server.

    python webarena/eval/eval.py --model-id xtree --base-url http://127.0.0.1:8000/v1 --out results/xtree.jsonl

The task reward is the official BrowserGym/WebArena evaluator. Each task runs in
its own process group, so a hung browser is killed at --per-task-timeout-s.
Finished tasks in --out are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

TASK_IDS = Path(__file__).resolve().parent / "task_ids.txt"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go-browse-root", default=os.environ.get("GO_BROWSE_ROOT", "Go-Browse"))
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", required=True, help="JSONL file, one row per task")
    ap.add_argument("--task-ids", default=str(TASK_IDS), help="file with one task id per line")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--char-limit", type=int, default=70000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--per-task-timeout-s", type=int, default=1800)
    ap.add_argument("--concurrency", type=int, default=1)
    return ap.parse_args()


def run_task(task_id: int, args: argparse.Namespace) -> dict[str, Any]:
    import browsergym.webarena  # noqa: F401
    import gymnasium as gym
    from webexp.agents.solver_agent import SolverAgent

    agent = SolverAgent(
        model_id=args.model_id,
        model_id_2=args.model_id,
        base_url=args.base_url,
        base_url_2=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        char_limit=args.char_limit,
    )
    env, reward, actions, error = None, 0.0, [], ""
    try:
        env = gym.make(
            f"browsergym/webarena.{task_id}",
            headless=True,
            viewport={"width": 1280, "height": 1440},
            timeout=60000,
            wait_for_user_message=False,
            terminate_on_infeasible=True,
            action_mapping=agent.action_processor,
        )
        obs, _ = env.reset()
        agent.reset()
        done = False
        while not done and len(actions) < args.max_steps:
            action, _ = agent.get_action(agent.obs_preprocessor(obs))
            actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)[:1000]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return {"task_idx": task_id, "reward": float(reward), "success": float(reward) > 0.0,
            "n_steps": len(actions), "actions": actions, "error": error}


def _worker(result_queue, task_id: int, args: argparse.Namespace) -> None:
    os.setsid()
    result_queue.put(run_task(task_id, args))


def run_isolated(task_id: int, args: argparse.Namespace) -> dict[str, Any]:
    ctx = mp.get_context("fork")
    result_queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_worker, args=(result_queue, task_id, args))
    proc.start()
    proc.join(args.per_task_timeout_s)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not proc.is_alive():
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        proc.join(10)
    try:
        return result_queue.get_nowait()
    except queue.Empty:
        return {"task_idx": task_id, "reward": 0.0, "success": False, "n_steps": 0, "actions": [],
                "error": f"timeout_or_crash: exitcode={proc.exitcode}"}


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.go_browse_root).resolve()))
    task_ids = [int(x) for x in Path(args.task_ids).read_text().split()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["task_idx"] for line in out.read_text().splitlines() if line.strip()}
    pending = [t for t in task_ids if t not in done]
    print(f"{len(task_ids)} tasks, {len(done)} done, {len(pending)} pending", flush=True)

    lock = threading.Lock()

    def record(task_id: int) -> None:
        row = run_isolated(task_id, args)
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
            print(f"task={task_id} reward={row['reward']:.1f} steps={row['n_steps']} {row['error'][:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(record, pending))


if __name__ == "__main__":
    main()
