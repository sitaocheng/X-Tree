"""Success rate over the 694 deterministic tasks (fuzzy-match tasks excluded), official and normalized.

    python webarena/eval/score.py results/xtree.jsonl

A task counts as solved when the official evaluator returns 1, or, for an
exact_match task, when the normalized gold string appears verbatim in the
agent's final send_msg_to_user text. Missing tasks count as failures.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import re
import unicodedata
from pathlib import Path

TASK_IDS = Path(__file__).resolve().parent / "task_ids.txt"


def normalize(s: str) -> str:
    """Casefold; drop currency, thousands and trademark marks; punctuation to space."""
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = s.replace("™", "").replace("®", "").replace("$", "").replace(",", "")
    s = re.sub(r"[^\w\s./\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def terminal_text(row: dict) -> str:
    out = []
    for a in row.get("actions") or []:
        s = a if isinstance(a, str) else json.dumps(a)
        out += [m[:4000] for m in re.findall(r"send_msg_to_user\((.*)", s, re.S)]
    return " ".join(out)


def load_gold(config: str | None) -> dict[int, str]:
    if config:
        tasks = json.loads(Path(config).read_text())
    else:
        import webarena

        tasks = json.loads(importlib.resources.files(webarena).joinpath("test.raw.json").read_text())
    return {
        int(t["task_id"]): t["eval"]["reference_answers"]["exact_match"]
        for t in tasks
        if "exact_match" in (t.get("eval", {}).get("reference_answers") or {})
    }


def score(rows: dict[int, dict], task_ids: list[int], gold: dict[int, str]) -> dict:
    solved = recovered = 0
    for t in task_ids:
        r = rows.get(t)
        if r is None:
            continue
        if (r.get("reward") or 0) > 0:
            solved += 1
        elif t in gold and normalize(gold[t]) and normalize(gold[t]) in normalize(terminal_text(r)):
            recovered += 1
    n = len(task_ids)
    return {"n_tasks": n, "n_evaluated": sum(t in rows for t in task_ids),
            "sr": round(100.0 * solved / n, 2), "sr_norm": round(100.0 * (solved + recovered) / n, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", help="JSONL written by eval.py")
    ap.add_argument("--task-ids", default=str(TASK_IDS))
    ap.add_argument("--config", default=None, help="WebArena test.raw.json (default: the installed webarena package)")
    args = ap.parse_args()

    rows = {}
    for line in Path(args.results).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[int(r["task_idx"])] = r
    task_ids = [int(x) for x in Path(args.task_ids).read_text().split()]
    print(json.dumps(score(rows, task_ids, load_gold(args.config)), indent=2))


if __name__ == "__main__":
    main()
