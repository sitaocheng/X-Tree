"""Mine one X-Tree over a trajectory pool, and render web actions for the WebArena node rows.

``sciworld/data/mine_tree.py`` and ``webarena/data/build_data.py`` call ``mine_tree``.
``build_data.py`` turns each node occurrence of the final parse into one RL row, with
``SYSTEM_PROMPT`` and ``render_action``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from ..miner import MineResult
from ..pipeline import mine_xtree
from ..trajectory import Action, Trajectory


SYSTEM_PROMPT = (
    "You are a text-only web agent. Given the task, current observation, and "
    "previous actions, output the next executable web action sequence. Your "
    "answer must be one JSON object: {\"steps\": [{\"thought\": \"...\", "
    "\"action\": \"...\"}, ...]}. Use only the action strings in the web "
    "agent action space."
)


def mine_tree(
    trajectories: List[Trajectory],
    cfg: Dict[str, Any],
    *,
    only_successful: bool = True,
) -> Tuple[List[Trajectory], MineResult]:
    """Mine one X-Tree over the trajectories (only the successful ones by default)."""

    source_trajs = [t for t in trajectories if (t.success or not only_successful)]
    if not source_trajs:
        raise ValueError("no trajectories left after filtering; cannot mine a tree")

    _lib, intermediate = mine_xtree(
        source_trajs,
        cfg,
        return_intermediate=True,
    )
    result: MineResult = intermediate["result"]
    return source_trajs, result


def render_action(action: Action) -> str:
    """Render a normalized action as a BrowserGym-like high-level action."""

    raw = action.raw or {}
    raw_action = raw.get("action_str") or raw.get("parsed_action")
    if isinstance(raw_action, str) and raw_action.strip():
        return normalize_action(raw_action)

    verb = (action.action_type or "").lower()
    target = action.target or {}
    args = action.args or {}
    ref = (
        target.get("bid")
        or target.get("id")
        or target.get("ref")
        or target.get("backend_node_id")
        or target.get("node_id")
    )

    if verb in {"click", "hover"}:
        return f"{verb}({_quote(ref)})" if ref is not None else f"{verb}()"
    if verb in {"type", "fill"}:
        text = args.get("text", "")
        return f"fill({_quote(ref)}, {_quote(text)})" if ref is not None else f"fill({_quote(text)})"
    if verb == "select":
        option = args.get("option", args.get("value", args.get("text", "")))
        return f"select_option({_quote(ref)}, {_quote(option)})" if ref is not None else f"select_option({_quote(option)})"
    if verb in {"key", "press", "hotkey"}:
        return f"keyboard_press({_quote(args.get('key', args.get('hotkey', 'Enter')))})"
    if verb in {"scroll"}:
        delta = args.get("delta", args.get("direction", "down"))
        return f"scroll({_quote(delta)})"
    if verb in {"navigate", "goto"}:
        return f"goto({_quote(args.get('url', target.get('url', '')))})"
    if verb in {"submit", "stop", "noop"}:
        return f"{verb}()"
    if verb in {"send_msg", "send_msg_to_user"}:
        return f"send_msg_to_user({_quote(args.get('message', args.get('text', '')))} )".replace(" )", ")")
    return f"{verb}({_quote(ref)})" if ref is not None else f"{verb}()"


def _quote(value: Any) -> str:
    return repr("" if value is None else str(value))


_SPACE_RE = re.compile(r"\s+")


def normalize_action(action: str) -> str:
    """Normalize superficial whitespace without changing quoted arguments."""

    action = str(action).strip()
    action = _SPACE_RE.sub(" ", action)
    action = re.sub(r"\s*\(\s*", "(", action)
    action = re.sub(r"\s*,\s*", ", ", action)
    action = re.sub(r"\s*\)\s*$", ")", action)
    return action
