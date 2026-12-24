"""WebArena helpers over the Go-Browse trajectories (HF dataset apurvaga/go-browse-wa).

The dataset is flat: one row per (trajectory, step). A trajectory starts at
``step_number == 0`` and ends at the row whose ``next_step_idx == -1``. This module
parses those rows into the Trajectory schema used for mining and maps BrowserGym
calls to canonical verbs. It also renders gold actions for the node rows
(``render_action``) and matches predicted actions against them (``action_matches``).
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional

from ..trajectory import Action


# WebArena site ports (standard WebArena docker layout). Used to derive a
# stable task_family ("webarena/<site>").
PORT2SITE = {
    "7770": "shopping",
    "7780": "shopping_admin",
    "9999": "reddit",
    "8023": "gitlab",
    "3000": "map",
    "8888": "wikipedia",
}

_URL_PORT_RE = re.compile(r"url='https?://[^'/]*?:(\d+)")
_GOAL_RE = re.compile(r"#\s*Goal\s*\n(.*?)(?:\n\s*\n|#\s*Current page)", re.DOTALL)
# Accessibility-tree node line: "[149] link 'Find directions ...', url=..."
_AX_NODE_RE = re.compile(r"\[(\d+)\]\s+([A-Za-z][A-Za-z0-9_-]*)\s+'((?:[^'\\]|\\.)*)'")


# ---------------------------------------------------------------------------
# Action-string parsing (BrowserGym / WebArena high-level action space)
# ---------------------------------------------------------------------------

# Map BrowserGym function names to our normalized canonical verbs.
_VERB_MAP = {
    "click": "click",
    "dblclick": "click",
    "fill": "type",
    "type": "type",
    "select_option": "select",
    "press": "key",
    "keyboard_press": "key",
    "hover": "hover",
    "focus": "focus",
    "clear": "clear",
    "scroll": "scroll",
    "goto": "navigate",
    "go_back": "navigate",
    "go_forward": "navigate",
    "send_msg_to_user": "stop",
    "report_infeasible": "stop",
    "noop": "noop",
    "drag_and_drop": "drag",
    "upload_file": "upload",
}

# Functions whose first positional arg is the element bid.
_BID_FIRST = {
    "click", "dblclick", "fill", "type", "select_option", "press", "hover",
    "focus", "clear", "drag_and_drop", "upload_file",
}

_CALL_RE = re.compile(r"^\s*([a-zA-Z_]\w*)\s*\((.*)\)\s*$", re.DOTALL)


def _split_args(inner: str) -> List[Any]:
    """Parse a call's argument list tolerantly into Python values.

    Tries ast.literal_eval first (handles quoted strings with commas/quotes);
    falls back to a quote-aware top-level split that strips one layer of
    quoting.  Returns a list of args (strings/ints)."""
    inner = inner.strip()
    if not inner:
        return []
    try:
        val = ast.literal_eval("(" + inner + ",)")
        return list(val)
    except Exception:
        pass
    # Fallback: split on top-level commas not inside quotes.
    out: List[Any] = []
    buf = []
    quote = None
    i = 0
    while i < len(inner):
        c = inner[i]
        if quote:
            if c == "\\" and i + 1 < len(inner):
                buf.append(inner[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            else:
                buf.append(c)
        else:
            if c in "'\"":
                quote = c
            elif c == ",":
                out.append("".join(buf).strip())
                buf = []
            else:
                buf.append(c)
        i += 1
    if buf:
        out.append("".join(buf).strip())
    return out


def parse_action_string(s: str) -> Dict[str, Any]:
    """Parse a BrowserGym action string into a normalized dict.

    Returns {"fn", "verb", "bid", "text", "option", "key", "message", "url",
    "raw"}.  Missing fields are None.  ``verb`` is the canonical verb used by
    the canonicalizer; ``fn`` is the original BrowserGym function name.
    """
    out: Dict[str, Any] = {
        "fn": "", "verb": "noop", "bid": None, "text": None, "option": None,
        "key": None, "message": None, "url": None, "raw": s,
    }
    if not s:
        return out
    s = s.strip()
    m = _CALL_RE.match(s)
    if not m:
        # Sometimes the action is bare (no parens) — treat as the verb token.
        out["fn"] = s.split("(")[0].strip()
        out["verb"] = _VERB_MAP.get(out["fn"], out["fn"] or "noop")
        return out
    fn, inner = m.group(1), m.group(2)
    args = _split_args(inner)
    out["fn"] = fn
    out["verb"] = _VERB_MAP.get(fn, fn)

    def _arg(i: int) -> Optional[Any]:
        return args[i] if i < len(args) else None

    if fn in _BID_FIRST:
        b = _arg(0)
        out["bid"] = str(b) if b is not None else None
    if fn in ("fill", "type"):
        out["text"] = _arg(1) if _arg(1) is not None else ""
    elif fn == "select_option":
        out["option"] = _arg(1) if _arg(1) is not None else ""
    elif fn == "press":
        out["key"] = _arg(1) if _arg(1) is not None else ""
    elif fn == "goto":
        out["url"] = _arg(0)
    elif fn in ("send_msg_to_user", "report_infeasible"):
        out["message"] = _arg(0) if _arg(0) is not None else ""
    return out


# ---------------------------------------------------------------------------
# Accessibility-tree parsing
# ---------------------------------------------------------------------------

def parse_ax_tree(user_content: str) -> Dict[str, Dict[str, str]]:
    """Build {bid: {"role", "name"}} from a prompt's accessibility tree."""
    out: Dict[str, Dict[str, str]] = {}
    for bid, role, name in _AX_NODE_RE.findall(user_content):
        if bid not in out:  # first occurrence wins
            out[bid] = {"role": role, "name": name}
    return out


def extract_goal(user_content: str) -> str:
    m = _GOAL_RE.search(user_content)
    return m.group(1).strip() if m else ""


def site_from_user(user_content: str) -> str:
    m = _URL_PORT_RE.search(user_content)
    if m:
        return PORT2SITE.get(m.group(1), f"port{m.group(1)}")
    return "unknown"


# Map an accessibility-tree role to a canonicalizer-friendly target dict.
def ax_role_to_target(role: str, name: str, bid: str) -> Dict[str, Any]:
    r = (role or "").lower()
    t: Dict[str, Any] = {"id": str(bid), "near_label": name or "", "text": name or ""}
    if r == "link":
        t["role_attr"] = "link"
    elif r in ("button",):
        t["role_attr"] = "button"
    elif r == "checkbox":
        t["role_attr"] = "checkbox"
    elif r == "radio":
        t["role_attr"] = "radio"
    elif r == "tab":
        t["role_attr"] = "tab"
    elif r in ("option", "menuitem", "menuitemcheckbox", "menuitemradio"):
        t["role_attr"] = "option"
    elif r in ("textbox", "searchbox"):
        t["tag"] = "input"
        t["input_type"] = "text"
    elif r in ("combobox", "listbox"):
        t["tag"] = "select"
    else:
        t["tag"] = r or "element"
    return t


# ---------------------------------------------------------------------------
# Gold actions of the node rows (SFT and RL data)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a text-only web agent. Given the task, current observation, and "
    "previous actions, output the next executable web action sequence. Your "
    "answer must be one JSON object: {\"steps\": [{\"thought\": \"...\", "
    "\"action\": \"...\"}, ...]}. Use only the action strings in the web "
    "agent action space."
)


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


# ---------------------------------------------------------------------------
# Action parsing and matching for the node reward
# Matching is canonical at the BrowserGym-call level: quote style, whitespace and
# known function aliases do not count, but the operation and its arguments must match.
# ---------------------------------------------------------------------------

def extract_actions(text: str) -> List[str]:
    """Extract action strings from model output.

    Accepted formats:
      * {"steps": [{"thought": "...", "action": "click('1')"}]}
      * [{"thought": "...", "action": "click('1')"}]
      * {"action": "click('1')"}
      * plain text containing action-like function calls as a fallback
    """

    text = (text or "").strip()
    payload = _parse_jsonish(text)
    actions: List[str] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("steps"), list):
            actions = [
                str(step.get("action", ""))
                for step in payload["steps"]
                if isinstance(step, dict) and step.get("action")
            ]
        elif payload.get("action"):
            actions = [str(payload["action"])]
        elif isinstance(payload.get("actions"), list):
            actions = [str(x) for x in payload["actions"]]
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and item.get("action"):
                actions.append(str(item["action"]))
            elif isinstance(item, str):
                actions.append(item)

    if not actions:
        actions = _fallback_action_calls(text)

    return [canonical_action(a) for a in actions if str(a).strip()]


def action_matches(predicted: str, expected: str) -> bool:
    predicted = canonical_action(predicted)
    expected = canonical_action(expected)
    if predicted == expected:
        return True
    predicted_sig = _action_signature(predicted)
    expected_sig = _action_signature(expected)
    return predicted_sig is not None and expected_sig is not None and predicted_sig == expected_sig


def _parse_jsonish(text: str) -> Any:
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        candidate = _strip_code_fence(candidate.strip())
        try:
            return json.loads(candidate)
        except Exception:
            try:
                return ast.literal_eval(candidate)
            except Exception:
                continue
    return None


def _strip_code_fence(text: str) -> str:
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text


_ACTION_CALL_RE = re.compile(
    r"\b(?:click|fill|type|select_option|keyboard_press|press|hotkey|scroll|goto|"
    r"send_msg_to_user|report_infeasible|stop|noop|submit|hover|focus|clear|"
    r"go_back|go_forward|dblclick|drag_and_drop|upload_file|get_text|inspect|"
    r"get_by_test_id|get_text_from_element)\s*\([^()\n]*\)"
)


def canonical_action(action: str) -> str:
    """Normalize superficial syntax while preserving executable semantics."""

    action = str(action).strip()
    canonical = _canonicalize_action_call(action)
    if canonical:
        return canonical
    action = _SPACE_RE.sub(" ", action)
    action = re.sub(r"\s*\(\s*", "(", action)
    action = re.sub(r"\s*,\s*", ", ", action)
    action = re.sub(r"\s*=\s*", "=", action)
    action = re.sub(r"\s*\)\s*$", ")", action)
    return action


def _canonicalize_action_call(action: str) -> str | None:
    """Canonicalize Python-like BrowserGym calls such as click("12").

    Exact matching should be semantic at the action-call level. Quote style and
    harmless whitespace are not meaningful differences for executable actions.
    """

    signature = _action_signature(action)
    if signature is None:
        return None
    fn, args, kwargs = signature
    rendered_args = [repr(arg) for arg in args]
    rendered_args.extend(f"{key}={value!r}" for key, value in kwargs)
    return f"{fn}({', '.join(rendered_args)})"


_FN_ALIASES = {
    "type": "fill",
    "select": "select_option",
    "keyboard_press": "press",
    "hotkey": "press",
}


def _action_signature(action: str) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]] | None:
    try:
        node = ast.parse(str(action).strip(), mode="eval").body
    except Exception:
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None

    fn = _FN_ALIASES.get(node.func.id, node.func.id)
    args = tuple(_literal_arg(arg) for arg in node.args)
    kwargs = tuple(sorted((kw.arg or "", _literal_arg(kw.value)) for kw in node.keywords))
    return fn, args, kwargs


def _literal_arg(node: ast.AST) -> str:
    try:
        value = ast.literal_eval(node)
    except Exception:
        try:
            value = ast.unparse(node)
        except Exception:
            value = ""
    return str(value)


def _fallback_action_calls(text: str) -> List[str]:
    return [m.group(0) for m in _ACTION_CALL_RE.finditer(text)]
