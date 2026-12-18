"""Action parsing and matching for the WebArena node reward.

Matching is canonical at the BrowserGym-call level: quote style, whitespace and
known function aliases do not count, but the operation and its arguments must match.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, List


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

    return [normalize_action(a) for a in actions if str(a).strip()]


def action_matches(predicted: str, expected: str) -> bool:
    predicted = normalize_action(predicted)
    expected = normalize_action(expected)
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


_CALL_RE = re.compile(
    r"\b(?:click|fill|type|select_option|keyboard_press|press|hotkey|scroll|goto|"
    r"send_msg_to_user|report_infeasible|stop|noop|submit|hover|focus|clear|"
    r"go_back|go_forward|dblclick|drag_and_drop|upload_file|get_text|inspect|"
    r"get_by_test_id|get_text_from_element)\s*\([^()\n]*\)"
)


_SPACE_RE = re.compile(r"\s+")


def normalize_action(action: str) -> str:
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
    return [m.group(0) for m in _CALL_RE.finditer(text)]

