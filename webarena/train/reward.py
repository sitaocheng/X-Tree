"""Node reward for offline X-Tree RL on WebArena.

For a node of horizon H where the policy matched the first m gold actions:

    r = (1 - ALPHA) * m/H + ALPHA * (1 + GAMMA * depth * [H >= 2]) * [m == H]

When the node ends in the terminal ``send_msg_to_user`` step the prefix weight
gives DELTA to the answer grounding score:

    r = (1 - ALPHA - DELTA) * m/H + ALPHA * (1 + GAMMA * depth * [H >= 2]) * [m == H] + DELTA * F1

The depth factor scales the completion term only: GRPO normalizes advantages
per prompt, so a factor on the whole reward would cancel.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from xtree.envs.webarena_env import action_matches

ALPHA = 0.3            # weight of full-node completion
GAMMA = 0.5            # extra completion credit per tree depth
DELTA = 0.3            # weight of the terminal answer F1
ANSWER_THRESH = 0.5    # answer F1 that counts as matching the terminal step
MIN_NODE_LEN = 2       # depth bonus applies to multi-action nodes only

_SEND_MSG_RE = re.compile(r"send_msg_to_user\(\s*(['\"])(.*)\1\s*\)\s*$", re.S)
_NUM_RE = re.compile(r"\$?\d[\d,]*\.?\d*%?")
_ENT_RE = re.compile(r"[A-Za-z][\w.@'-]{2,}")
_STOP = {
    "the", "a", "an", "this", "that", "these", "those", "your", "my", "our",
    "based", "here", "it", "is", "are", "was", "were", "to", "of", "for", "in",
    "on", "and", "or", "with", "you", "i", "there", "no", "not", "has", "have",
}


def is_terminal(action: str) -> bool:
    return "send_msg_to_user" in (action or "")


def send_msg_text(action: str) -> str:
    if not is_terminal(action):
        return ""
    m = _SEND_MSG_RE.search(action.strip())
    return m.group(2) if m else ""


def salient_tokens(text: str) -> Tuple[set, set]:
    """Numbers (comma, $ and trailing period removed) and ids / emails / proper nouns."""
    nums = set()
    for tok in _NUM_RE.findall(text or ""):
        t = tok.strip("$,").strip(".").replace(",", "").lower()
        if t:
            nums.add(t)
    ents = set()
    for tok in _ENT_RE.findall(text or ""):
        low = tok.lower().strip(".,'")
        if low and low not in _STOP and (tok[0].isupper() or "@" in tok or any(c.isdigit() for c in tok)):
            ents.add(low)
    return nums, ents


def _num_rel(a: str, b: str) -> bool:
    return a == b or bool(a and b and (a in b or b in a))


def answer_f1(pred: str, gold: str) -> float:
    """F1 over the salient tokens of the gold answer.

    Recall counts gold tokens found in the prediction; precision counts the
    prediction's own salient tokens that are gold-relevant, so listing every
    number on the page scores low. Without salient gold tokens (e.g. yes/no)
    the score is gold-string containment.
    """
    pred_l = (pred or "").lower()
    g_nums, g_ents = salient_tokens(gold)
    if not g_nums and not g_ents:
        return 1.0 if (gold or "").strip().lower() in pred_l else 0.0
    pred_nc = pred_l.replace(",", "")
    hits = sum(1 for s in g_nums if s in pred_nc) + sum(1 for s in g_ents if s in pred_l)
    recall = hits / (len(g_nums) + len(g_ents))
    p_nums, p_ents = salient_tokens(pred)
    n_pred = len(p_nums | p_ents)
    if not n_pred:
        return recall
    rel = sum(1 for t in p_nums if any(_num_rel(t, g) for g in g_nums))
    rel += sum(1 for t in p_ents if t in g_ents)
    precision = rel / n_pred
    if recall + precision == 0.0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def step_match(predicted: str, expected: str) -> Tuple[bool, float]:
    """(matched, answer F1). A terminal step also matches on a grounded answer."""
    if not predicted:
        return False, 0.0
    if is_terminal(expected):
        f1 = answer_f1(send_msg_text(predicted), send_msg_text(expected))
        ok = action_matches(predicted, expected) or f1 >= ANSWER_THRESH
        return ok, (f1 if ok else 0.0)
    return action_matches(predicted, expected), 0.0


def node_depth(extra_info: Dict[str, Any]) -> int:
    """Depth of the node in its parse tree (length of its root-to-node path)."""
    path = extra_info.get("node_path")
    if path is not None and len(path) > 0:
        return len(path)
    try:
        return max(1, int(extra_info.get("level") or 1))
    except (TypeError, ValueError):
        return 1


def node_reward(matched: int, expected: List[str], depth: int, answer_match: float = 0.0) -> float:
    horizon = len(expected)
    if horizon == 0:
        return 0.0
    prefix = matched / horizon
    complete = float(matched == horizon)
    factor = 1.0 + GAMMA * depth * float(horizon >= MIN_NODE_LEN)
    if is_terminal(expected[-1]):
        return (1.0 - ALPHA - DELTA) * prefix + ALPHA * factor * complete + DELTA * answer_match
    return (1.0 - ALPHA) * prefix + ALPHA * factor * complete
