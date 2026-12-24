"""WebShop action codec: parse WebShop action strings into Action.

WebShop (princeton-nlp/WebShop) text-mode actions are exactly two verbs:

    search[<free-text query>]
    click[<element>]   element ∈ {ASIN, option value, Buy Now, Back to Search,
                                  Next >, < Prev, Description, Features,
                                  Reviews, Attributes}

Parse table (canonical key = f"{action_type}<{target['tag']}>"):

    search[gold shirt]     -> search<query>        args.text   = "gold shirt"
    click[b09k3nqxls]      -> click<item>          args.text   = "b09k3nqxls"
    click[black]           -> click<option>        args.option = "black"
                              (refine_option_type -> click<option-color> when
                               the goal's option dict resolves the value)
    click[buy now]         -> click<buy>
    click[back to search]  -> click<back>
    click[next >]          -> click<next>
    click[< prev]          -> click<prev>
    click[description]     -> click<desc>
    click[features]        -> click<features>
    click[reviews]         -> click<reviews>
    click[attributes]      -> click<attrs>

All tags pass Canonicalizer._role_of unrewritten ("option" maps to itself; the
rest fall through verbatim). ASIN detection is the 10-char alphanumeric
heuristic; a 10-char alphanumeric option value would misclassify, which has
not been observed in the ETO corpus (option values carry spaces, dots or are
shorter/longer).

The live environment is not wrapped here: rollouts use verl-agent's
`WebshopMultiProcessEnv`. This module is stdlib-only so the miner can import it.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

from ..trajectory import Action

# Fixed page controls, lowercased exact match -> canonical tag.
_BUTTON_TO_TAG = {
    "buy now": "buy",
    "back to search": "back",
    "next >": "next",
    "< prev": "prev",
    "description": "desc",
    "features": "features",
    "reviews": "reviews",
    "attributes": "attrs",
}

_CMD_RE = re.compile(r"^\s*(search|click)\s*\[(.*)\]\s*$", re.IGNORECASE | re.DOTALL)
_ASIN_RE = re.compile(r"^[a-z0-9]{10}$", re.IGNORECASE)


def parse_command(cmd: str) -> Action:
    """One WebShop action string -> normalized Action.

    Unrecognized commands never raise: they return a fallback Action with
    args["fallback"]=True so callers can detect them.
    """
    raw = {"action_str": cmd}
    m = _CMD_RE.match(cmd or "")
    if not m:
        head = (cmd or "").strip().split("[")[0].strip().lower() or "unknown"
        return Action(action_type=head, target={},
                      args={"command": cmd, "fallback": True}, raw=raw)
    verb, arg = m.group(1).lower(), m.group(2).strip()

    if verb == "search":
        return Action(action_type="search", target={"tag": "query"},
                      args={"text": arg}, raw=raw)

    low = arg.lower()
    if low in _BUTTON_TO_TAG:
        return Action(action_type="click", target={"tag": _BUTTON_TO_TAG[low]},
                      args={}, raw=raw)
    if _ASIN_RE.match(arg):
        return Action(action_type="click", target={"tag": "item"},
                      args={"text": low}, raw=raw)
    return Action(action_type="click", target={"tag": "option"},
                  args={"option": arg}, raw=raw)


def refine_option_type(action: Action, goal_options: Optional[Dict[str, str]]) -> bool:
    """Rewrite click<option> -> click<option-{type}> when the goal's option
    dict resolves the clicked value. Returns True when refined.

    goal_options is WebShop's {option_type: option_value} for the task goal
    (e.g. {"color": "black", "size": "x-large"}). Matching is case-insensitive
    exact on the value. Type slug: lowercase, whitespace -> '-'.
    """
    if not goal_options or action.action_type != "click":
        return False
    if action.target.get("tag") != "option":
        return False
    value = str(action.args.get("option", "")).strip().lower()
    if not value:
        return False
    for opt_type, opt_value in goal_options.items():
        if str(opt_value).strip().lower() == value:
            slug = "-".join(str(opt_type).strip().lower().split())
            action.target["tag"] = f"option-{slug}"
            return True
    return False
