"""Rule-based action canonicalizer.

Projects every raw action onto a typed ``verb<role>`` token whose counting key is
stable across episodes and pages, and keeps the episode-specific values (element
ids, typed text, object names) in ``slots``. Deterministic, zero model calls.

stdlib-only.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .trajectory import Action, Trajectory

# ---------------------------------------------------------------------------
# Canonical role vocabulary. Deliberately small -- a big role set defeats the
# purpose (merge counts stay near 1). A web DOM is simple enough that
# ~10 roles cover everything.
# ---------------------------------------------------------------------------
ROLE_BUTTON = "button"
ROLE_LINK = "link"
ROLE_TEXT_INPUT = "text_input"
ROLE_CHECKBOX = "checkbox"
ROLE_RADIO = "radio"
ROLE_SELECT = "select"
ROLE_OPTION = "option"
ROLE_TAB = "tab"
ROLE_DIALOG = "dialog"
ROLE_TEXT = "text"
ROLE_ELEMENT = "element"  # fallback

_INPUT_TEXTY = {"text", "email", "password", "search", "tel", "url", "number", ""}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(s: Optional[str], max_tokens: int = 3) -> str:
    if not s:
        return ""
    toks = [t for t in _SLUG_RE.split(str(s).lower()) if t]
    return "_".join(toks[:max_tokens])


# ---------------------------------------------------------------------------
# Canonical token
# ---------------------------------------------------------------------------
@dataclass
class CanonToken:
    """One canonicalized action.

    verb  : normalized action verb ("click", "type", ...).
    role  : canonical element role (small closed vocab above).
    label : slugified element label ("" if unknown).
    slots : episode-specific values to be diffed by the parameterizer:
            {"text": ..., "option": ..., "key": ..., "label": ...}.
    key   : the counting key ``verb<role>`` -- stability of this string is what
            makes merges accumulate.
    """

    verb: str
    role: str
    label: str = ""
    slots: Dict[str, Any] = field(default_factory=dict)
    key: str = ""

    def __repr__(self) -> str:  # compact, used in logs
        return self.key


@dataclass
class CanonTrajectory:
    task_id: str
    task_family: str
    utterance: str
    success: bool
    tokens: List[CanonToken] = field(default_factory=list)

    @property
    def keys(self) -> List[str]:
        return [t.key for t in self.tokens]


# ---------------------------------------------------------------------------
# Canonicalizer
# ---------------------------------------------------------------------------
class Canonicalizer:
    """Maps each action to a ``verb<role>`` token. ``label_max_tokens`` caps the
    element label the parameterizer reads; the label is not part of the key."""

    def __init__(self, label_max_tokens: int = 3):
        self.label_max_tokens = label_max_tokens

    # -- role inference ----------------------------------------------------
    @staticmethod
    def _role_of(target: Dict[str, Any]) -> str:
        """Map a raw DOM element description to a canonical role."""
        tag = str(target.get("tag", "")).lower()
        role_attr = str(target.get("role_attr", "")).lower()
        input_type = str(target.get("input_type", "")).lower()
        classes = " ".join(target.get("classes", []) or []).lower() \
            if isinstance(target.get("classes"), list) else str(target.get("classes", "")).lower()

        # ARIA role wins when it is one we recognize.
        if role_attr in ("button", "tab", "dialog", "link", "checkbox", "radio", "option"):
            return {"link": ROLE_LINK}.get(role_attr, role_attr)

        if tag == "button":
            return ROLE_BUTTON
        if tag == "a":
            return ROLE_LINK
        if tag == "select":
            return ROLE_SELECT
        if tag == "option":
            return ROLE_OPTION
        if tag == "textarea":
            return ROLE_TEXT_INPUT
        if tag == "input":
            if input_type == "checkbox":
                return ROLE_CHECKBOX
            if input_type == "radio":
                return ROLE_RADIO
            if input_type in ("submit", "button"):
                return ROLE_BUTTON
            if input_type in _INPUT_TEXTY:
                return ROLE_TEXT_INPUT
            return ROLE_TEXT_INPUT  # default for unknown input types
        if "tab" in classes:
            return ROLE_TAB
        if "dialog" in classes or tag == "dialog":
            return ROLE_DIALOG
        if tag in ("p", "span", "div", "label", "td", "th", "li"):
            return ROLE_TEXT
        return tag or ROLE_ELEMENT

    @staticmethod
    def _raw_label(target: Dict[str, Any]) -> str:
        """Best human-readable label for the element, before slugging."""
        for k in ("near_label", "aria_label", "text", "placeholder", "value", "id"):
            v = target.get(k)
            if v:
                return str(v)
        return ""

    # -- single action -----------------------------------------------------
    def _token_for(self, action: Action) -> CanonToken:
        verb = action.action_type
        role = self._role_of(action.target or {})
        raw_label = self._raw_label(action.target or {})
        label_slug = _slugify(raw_label, self.label_max_tokens)

        # slots = everything episode-specific the parameterizer might promote.
        slots: Dict[str, Any] = {}
        if "text" in action.args:
            slots["text"] = action.args["text"]
        if "option" in action.args:
            slots["option"] = action.args["option"]
        # `select` emits the chosen option in args["value"]; expose it as the
        # "option" slot so the parameterizer can promote it to a parameter.
        if action.action_type == "select" and "value" in action.args:
            slots["option"] = action.args["value"]
        if "key" in action.args:
            slots["key"] = action.args["key"]
        if raw_label:
            slots["label"] = raw_label  # the label itself can become a parameter

        return CanonToken(verb=verb, role=role, label=label_slug, slots=slots,
                          key=f"{verb}<{role}>")

    # -- transform ---------------------------------------------------------
    def canonicalize(self, traj: Trajectory) -> CanonTrajectory:
        tokens = [self._token_for(s.action) for s in traj.steps]
        return CanonTrajectory(
            task_id=traj.task_id,
            task_family=traj.task_family,
            utterance=traj.utterance,
            success=traj.success,
            tokens=tokens,
        )

    def transform(self, trajectories: List[Trajectory]) -> List[CanonTrajectory]:
        return [self.canonicalize(t) for t in trajectories]

    # -- introspection -----------------------------------------------------
    def vocab(self, canon_trajs: List[CanonTrajectory]) -> Counter:
        """Counter over canonical keys -- useful to inspect alphabet size."""
        c: Counter = Counter()
        for ct in canon_trajs:
            c.update(ct.keys)
        return c
