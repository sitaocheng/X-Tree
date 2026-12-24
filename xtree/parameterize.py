"""P3 - Post-merge parameterizer.

Once the miner has accepted a sequence of canonical tokens as a skill,
this module turns that literal sequence into a *parameterized* skill by
diffing the episode-specific ``slots`` across every occurrence of the skill
in the corpus:

  * a slot whose value is (nearly) constant across occurrences  -> a constant,
  * a slot whose value varies                                   -> a parameter.

This recovers typed skill arguments deterministically. stdlib-only.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .miner import MineResult, Symbol
from .canonicalize import CanonToken, CanonTrajectory

_SLUG_RE = re.compile(r"[^a-z0-9]+")
# slots the parameterizer is allowed to promote / freeze, in priority order.
_SLOT_KINDS = ("text", "option", "key", "label")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class SkillParameter:
    name: str                       # e.g. "query", "username", "text_0"
    slot: str                       # one of _SLOT_KINDS
    step_index: int                 # which primitive step this slot belongs to
    py_type: str = "str"
    examples: List[str] = field(default_factory=list)


@dataclass
class SkillStep:
    """One primitive step of a parameterized skill."""
    verb: str
    role: str
    label: str = ""                 # representative (modal) label slug
    const: Dict[str, Any] = field(default_factory=dict)   # frozen slot values
    params: Dict[str, str] = field(default_factory=dict)  # slot -> parameter name


@dataclass
class ParameterizedSkill:
    skill_id: str                   # mirrors the miner Symbol id, e.g. "S12"
    name: str                       # auto, snake_case, stable
    steps: List[SkillStep]
    parameters: List[SkillParameter]
    primitive_keys: List[str]
    level: int
    occurrences: int                # # contiguous occurrences found in corpus
    succ_rate: float
    families: List[str]
    purpose: str = ""               # filled later by purpose.py
    per_family_succ: Dict[str, float] = field(default_factory=dict)  # per-family success rate
    per_family_solo: Dict[str, float] = field(default_factory=dict)  # fraction of full-traj occurrences

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.parameters]


# ---------------------------------------------------------------------------
# Occurrence search
# ---------------------------------------------------------------------------
def find_occurrences(
    primitive_keys: List[str], canon_trajs: List[CanonTrajectory]
) -> List[List[CanonToken]]:
    """All contiguous occurrences of ``primitive_keys`` in the raw corpus,
    returned as lists of the concrete CanonTokens (so we keep their slots)."""
    L = len(primitive_keys)
    out: List[List[CanonToken]] = []
    for ct in canon_trajs:
        keys = ct.keys
        for i in range(0, len(keys) - L + 1):
            if keys[i : i + L] == primitive_keys:
                out.append(ct.tokens[i : i + L])
    return out


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------
def _slug(s: str, max_tokens: int = 4) -> str:
    toks = [t for t in _SLUG_RE.split(str(s).lower()) if t]
    return "_".join(toks[:max_tokens]) or "x"


def _param_name(slot: str, label: str, step_index: int, used: set) -> str:
    """Readable, collision-free parameter name."""
    base = ""
    if label and label != "<other>":
        base = _slug(label, 3)
    if not base:
        base = {"text": "text", "option": "option", "key": "key", "label": "target"}.get(
            slot, slot
        )
    name = base
    n = 0
    while name in used:
        n += 1
        name = f"{base}_{n}"
    used.add(name)
    return name


def _auto_skill_name(steps: List[SkillStep], level: int, idx: int) -> str:
    """Deterministic snake_case name from the verb/role sequence."""
    parts = []
    for st in steps[:4]:
        seg = st.verb
        if st.role and st.role != "element":
            seg += "_" + st.role
        parts.append(seg)
    body = "__".join(parts)
    if len(steps) > 4:
        body += "__etc"
    return f"L{level}_{idx:02d}_{body}"


# ---------------------------------------------------------------------------
# Parameterizer
# ---------------------------------------------------------------------------
class Parameterizer:
    def __init__(self, const_min_fraction: float = 0.8, min_occurrences: int = 4):
        self.const_min_fraction = const_min_fraction
        self.min_occurrences = min_occurrences

    def parameterize(
        self, result: MineResult, only_skills: Optional[List[Symbol]] = None
    ) -> List[ParameterizedSkill]:
        skills = only_skills if only_skills is not None else result.skills
        out: List[ParameterizedSkill] = []
        for idx, sk in enumerate(skills):
            out.append(self._parameterize_one(sk, result.canon_trajs, idx))
        return out

    def _parameterize_one(
        self, sk: Symbol, canon_trajs: List[CanonTrajectory], idx: int
    ) -> ParameterizedSkill:
        occ = find_occurrences(sk.primitive_keys, canon_trajs)
        n_occ = len(occ)
        L = len(sk.primitive_keys)

        # Per-step slot statistics across all occurrences.
        # step_slot_values[step_index][slot_kind] -> Counter of observed values
        step_slot_values: List[Dict[str, Counter]] = [
            {k: Counter() for k in _SLOT_KINDS} for _ in range(L)
        ]
        step_labels: List[Counter] = [Counter() for _ in range(L)]
        for slice_ in occ:
            for j, tok in enumerate(slice_):
                step_labels[j][tok.label] += 1
                for slot_kind in _SLOT_KINDS:
                    if slot_kind in tok.slots and tok.slots[slot_kind] is not None:
                        step_slot_values[j][slot_kind][str(tok.slots[slot_kind])] += 1

        # Decide const vs param per (step, slot).
        steps: List[SkillStep] = []
        parameters: List[SkillParameter] = []
        used_names: set = set()
        confident = n_occ >= self.min_occurrences

        for j in range(L):
            verb, role = _split_key(sk.primitive_keys[j])
            modal_label = step_labels[j].most_common(1)[0][0] if step_labels[j] else ""
            step = SkillStep(verb=verb, role=role, label=modal_label)
            for slot_kind in _SLOT_KINDS:
                values = step_slot_values[j][slot_kind]
                if not values:
                    continue
                total = sum(values.values())
                top_val, top_cnt = values.most_common(1)[0]
                frac = top_cnt / total if total else 0.0

                # Enough occurrences and one dominant value: freeze the slot; otherwise make it a parameter.
                if confident and frac >= self.const_min_fraction:
                    # A constant label becomes the step label, not a const slot.
                    if slot_kind != "label":
                        step.const[slot_kind] = top_val
                    else:
                        step.label = _slug(top_val, 3)
                else:
                    # varies (or too few occurrences to be sure) -> parameter
                    pname = _param_name(slot_kind, _slug(modal_label, 3), j, used_names)
                    step.params[slot_kind] = pname
                    parameters.append(
                        SkillParameter(
                            name=pname,
                            slot=slot_kind,
                            step_index=j,
                            py_type="str",
                            examples=[v for v, _ in values.most_common(3)],
                        )
                    )
            steps.append(step)

        name = _auto_skill_name(steps, sk.level, idx)
        return ParameterizedSkill(
            skill_id=sk.id,
            name=name,
            steps=steps,
            parameters=parameters,
            primitive_keys=list(sk.primitive_keys),
            level=sk.level,
            occurrences=n_occ,
            succ_rate=sk.succ_rate,
            families=sorted(sk.families),
            per_family_succ=dict(getattr(sk, "per_family_succ", {}) or {}),
            per_family_solo=dict(getattr(sk, "per_family_solo", {}) or {}),
        )


def _split_key(key: str) -> Tuple[str, str]:
    """Parse a canonical key 'verb<role>' into (verb, role)."""
    if "<" not in key:
        return key, "element"
    verb, rest = key.split("<", 1)
    rest = rest.rstrip(">")
    role = rest.split(":", 1)[0] if ":" in rest else rest
    return verb, role or "element"
