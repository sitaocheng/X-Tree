"""Skill library: the mined X-Tree nodes with JSON (de)serialization. stdlib-only."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .parameterize import (
    ParameterizedSkill,
    SkillParameter,
    SkillStep,
)


def skill_to_dict(ps: ParameterizedSkill, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d = {
        "skill_id": ps.skill_id,
        "name": ps.name,
        "purpose": ps.purpose,
        "level": ps.level,
        "primitive_keys": list(ps.primitive_keys),
        "occurrences": ps.occurrences,
        "succ_rate": ps.succ_rate,
        "per_family_succ": dict(getattr(ps, "per_family_succ", {}) or {}),
        "per_family_solo": dict(getattr(ps, "per_family_solo", {}) or {}),
        "families": list(ps.families),
        "steps": [
            {
                "verb": s.verb,
                "role": s.role,
                "label": s.label,
                "const": s.const,
                "params": s.params,
            }
            for s in ps.steps
        ],
        "parameters": [
            {
                "name": p.name,
                "slot": p.slot,
                "step_index": p.step_index,
                "py_type": p.py_type,
                "examples": p.examples,
            }
            for p in ps.parameters
        ],
    }
    if extra:
        d.update(extra)
    return d


def skill_from_dict(d: Dict[str, Any]) -> ParameterizedSkill:
    ps = ParameterizedSkill(
        skill_id=d["skill_id"],
        name=d["name"],
        steps=[
            SkillStep(
                verb=s["verb"],
                role=s.get("role", "element"),
                label=s.get("label", ""),
                const=s.get("const", {}) or {},
                params=s.get("params", {}) or {},
            )
            for s in d.get("steps", [])
        ],
        parameters=[
            SkillParameter(
                name=p["name"],
                slot=p["slot"],
                step_index=p["step_index"],
                py_type=p.get("py_type", "str"),
                examples=p.get("examples", []) or [],
            )
            for p in d.get("parameters", [])
        ],
        primitive_keys=list(d.get("primitive_keys", [])),
        level=d.get("level", 1),
        occurrences=d.get("occurrences", 0),
        succ_rate=d.get("succ_rate", 0.0),
        families=list(d.get("families", [])),
        purpose=d.get("purpose", ""),
        per_family_succ=dict(d.get("per_family_succ", {}) or {}),
        per_family_solo=dict(d.get("per_family_solo", {}) or {}),
    )
    return ps


# ---------------------------------------------------------------------------
# Library entry: a skill + library-level bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class SkillEntry:
    skill: ParameterizedSkill
    source: str = "bpe"            # every mined node
    verified: bool = False         # kept for the JSON format of the shipped trees
    verify_note: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return skill_to_dict(
            self.skill,
            extra={
                "source": self.source,
                "verified": self.verified,
                "verify_note": self.verify_note,
                "extra": self.extra,
            },
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillEntry":
        return cls(
            skill=skill_from_dict(d),
            source=d.get("source", "bpe"),
            verified=bool(d.get("verified", False)),
            verify_note=d.get("verify_note", ""),
            extra=d.get("extra", {}) or {},
        )


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
class SkillLibrary:
    def __init__(self, method: str = "xtree", meta: Optional[Dict[str, Any]] = None):
        self.method = method
        self.meta: Dict[str, Any] = meta or {}
        self.entries: List[SkillEntry] = []

    # -- construction ------------------------------------------------------
    def add(self, skill: ParameterizedSkill, source: str = "bpe", verified: bool = False) -> None:
        self.entries.append(SkillEntry(skill=skill, source=source, verified=verified))

    @classmethod
    def from_skills(
        cls, skills: List[ParameterizedSkill], method: str, source: str, meta=None
    ) -> "SkillLibrary":
        lib = cls(method=method, meta=meta or {})
        for sk in skills:
            lib.add(sk, source=source)
        return lib

    def __len__(self) -> int:
        return len(self.entries)

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "method": self.method,
            "meta": self.meta,
            "n_skills": len(self.entries),
            "skills": [e.to_dict() for e in self.entries],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "SkillLibrary":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        lib = cls(method=payload.get("method", "unknown"), meta=payload.get("meta", {}))
        lib.entries = [SkillEntry.from_dict(d) for d in payload.get("skills", [])]
        return lib

    # -- summary -----------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        levels: Dict[int, int] = {}
        for e in self.entries:
            levels[e.skill.level] = levels.get(e.skill.level, 0) + 1
        return {
            "method": self.method,
            "n_skills": len(self.entries),
            "by_level": dict(sorted(levels.items())),
            "n_verified": sum(1 for e in self.entries if e.verified),
            "mean_n_steps": round(
                sum(e.skill.n_steps for e in self.entries) / max(1, len(self.entries)), 2
            ),
            "mean_succ_rate": round(
                sum(e.skill.succ_rate for e in self.entries) / max(1, len(self.entries)), 3
            ),
        }
