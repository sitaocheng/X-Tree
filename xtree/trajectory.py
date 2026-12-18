"""Trajectory schema shared by the whole pipeline.

A *Trajectory* is the unit consumed by the canonicalizer and the X-Tree miner.
Environment adapters convert their own logs into this format, so the miner never
touches an environment API.

stdlib-only on purpose.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------
@dataclass
class Action:
    """A single primitive action taken by the agent.

    Attributes
    ----------
    action_type : str
        Normalized verb: one of {"click", "type", "select", "key",
        "navigate", "submit", "scroll", "hover", "clear", "noop"}.
        The canonicalizer treats this as the action *verb*.
    target : dict
        Raw, env-provided description of the element acted on. For a web page this
        carries keys like {"ref", "tag", "text", "classes", "role_attr",
        "input_type", "placeholder", "aria_label", "near_label"}.
        Kept raw here; the canonicalizer is the only thing that interprets it.
    args : dict
        Concrete arguments, e.g. {"text": "hello@world.com"} for a `type`
        action, {"option": "Blue"} for a `select`, {"key": "Enter"} for `key`.
        The parameterizer diffs these across occurrences to find slots.
    raw : dict
        The original env-native action object, for faithful replay. Optional.
    """

    action_type: str
    target: Dict[str, Any] = field(default_factory=dict)
    args: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Action":
        return cls(
            action_type=d["action_type"],
            target=d.get("target", {}) or {},
            args=d.get("args", {}) or {},
            raw=d.get("raw", {}) or {},
        )


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------
@dataclass
class Step:
    """One (observation, thought, action) tuple.

    ``obs_summary`` is a compact, normalized view of the observation -- NOT the
    raw DOM. It must be JSON-serializable. Typical keys:
        {"utterance", "task_family", "state_key", "dom_roles", "step_index"}
    ``thought`` holds the agent's chain-of-thought. It is stored for analysis
    but the miner ignores it.
    """

    obs_summary: Dict[str, Any]
    action: Action
    thought: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obs_summary": self.obs_summary,
            "action": self.action.to_dict(),
            "thought": self.thought,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Step":
        return cls(
            obs_summary=d.get("obs_summary", {}) or {},
            action=Action.from_dict(d["action"]),
            thought=d.get("thought", "") or "",
        )


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    """A full episode.

    Attributes
    ----------
    task_id : str
        Unique id, e.g. "boil/sciworld_17".
    task_family : str
        The task family, e.g. "boil". The miner counts success per family.
    utterance : str
        Natural-language task description shown to the agent.
    steps : List[Step]
    success : bool
        Episode-level success label.
    reward : float
        Final scalar reward.
    env_name : str
    metadata : dict
        Anything else: seeds, agent LM name, wallclock, etc.
    """

    task_id: str
    task_family: str
    utterance: str
    steps: List[Step] = field(default_factory=list)
    success: bool = False
    reward: float = 0.0
    env_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- convenience -------------------------------------------------------
    def __len__(self) -> int:
        return len(self.steps)

    @property
    def action_types(self) -> List[str]:
        return [s.action.action_type for s in self.steps]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_family": self.task_family,
            "utterance": self.utterance,
            "steps": [s.to_dict() for s in self.steps],
            "success": self.success,
            "reward": self.reward,
            "env_name": self.env_name,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Trajectory":
        return cls(
            task_id=d["task_id"],
            task_family=d["task_family"],
            utterance=d.get("utterance", ""),
            steps=[Step.from_dict(s) for s in d.get("steps", [])],
            success=bool(d.get("success", False)),
            reward=float(d.get("reward", 0.0)),
            env_name=d.get("env_name", ""),
            metadata=d.get("metadata", {}) or {},
        )


# ---------------------------------------------------------------------------
# JSONL (de)serialization helpers
# ---------------------------------------------------------------------------
def save_trajectories(trajectories: List[Trajectory], path: str) -> None:
    """Write trajectories to a JSONL file (one trajectory per line)."""
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in trajectories:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def load_trajectories(path: str) -> List[Trajectory]:
    """Read trajectories from a JSONL file."""
    out: List[Trajectory] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(Trajectory.from_dict(json.loads(line)))
    return out
