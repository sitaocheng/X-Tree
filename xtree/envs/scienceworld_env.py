"""ScienceWorld environment wrapper -> normalized observations / actions.

This is the only module that imports scienceworld / py4j. Everything downstream
(canonicalizer, miner, node data, eval) consumes the Action / Step / Trajectory schema.

Tested against scienceworld 1.2.x. Key API facts baked in here:
  - ctor uses camelCase kwargs (``envStepLimit``); methods are snake_case.
  - ``load(taskName, variationIdx, simplificationStr, generateGoldPath=bool)``.
  - ``reset() -> (obs, info)``; ``step(cmd) -> (obs, reward, done, info)``.
  - ``info`` keys: inv, look, moves, reward, score, simplificationStr, taskDesc,
    taskName, valid, variationIdx.
  - cumulative score 0-100; a step returns a *delta* reward; ``score < 0`` forces
    ``done`` (irreversible violation, e.g. wrong ``focus on`` -> -100); success =
    score 100; ``done`` may fire at 100 *before* the gold sequence is exhausted.
  - One JVM per ``ScienceWorldEnv`` (~1-1.5 GB). Reuse the env across episodes via
    ``load()``.

Action parsing maps ScienceWorld command strings to a typed ``Action`` by a
23-rule table (plus residual operators the engine requires:
``examine`` = look-at synonym, ``drop`` = put-down synonym, bare-integer
disambiguation responses). Input is lowercased + whitespace-collapsed for
*matching* only; argument substrings keep their original case so
``render_command(parse(c), use_raw=False)`` reproduces ``c`` (whitespace-normalized).

BPE canonical keys are ``verb<tag>`` (tag = class_of(object), object numbers /
containment qualifiers ignored for classification). This lets BPE find scientific
sub-routines like [navigate<kitchen>, take<...>, focus<...>, activate<stove>]
across episodes regardless of the specific substance / instrument instance.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Tuple

from ..trajectory import Action

# ---------------------------------------------------------------------------
# Task inventory (30 families) and paper task-ids (topic.task -> task_name)
# Verified via scienceworld.constants.TASKS on 1.2.3.
# ---------------------------------------------------------------------------
TASK_IDS: Dict[str, str] = {
    "boil": "1-1",
    "melt": "1-2",
    "freeze": "1-3",
    "change-the-state-of-matter-of": "1-4",
    "use-thermometer": "2-1",
    "measure-melting-point-known-substance": "2-2",
    "measure-melting-point-unknown-substance": "2-3",
    "power-component": "3-1",
    "power-component-renewable-vs-nonrenewable-energy": "3-2",
    "test-conductivity": "3-3",
    "test-conductivity-of-unknown-substances": "3-4",
    "find-living-thing": "4-1",
    "find-non-living-thing": "4-2",
    "find-plant": "4-3",
    "find-animal": "4-4",
    "grow-plant": "5-1",
    "grow-fruit": "5-2",
    "chemistry-mix": "6-1",
    "chemistry-mix-paint-secondary-color": "6-2",
    "chemistry-mix-paint-tertiary-color": "6-3",
    "lifespan-longest-lived": "7-1",
    "lifespan-shortest-lived": "7-2",
    "lifespan-longest-lived-then-shortest-lived": "7-3",
    "identify-life-stages-1": "8-1",
    "identify-life-stages-2": "8-2",
    "inclined-plane-determine-angle": "9-1",
    "inclined-plane-friction-named-surfaces": "9-2",
    "inclined-plane-friction-unnamed-surfaces": "9-3",
    "mendelian-genetics-known-plant": "10-1",
    "mendelian-genetics-unknown-plant": "10-2",
}

# The 10 room names ScienceWorld exposes (closed set; navigate targets).
LOCATIONS: List[str] = [
    "kitchen", "bathroom", "workshop", "art studio", "greenhouse",
    "outside", "bedroom", "living room", "foundry", "hallway",
]

# Families that require electrical actions -> must NOT pass ``noElectricalAction``.
ELECTRICAL_TASKS = {
    "power-component",
    "power-component-renewable-vs-nonrenewable-energy",
    "test-conductivity",
    "test-conductivity-of-unknown-substances",
}

# Individual "easy" simplification tokens (SwiftSage / ETO literature standard).
_EASY_TOKENS = ["teleportAction", "openDoors", "selfWateringFlowerPots", "noElectricalAction"]


def simplifications_for(task_name: str, base: str = "easy") -> str:
    """Return the comma-separated simplificationStr for ``task_name``.

    ``base="easy"`` = teleportAction + openDoors + selfWateringFlowerPots +
    noElectricalAction, but ``noElectricalAction`` is dropped for the 4 electrical
    families (the engine rejects it). ``base="none"``/``""`` -> no simplifications.
    Any value already containing a comma is treated as a raw simplification string
    and returned verbatim.
    """
    if base is None:
        base = "easy"
    if "," in base:
        return base
    if base in ("", "none"):
        return ""
    if base != "easy":
        # Unknown base keyword: pass through and let the engine validate.
        return base
    tokens = list(_EASY_TOKENS)
    if task_name in ELECTRICAL_TASKS:
        tokens = [t for t in tokens if t != "noElectricalAction"]
    return ",".join(tokens)


# ---------------------------------------------------------------------------
# class_of(obj) — ordered keyword lexicon (~15 classes).
# Only used to derive the canonical tag; never affects round-trip (render uses
# the preserved argument text). Containment qualifiers are stripped first.
# ---------------------------------------------------------------------------
_QUALIFIER_RE = re.compile(r"\s+(?:containing|in|on)\s+")

# Ordered (class, keywords). First substring hit on the stripped head wins.
# Container is checked before plant so "flower pot" -> container, not plant.
_LEXICON: List[Tuple[str, Tuple[str, ...]]] = [
    ("door", ("door",)),
    ("instrument", ("thermometer", "stopwatch", "ruler", "clock", "timer")),
    ("paint", ("paint",)),
    ("container", (
        "flower pot", "seed jar", "jug", "cup", "bowl", "beaker", "jar",
        "glass", "drawer", "cupboard", "counter", "box", "bath", "pot",
        "ceramic", "wood cup", "tin cup", "container",
    )),
    ("device", (
        "hot plate", "stove", "freezer", "fridge", "oven", "sink", "lighter",
        "blast furnace", "furnace", "heater", "solar panel", "wind generator",
        "generator", "battery", "switch", "wire", "light bulb", "bulb", "led",
        "chamber", "cooler", "anode", "cathode", "terminal",
    )),
    ("plant", (
        "seed", "sapling", "seedling", "plant", "flower", "tree", "fruit",
        "apple", "avocado", "banana", "cherry", "lemon", "orange", "peach",
        "pear", "pea", "grass", "bud", "bean", "leaf",
    )),
    ("animal", (
        "bear", "mouse", "turtle", "butterfly", "caterpillar", "bird", "cat",
        "dog", "fish", "frog", "bee", "beetle", "ant", "wolf", "bat", "moth",
        "crocodile", "dove", "hamster", "parrot", "rabbit", "chipmunk",
        "dragonfly", "elephant", "giraffe", "lion", "snail", "egg", "pupa",
        "chrysalis", "larva", "animal", "adult", "baby", "juvenile",
    )),
    ("substance", (
        "water", "ice", "steam", "milk", "lead", "copper", "tin", "iron",
        "aluminum", "aluminium", "mercury", "gallium", "caesium", "cesium",
        "sodium", "chloride", "salt", "sugar", "soap", "rubber", "wood",
        "paper", "chocolate", "oil", "marble", "brick", "plastic", "sand",
        "tungsten", "gold", "silver", "zinc", "gasoline", "substance", "air",
        "chalk", "styrofoam", "cloth", "cotton", "foil",
    )),
    ("location", tuple(LOCATIONS)),
]


def _strip_qualifier(text: str) -> str:
    """'cup containing water' -> 'cup'; 'thermometer in inventory' -> 'thermometer'."""
    m = _QUALIFIER_RE.search(text)
    return text[: m.start()] if m else text


def class_of(obj: str) -> str:
    """Map an object phrase to a small closed set of classes.

    Numbers and containment qualifiers are ignored for classification; the
    remaining head noun is matched against an ordered keyword lexicon. Falls back
    to the literal head noun when nothing matches.
    """
    head = _strip_qualifier(obj.strip().lower())
    head = re.sub(r"\s+\d+$", "", head).strip()
    if not head:
        return "thing"
    for cls, keywords in _LEXICON:
        for kw in keywords:
            if kw in head:
                return cls
    return head


# ---------------------------------------------------------------------------
# Command string <-> Action (23-rule table)
# ---------------------------------------------------------------------------
_INSTRUMENTS = ("thermometer", "stopwatch", "ruler")


def _norm(cmd: str) -> str:
    """Whitespace-collapse (case preserved)."""
    return " ".join(cmd.split())


def _split_last(low: str, orig: str, connectives: Tuple[str, ...]):
    """Split ``orig`` at the LAST occurrence of any connective in ``low``.

    ``low`` is the lowercased twin of ``orig`` (identical length/positions), so we
    match on ``low`` and slice ``orig`` to preserve original case. Returns
    (left, right, connective_token) or None.
    """
    best_idx = -1
    best_conn = ""
    for conn in connectives:
        idx = low.rfind(conn)
        if idx > best_idx:
            best_idx = idx
            best_conn = conn
    if best_idx < 0:
        return None
    left = orig[:best_idx]
    right = orig[best_idx + len(best_conn):]
    # bare connective word (strip surrounding spaces)
    return left.strip(), right.strip(), best_conn.strip()


def parse_command(cmd: str) -> Action:
    """Parse a ScienceWorld command string into a typed ``Action``.

    ``action.raw = {"action_str": <original cmd>}`` for verbatim replay/render.
    Argument substrings keep original case; classification lowercases internally.
    """
    orig = _norm(cmd)
    low = orig.lower()
    raw = {"action_str": orig}

    def A(action_type, tag=None, **args):
        target = {"tag": tag} if tag is not None else {}
        return Action(action_type=action_type, target=target, args=args, raw=raw)

    # -- bare-integer disambiguation response (e.g. "0") --------------------
    if low.isdigit():
        return A("disambiguate", "choice", text=orig, choice=int(orig))

    # -- exact, no-argument commands ---------------------------------------
    if low == "look around":
        return A("observe", "room")
    if low == "inventory":
        return A("observe", "inventory")
    if low in ("task", "reset task"):
        return A("observe", "task", surface=low)
    if low == "wait":
        return A("wait", "long", duration=10)
    if low == "wait1":
        return A("wait", "short", duration=1)

    # -- rule 1: focus on X -------------------------------------------------
    if low.startswith("focus on "):
        x = orig[len("focus on "):]
        return A("focus", class_of(x), text=x)

    # -- rule 2: go to X / teleport to X -----------------------------------
    if low.startswith("go to "):
        x = orig[len("go to "):]
        tag = x.strip().lower() if x.strip().lower() in LOCATIONS else class_of(x)
        return A("navigate", tag, text=x, teleport=False)
    if low.startswith("teleport to "):
        x = orig[len("teleport to "):]
        tag = x.strip().lower() if x.strip().lower() in LOCATIONS else class_of(x)
        return A("navigate", tag, text=x, teleport=True)

    # -- rule 3: open X / close X ------------------------------------------
    for verb in ("open", "close"):
        if low.startswith(verb + " "):
            x = orig[len(verb) + 1:]
            return A(verb, class_of(x), text=x)

    # -- rule 4: pick up X -------------------------------------------------
    if low.startswith("pick up "):
        x = orig[len("pick up "):]
        return A("take", class_of(x), text=x)

    # -- rule 5: put down X  (+ documented "drop X" synonym) ---------------
    if low.startswith("put down "):
        x = orig[len("put down "):]
        return A("put", "ground", text=x)
    if low.startswith("drop "):
        x = orig[len("drop "):]
        return A("put", "ground", text=x, surface="drop")

    # -- rule 6: move X to Y -----------------------------------------------
    if low.startswith("move "):
        body_low, body_orig = low[len("move "):], orig[len("move "):]
        sp = _split_last(body_low, body_orig, (" to ",))
        if sp:
            x, y, _ = sp
            return A("put", class_of(y), text=x, option=y)

    # -- rule 7: activate X / deactivate X ---------------------------------
    for verb in ("deactivate", "activate"):
        if low.startswith(verb + " "):
            x = orig[len(verb) + 1:]
            return A(verb, class_of(x), text=x)

    # -- rule 8: pour X into/in Y ------------------------------------------
    if low.startswith("pour "):
        body_low, body_orig = low[len("pour "):], orig[len("pour "):]
        sp = _split_last(body_low, body_orig, (" into ", " in "))
        if sp:
            x, y, conn = sp
            return A("pour", class_of(y), text=x, option=y, conn=conn)

    # -- rule 9: dunk X into/in Y ------------------------------------------
    if low.startswith("dunk "):
        body_low, body_orig = low[len("dunk "):], orig[len("dunk "):]
        sp = _split_last(body_low, body_orig, (" into ", " in "))
        if sp:
            x, y, conn = sp
            return A("dunk", class_of(y), text=x, option=y, conn=conn)

    # -- rule 10: mix X ----------------------------------------------------
    if low.startswith("mix "):
        x = orig[len("mix "):]
        return A("mix", class_of(x), text=x)

    # -- rules 13/14: look at X / look in X --------------------------------
    if low.startswith("look at "):
        x = orig[len("look at "):]
        return A("observe", class_of(x), text=x)
    if low.startswith("look in "):
        x = orig[len("look in "):]
        return A("observe", class_of(x), text=x, in_=True)

    # -- documented synonym: examine X  (= look at) ------------------------
    if low.startswith("examine "):
        x = orig[len("examine "):]
        return A("observe", class_of(x), text=x, surface="examine")

    # -- rule 17: read X ---------------------------------------------------
    if low.startswith("read "):
        x = orig[len("read "):]
        return A("read", class_of(x), text=x)

    # -- rules 18/19: use X on Y (measure|use) / use X ---------------------
    if low.startswith("use "):
        body_low, body_orig = low[len("use "):], orig[len("use "):]
        sp = _split_last(body_low, body_orig, (" on ",))
        if sp:
            x, y, _ = sp
            head = _strip_qualifier(x.lower())
            atype = "measure" if any(i in head for i in _INSTRUMENTS) else "use"
            return A(atype, class_of(y), text=x, option=y)
        return A("use", class_of(body_orig), text=body_orig)

    # -- rule 20: connect X to Y -------------------------------------------
    if low.startswith("connect "):
        body_low, body_orig = low[len("connect "):], orig[len("connect "):]
        sp = _split_last(body_low, body_orig, (" to ",))
        if sp:
            x, y, _ = sp
            return A("connect", class_of(y), text=x, option=y)

    # -- rule 21: disconnect X ---------------------------------------------
    if low.startswith("disconnect "):
        x = orig[len("disconnect "):]
        return A("disconnect", class_of(x), text=x)

    # -- rule 22: eat X / flush X ------------------------------------------
    for verb in ("eat", "flush"):
        if low.startswith(verb + " "):
            x = orig[len(verb) + 1:]
            return A(verb, class_of(x), text=x)

    # -- rule 23: fallback (first word = verb, rest = target) --------------
    parts = orig.split(None, 1)
    rest = parts[1] if len(parts) > 1 else ""
    return A(parts[0] if parts else "", rest if rest else None, text=rest,
             fallback=True)


def render_command(action: Action, use_raw: bool = True) -> str:
    """Inverse of ``parse_command``.

    ``use_raw`` (default) returns ``action.raw["action_str"]`` verbatim when
    present. Otherwise reconstructs the command from the typed representation.
    """
    if use_raw:
        rawstr = (action.raw or {}).get("action_str")
        if rawstr:
            return rawstr

    a = action.action_type
    args = action.args or {}
    tag = (action.target or {}).get("tag")
    text = args.get("text", "")
    option = args.get("option")

    if a == "disambiguate":
        return str(args.get("choice", text))
    if a == "wait":
        return "wait1" if args.get("duration") == 1 else "wait"
    if a == "observe":
        if tag == "room":
            return "look around"
        if tag == "inventory":
            return "inventory"
        if tag == "task":
            return args.get("surface", "task")
        if args.get("surface") == "examine":
            return f"examine {text}"
        if args.get("in_"):
            return f"look in {text}"
        return f"look at {text}"
    if a == "focus":
        return f"focus on {text}"
    if a == "navigate":
        return f"{'teleport to' if args.get('teleport') else 'go to'} {text}"
    if a in ("open", "close", "activate", "deactivate", "mix", "read",
             "disconnect", "eat", "flush"):
        return f"{a} {text}"
    if a == "take":
        return f"pick up {text}"
    if a == "put":
        if option is not None:
            return f"move {text} to {option}"
        if args.get("surface") == "drop":
            return f"drop {text}"
        return f"put down {text}"
    if a in ("pour", "dunk"):
        conn = args.get("conn", "into")
        return f"{a} {text} {conn} {option}"
    if a in ("use", "measure"):
        if option is not None:
            return f"use {text} on {option}"
        return f"use {text}"
    if a == "connect":
        return f"connect {text} to {option}"
    # fallback render
    return f"{a} {text}".strip()


# ---------------------------------------------------------------------------
# SciWorldEnv — persistent normalized wrapper
# ---------------------------------------------------------------------------
class SciWorldEnv:
    """Thin, normalized wrapper over a persistent upstream ScienceWorldEnv.

    One JVM is created on first use and reused across episodes via ``load()``. Set ``_JAVA_OPTIONS=-Xmx1g`` in the process env before constructing
    (callers/scripts do this).

    Usage
    -----
        env = SciWorldEnv(env_step_limit=200)
        obs = env.reset("boil", 0, simplifications="easy")
        obs, reward, done = env.step("go to kitchen")
        env.close()
    """

    def __init__(self, env_step_limit: int = 200):
        self.env_step_limit = int(env_step_limit)
        self._env = None
        self._info: Dict[str, Any] = {}
        self._obs_text: str = ""
        self._task_name: str = ""
        self._variation: int = 0
        self._simplifications: str = ""
        self._score: int = 0
        self._done: bool = False

    # -- lazy upstream construction ----------------------------------------
    def _ensure_env(self):
        if self._env is not None:
            return
        os.environ.setdefault("_JAVA_OPTIONS", "-Xmx1g")
        try:
            from scienceworld import ScienceWorldEnv
        except ImportError as e:
            raise ImportError(
                "scienceworld not installed. Run: pip install scienceworld==1.2.3 py4j"
            ) from e
        self._env = ScienceWorldEnv("", envStepLimit=self.env_step_limit)

    # -- episode lifecycle -------------------------------------------------
    def reset(self, task_name: str, variation: int, simplifications: str = "easy",
              generate_gold: bool = False) -> Dict[str, Any]:
        """Load ``(task_name, variation)`` and reset. Returns the obs dict."""
        self._ensure_env()
        self._task_name = task_name
        self._variation = int(variation)
        self._simplifications = simplifications_for(task_name, base=simplifications)
        self._env.load(task_name, int(variation), self._simplifications,
                       generateGoldPath=generate_gold)
        obs, info = self._env.reset()
        self._obs_text = obs or ""
        self._info = info or {}
        self._score = int(self._info.get("score", 0) or 0)
        self._done = False
        return self._obs()

    def step(self, cmd: str) -> Tuple[Dict[str, Any], float, bool]:
        """Execute ``cmd``. Returns (obs, reward_delta, done).

        ``score < 0`` (irreversible violation) forces done.
        """
        obs, reward, done, info = self._env.step(cmd)
        self._obs_text = obs or ""
        self._info = info or {}
        self._score = int(self._info.get("score", 0) or 0)
        self._done = bool(done) or (self._score < 0)
        return self._obs(), float(reward), self._done

    def _obs(self) -> Dict[str, Any]:
        """Normalized observation dict.

        Downstream summarizers truncate ``observation`` to 600ch and pick keys.
        """
        info = self._info
        return {
            "observation": self._obs_text,
            "look": info.get("look", "") or "",
            "inventory": info.get("inv", "") or "",
            "task_desc": info.get("taskDesc", "") or "",
            "task_name": info.get("taskName", self._task_name) or self._task_name,
            "score": int(info.get("score", self._score) or 0),
            "moves": info.get("moves", 0) or 0,
            "valid": info.get("valid", []) or [],
            "variation": info.get("variationIdx", self._variation),
            "simplifications": info.get("simplificationStr", self._simplifications) or "",
            "done": self._done,
        }

    # -- introspection -----------------------------------------------------
    def task_names(self) -> List[str]:
        """All 30 task family names."""
        self._ensure_env()
        return list(self._env.get_task_names())

    def variation_splits(self, task_name: str) -> Dict[str, List[int]]:
        """Official train/dev/test variation folds for ``task_name``.

        Loads the task (variation 0) to populate the folds, so this mutates env
        state (safe: the env is reused, callers reset before the next episode).
        """
        self._ensure_env()
        self._env.load(task_name, 0, simplifications_for(task_name), generateGoldPath=False)
        return {
            "train": list(self._env.get_variations_train()),
            "dev": list(self._env.get_variations_dev()),
            "test": list(self._env.get_variations_test()),
        }

    @property
    def task_name(self) -> str:
        return self._task_name

    @property
    def score(self) -> int:
        return self._score

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
