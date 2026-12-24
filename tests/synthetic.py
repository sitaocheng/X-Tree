"""Synthetic web-form trajectories for offline testing.

These let the whole mining pipeline (canonicalize -> X-Score merging -> parameterize ->
purpose -> library) be exercised with NO browser, NO GPU, NO network. The
generator deliberately plants recurring sub-routines (a login routine, a
search routine, a checkbox routine) so the miner has real structure to find.
"""

from __future__ import annotations

import random
from typing import List

from xtree.trajectory import Action, Step, Trajectory


def _t(tag, **kw):
    d = {"tag": tag, "text": "", "near_label": "", "input_type": "", "classes": "",
         "id": "", "value": ""}
    d.update(kw)
    return d


def _step(action: Action, thought: str = "") -> Step:
    return Step(obs_summary={"state_key": "synthetic"}, action=action, thought=thought)


# recurring sub-routine: fill username + password, then submit
def _login_steps(user: str, pw: str) -> List[Step]:
    return [
        _step(Action("type", _t("input", input_type="text", near_label="Username"),
                     {"text": user}), "enter the username"),
        _step(Action("type", _t("input", input_type="password", near_label="Password"),
                     {"text": pw}), "enter the password"),
        _step(Action("click", _t("button", text="Login"), {}), "submit the login form"),
    ]


# recurring sub-routine: type a query then press Enter
def _search_steps(query: str) -> List[Step]:
    return [
        _step(Action("type", _t("input", input_type="text", near_label="Search"),
                     {"text": query}), "type the search query"),
        _step(Action("key", {}, {"key": "Enter"}), "press enter to search"),
    ]


# recurring sub-routine: tick two checkboxes, then click Submit
def _checkbox_steps(a: str, b: str) -> List[Step]:
    return [
        _step(Action("click", _t("input", input_type="checkbox", near_label=a), {}),
              f"tick {a}"),
        _step(Action("click", _t("input", input_type="checkbox", near_label=b), {}),
              f"tick {b}"),
        _step(Action("click", _t("button", text="Submit"), {}), "submit"),
    ]


_USERS = ["alice", "bob", "carol", "dave", "erin", "frank"]
_PWS = ["pw123", "hunter2", "qwerty", "letmein", "secret9"]
_QUERIES = ["red shoes", "blue kayak", "cheap flights", "best laptop", "coffee mug"]
_CB = ["Apple", "Banana", "Cherry", "Date", "Elderberry", "Fig"]


def make_synthetic_corpus(n: int = 180, seed: int = 0) -> List[Trajectory]:
    """A mixed corpus across 4 task families; ~80% successful.

    Families:
      synthetic/login-v1      -> login routine                       (3 steps)
      synthetic/portal-v1     -> login routine THEN search routine    (5 steps)
        ^ this one forces a *level-2* skill (search-after-login compose)
      synthetic/search-v1     -> search routine                      (2 steps)
      synthetic/checkboxes-v1 -> checkbox routine                    (3 steps)
    """
    rng = random.Random(seed)
    trajs: List[Trajectory] = []
    for i in range(n):
        fam = rng.choice(
            ["synthetic/login-v1", "synthetic/portal-v1",
             "synthetic/search-v1", "synthetic/checkboxes-v1"]
        )
        success = rng.random() < 0.82
        if fam == "synthetic/login-v1":
            u, p = rng.choice(_USERS), rng.choice(_PWS)
            steps = _login_steps(u, p)
            utt = f"Log in as {u}."
        elif fam == "synthetic/portal-v1":
            u, p = rng.choice(_USERS), rng.choice(_PWS)
            q = rng.choice(_QUERIES)
            steps = _login_steps(u, p) + _search_steps(q)
            utt = f"Log in as {u} and search for {q}."
        elif fam == "synthetic/search-v1":
            q = rng.choice(_QUERIES)
            steps = _search_steps(q)
            utt = f"Search for {q}."
        else:
            a, b = rng.sample(_CB, 2)
            steps = _checkbox_steps(a, b)
            utt = f"Select {a} and {b}, then submit."
        # inject a little noise: a failed episode sometimes has a stray click
        if not success and rng.random() < 0.5:
            steps = steps[:-1] + [
                _step(Action("click", _t("a", text="Cancel"), {}), "mis-click")
            ] + steps[-1:]
        trajs.append(
            Trajectory(
                task_id=f"{fam}::ep{i}",
                task_family=fam,
                utterance=utt,
                steps=steps,
                success=success,
                reward=1.0 if success else -1.0,
                env_name="synthetic",
                metadata={"synthetic": True},
            )
        )
    return trajs
