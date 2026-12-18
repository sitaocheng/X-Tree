"""NL "purpose" string generation for skills.

Each skill gets a one-line natural-language description that makes the tree
human-readable.

The description is a deterministic template over the verbs, roles and parameters
of the skill (no LLM call). Stdlib only.
"""

from __future__ import annotations

from typing import List

from .parameterize import ParameterizedSkill, SkillStep

# verb<role> -> phrase template. {p} = parameter ref, {l} = label.
_STEP_TEMPLATES = {
    ("click", "button"): "click the {l} button",
    ("click", "link"): "click the {l} link",
    ("click", "checkbox"): "tick the {l} checkbox",
    ("click", "input_checkbox"): "tick the {l} checkbox",
    ("click", "radio"): "select the {l} radio option",
    ("click", "tab"): "open the {l} tab",
    ("click", "dialog"): "interact with the dialog",
    ("click", "option"): "pick the {l} option",
    ("select", "input_checkbox"): "select the {l} checkbox",
    ("type", "text_input"): "type {p} into the {l} field",
    ("select", "select"): "choose {p} from the {l} dropdown",
    ("key", "element"): "press the {p} key",
    ("submit", "button"): "submit the form",
}


def _step_phrase(step: SkillStep) -> str:
    tmpl = _STEP_TEMPLATES.get((step.verb, step.role))
    if tmpl is None:
        tmpl = f"{step.verb} the {{l}} {step.role}".replace("_", " ")
    # parameter reference for this step (text > option > key)
    p = ""
    for slot in ("text", "option", "key"):
        if slot in step.params:
            p = "{" + step.params[slot] + "}"
            break
    if not p and "text" in step.const:
        p = repr(step.const["text"])
    elif not p and "option" in step.const:
        p = repr(step.const["option"])
    elif not p and "key" in step.const:
        p = repr(step.const["key"])
    # When label is parametrized, use <param_name> to signal it's a variable,
    # not a literal UI label. This prevents models from treating the slot name
    # (e.g. "zahr") as a real checkbox label and calling skills with wrong args.
    if "label" in step.params:
        l = f"<{step.params['label']}>"
    else:
        l = (step.label or "").replace("_", " ").strip()
    out = tmpl.format(p=p or "the value", l=l or "target")
    # tidy up "the  target" / double spaces / "the target" when label empty
    return " ".join(out.split()).replace("the target ", "the ").replace(" the target", "")


def rule_purpose(skill: ParameterizedSkill) -> str:
    """Deterministic one-liner: '<Verb chain>. Params: a, b.'"""
    steps = skill.steps
    if not steps:
        return skill.name

    # Special case: skills whose steps are all the same checkbox action.
    # E.g. select×4 input_checkbox → "Select 4 checkboxes by label"
    # This avoids repeating placeholder names (xyzt0st × N) which hurts retrieval.
    verbs = [s.verb for s in steps]
    roles = [s.role for s in steps]
    n = len(steps)
    if n >= 2 and len(set(verbs)) == 1 and len(set(roles)) == 1:
        v, r = verbs[0], roles[0]
        if r == "input_checkbox":
            action = "Select" if v == "select" else "Tick"
            noun = f"checkbox{'es' if n > 1 else ''}"
            body = f"{action} {n} {noun} by label"
            if skill.parameters:
                body += f"  [params: {', '.join(skill.param_names)}]"
            return body

    phrases = [_step_phrase(s) for s in steps]
    body = phrases[0]
    if len(phrases) > 1:
        body = ", then ".join(phrases)
    body = body[0].upper() + body[1:]
    if skill.parameters:
        body += f"  [params: {', '.join(skill.param_names)}]"
    return body


class PurposeGenerator:
    def generate(self, skill: ParameterizedSkill) -> str:
        return rule_purpose(skill)

    def annotate(self, skills: List[ParameterizedSkill]) -> List[ParameterizedSkill]:
        for sk in skills:
            sk.purpose = self.generate(sk)
        return skills
