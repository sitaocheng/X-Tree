"""OPSD (on-policy self-distillation) with an X-Tree skill bank, ported from AgentOPSD's SDAR.

The teacher is the frozen reference policy reading a privileged context: the skill bank
card for the task is prepended to the prompt and the response tokens are unchanged, so the
teacher and student log-probs align token for token.

    L_OPSD = mean_t g_t * (log pi_teacher - log pi_student),  g_t = sigmoid(beta * (delta_t - tau))

with delta_t = log pi_teacher - log pi_student and g_t detached.
"""
import json
import os
import re

import torch

from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import masked_mean


class SkillProvider:
    """Serves general_skills plus the card of the first family whose keywords all occur in the task line.

    Bank layout: <dir>/skill_mapping.json {skill_files, task_to_skill, task_keywords},
    <dir>/general_skills.md, <dir>/<family>.md.

    For identification families (the answer depends on what the agent observes), the slotted
    `focus on <obj>` steps are spliced out of the chains, since the teacher cannot fill the slot
    from the task line.
    """

    IDENT_PREFIXES = ("find_", "lifespan_", "measure_melting_point_", "test_conductivity",
                      "mendelian_genetics_", "identify_life_stages")
    _SLOT_FOCUS = re.compile(r"focus on\s[^>]*<", re.I)

    def __init__(self, skills_dir: str):
        with open(os.path.join(skills_dir, "skill_mapping.json")) as f:
            mapping = json.load(f)
        self.skill_contents = {}
        for name, fn in mapping["skill_files"].items():
            with open(os.path.join(skills_dir, fn)) as f:
                text = f.read().strip()
            self.skill_contents[name] = (self._strip_slotted_focus(text)
                                         if name.startswith(self.IDENT_PREFIXES) else text)
        self.task_to_skill = mapping["task_to_skill"]
        self.task_keywords = mapping["task_keywords"]  # dict order is the match precedence

    @classmethod
    def _strip_slotted_focus(cls, text: str) -> str:
        """Splice slotted focus steps out of each chain line; other lines stay unchanged."""
        out, seen = [], set()
        for line in text.splitlines():
            body = line[2:] if line.startswith("- ") else None
            if body is None or " -> " not in body or not cls._SLOT_FOCUS.search(body):
                out.append(line)
                continue
            chain, _, ann = body.partition("  [")
            keep = [x.strip() for x in chain.split(" -> ") if not cls._SLOT_FOCUS.search(x)]
            if not keep or tuple(keep) in seen:
                continue
            seen.add(tuple(keep))
            sup = re.search(r"(\d+ expert episodes)", ann)
            out.append("- " + " -> ".join(keep) + (f"  [{sup.group(1)}]" if sup else ""))
        return "\n".join(out)

    @staticmethod
    def _task_span(prompt_text: str) -> str:
        """The task line only; observations would trigger false keyword matches."""
        for marker in ("your current task is:", "your task is to"):
            i = prompt_text.lower().find(marker)
            if i >= 0:
                j = prompt_text.find("\n", i)
                return prompt_text[i:j if j > 0 else len(prompt_text)]
        return prompt_text

    def _text_for(self, task_type=None) -> str:
        parts = [self.skill_contents.get("general_skills", "")]
        mapped = self.task_to_skill.get(task_type) if task_type else None
        if mapped in self.skill_contents:
            parts.append(self.skill_contents[mapped])
        return "\n\n".join(p for p in parts if p)

    def get_privileged_info_from_prompt(self, prompt_text: str) -> str:
        low = self._task_span(prompt_text).lower()
        for task_type, kws in self.task_keywords.items():
            if kws and all(kw in low for kw in kws):
                return self._text_for(task_type)
        return self._text_for(None)


def build_teacher_batch(batch, skill_provider: SkillProvider, tokenizer, max_prompt_length: int):
    """Clone the batch with the skill card prepended to every prompt.

    An overlong teacher prompt is left-truncated, then left-padded to max_prompt_length, so
    the response keeps the final response_length positions.
    """
    from verl import DataProto

    input_ids = batch.batch["input_ids"]
    attention_mask = batch.batch["attention_mask"]
    responses = batch.batch["responses"]
    response_length = responses.size(1)
    prompt_length = input_ids.size(1) - response_length
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    t_ids, t_mask, t_pos = [], [], []
    for i in range(input_ids.size(0)):
        nz = attention_mask[i][:prompt_length].nonzero(as_tuple=True)[0]
        start = nz[0].item() if len(nz) else 0
        prompt_text = tokenizer.decode(input_ids[i][start:prompt_length], skip_special_tokens=False)
        skill_text = skill_provider.get_privileged_info_from_prompt(prompt_text)
        ids = tokenizer.encode(f"[Privileged Skill Information]\n{skill_text}\n\n" + prompt_text,
                               add_special_tokens=False)[-max_prompt_length:]
        ids = torch.tensor(ids, dtype=torch.long)
        pad = max_prompt_length - ids.numel()
        m = torch.cat([torch.zeros(pad, dtype=torch.long), torch.ones(ids.numel(), dtype=torch.long)])
        ids = torch.cat([torch.full((pad,), pad_id, dtype=torch.long), ids])
        full_mask = torch.cat([m, attention_mask[i][-response_length:].cpu()])
        t_ids.append(torch.cat([ids, responses[i].cpu()]))
        t_mask.append(full_mask)
        t_pos.append(compute_position_id_with_mask(full_mask.unsqueeze(0))[0])

    tb = DataProto.from_dict(tensors={
        "input_ids": torch.stack(t_ids),
        "attention_mask": torch.stack(t_mask),
        "position_ids": torch.stack(t_pos),
        "responses": responses.cpu(),
    })
    tb.meta_info = dict(batch.meta_info)
    return tb


def compute_opsd_loss(student_log_probs, teacher_log_probs, response_mask,
                      gate_beta: float = 5.0, gate_tau: float = 0.1):
    """Gated token-level distillation toward the teacher (token-mean aggregation)."""
    teacher_log_probs = teacher_log_probs.detach()
    delta_t = teacher_log_probs - student_log_probs.detach()
    gate = torch.sigmoid(gate_beta * (delta_t - gate_tau)).detach()
    loss = masked_mean(gate * (teacher_log_probs - student_log_probs), response_mask)
    with torch.no_grad():
        denom = response_mask.sum().clamp(min=1)
        metrics = {
            "opsd/gate_mean": ((gate * response_mask).sum() / denom).item(),
            "opsd/teacher_gap_mean": ((delta_t * response_mask).sum() / denom).item(),
            "opsd/loss": loss.detach().item(),
        }
    return loss, metrics
