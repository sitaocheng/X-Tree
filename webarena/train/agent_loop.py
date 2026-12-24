"""Offline X-Tree node rollout for verl GRPO.

Each row is one tree node. The policy emits one BrowserGym action per turn;
while it matches the gold action, the next recorded observation is appended as
a masked environment turn. The episode ends at the first mismatch or at the
node horizon, and the node reward (``reward.py``) scores it. No browser runs.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from reward import is_terminal, node_depth, node_reward, step_match
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from xtree.envs.webarena_env import canonical_action, extract_actions

ACTION_MAX_TOKENS = 192
_FALLBACK = "{\"thought\":\"no action\",\"action\":\"noop()\"}"


def _to_py(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_py(v) for v in value]
    return value


def _next_user_turn(observations: list, i: int) -> dict | None:
    if i >= len(observations):
        return None
    for msg in reversed(observations[i] or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return {"role": "user", "content": str(msg.get("content") or "")}
    return None


@register("xtree_offline_agent")
class XTreeOfflineAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raw_prompt = _to_py(kwargs.get("raw_prompt")) or []
        extra_info = _to_py(kwargs.get("extra_info")) or {}
        expected = [canonical_action(a) for a in extra_info.get("expected_actions") or []]
        expected = expected[: int(extra_info.get("horizon") or len(expected) or 1)]
        observations = extra_info.get("gold_observation_messages") or []

        prompt_ids = await self.apply_chat_template(raw_prompt)
        request_id = uuid4().hex
        response_ids: list[int] = []
        response_mask: list[int] = []
        metrics: dict[str, Any] = {"generate_sequences": 0.0}
        matched, answer_match, n_turns = 0, 0.0, 0

        for i, gold in enumerate(expected):
            remaining = self.response_length - len(response_ids)
            if remaining <= 8:
                break
            params = dict(sampling_params, max_tokens=min(ACTION_MAX_TOKENS, remaining))
            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=list(prompt_ids) + response_ids,
                    sampling_params=params,
                )
            gen_ids = list(output.token_ids or [])[:remaining]
            if not gen_ids:
                gen_ids = self.tokenizer.encode(_FALLBACK, add_special_tokens=False)[:remaining]
            response_ids += gen_ids
            response_mask += [1] * len(gen_ids)
            n_turns += 1

            predicted = extract_actions(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
            ok, f1 = step_match(predicted[0] if predicted else "", gold)
            if not ok:
                break
            matched += 1
            if is_terminal(gold):
                answer_match = f1
            if i == len(expected) - 1:
                break

            next_user = _next_user_turn(observations, i + 1)
            if next_user is None:
                break
            obs_ids = await self.apply_chat_template([next_user], remove_system_prompt=True)
            obs_ids = obs_ids[: max(0, self.response_length - len(response_ids))]
            if not obs_ids:
                break
            response_ids += obs_ids
            response_mask += [0] * len(obs_ids)

        depth = node_depth(extra_info)
        reward = node_reward(matched, expected, depth, answer_match)
        if not response_ids:
            response_ids = self.tokenizer.encode(_FALLBACK, add_special_tokens=False)[: self.response_length]
            response_mask = [1] * len(response_ids)

        output = AgentLoopOutput(
            prompt_ids=prompt_ids[-self.prompt_length:],
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            reward_score=reward,
            num_turns=max(2, 2 * max(1, n_turns) + 1),
            metrics=AgentLoopMetrics(
                generate_sequences=float(metrics.get("generate_sequences", 0.0) or 0.0),
                tool_calls=float(n_turns),
            ),
            extra_fields={},
        )
        output.extra_fields.update({
            "turn_scores": [],
            "tool_rewards": [],
            "reward_extra_info": {
                "node_complete": float(matched == len(expected) and len(expected) > 0),
                "node_prefix_acc": matched / max(1, len(expected)),
                "node_horizon": len(expected),
                "node_depth": depth,
                "node_answer_match": answer_match,
            },
        })
        return output
