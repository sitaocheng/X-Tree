#!/usr/bin/env bash
# OPSD: outcome-reward GRPO plus distillation toward the frozen reference policy reading the
# X-Tree skill bank (coefficient 0.01, gate sigmoid(5 * (delta - 0.1)), task-line retrieval).
# GRPO ignores the step rewards of reward_type=meta. Same variables as run_rlvr.sh, plus SKILLS_DIR
# (default: the shipped bank). The paper OPSD runs used an update micro-batch of 8 at every scale.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REWARD_TYPE=meta
export PPO_MICRO="${PPO_MICRO:-8}"
SKILLS_DIR="${SKILLS_DIR:-$HERE/data/bank}"
export EXP_NAME="${EXP_NAME:-opsd_${SCALE:-1.5b}_${FOLD:-g01}_s${SEED:-0}}"
exec "$HERE/scripts/run_rlvr.sh" \
  algorithm.opsd.enable=True \
  algorithm.opsd.skills_dir="$SKILLS_DIR" \
  actor_rollout_ref.actor.opsd_coef=0.01 \
  actor_rollout_ref.actor.opsd_gate_beta=5.0 \
  actor_rollout_ref.actor.opsd_gate_tau=0.1 "$@"
