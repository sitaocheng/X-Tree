#!/usr/bin/env bash
# OPSD: outcome-reward GRPO plus distillation toward the frozen reference policy reading the
# X-Tree skill bank (coefficient 0.01, gate sigmoid(5 * (delta - 0.1)), task-line retrieval).
# GRPO ignores the step rewards of reward_type=meta. Same variables as run_rlvr.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REWARD_TYPE=meta
export EXP_NAME="${EXP_NAME:-opsd_${SCALE:-1.5b}_${FOLD:-g01}_s${SEED:-0}}"
exec "$HERE/scripts/run_rlvr.sh" \
  algorithm.opsd.enable=True \
  algorithm.opsd.skills_dir="$HERE/data/bank" \
  actor_rollout_ref.actor.opsd_coef=0.01 \
  actor_rollout_ref.actor.opsd_gate_beta=5.0 \
  actor_rollout_ref.actor.opsd_gate_tau=0.1 "$@"
