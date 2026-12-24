#!/usr/bin/env bash
# RLVR with the X-Tree skill bonus on RLVMR ScienceWorld: GRPO, n=8, 8 tasks/step, 100 steps,
# lr 1e-6, KL 0.01, outcome reward 10 at score 100 and -1 below 0 (rlvmr.patch). FOLD=g01 trains on the G0 split (evaluate G0, G1);
# FOLD=g2 trains on the G2 split.
#   SCALE=1.5b|3b|7b  FOLD=g01|g2  MODEL_PATH (SFT warm start)  RLVMR_DIR (RLVMR/code)
#   DATA_DIR  OUTPUT_DIR  [NUM_GPUS SEED EXP_NAME LAMBDA_SCOPE=batch|episode PPO_MICRO (default MICRO)
#   REWARD_TYPE (default xtree; run_opsd.sh sets meta)]
# LAMBDA_SCOPE defaults to the paper runs: batch at 1.5B, episode at 3B and 7B.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCALE="${SCALE:-1.5b}"; FOLD="${FOLD:-g01}"; SEED="${SEED:-0}"
REWARD_TYPE="${REWARD_TYPE:-xtree}"
: "${MODEL_PATH:?}" "${RLVMR_DIR:?}" "${DATA_DIR:?}" "${OUTPUT_DIR:?}"
case "$FOLD" in g01) LEVEL=0 ;; g2) LEVEL=2 ;; *) echo "FOLD must be g01 or g2" >&2; exit 1 ;; esac
# GPUS / MEM / REF_OFFLOAD are memory settings. MICRO is the log-prob micro-batch and the default update
# micro-batch (PPO_MICRO). The update micro-batch sets the token weighting of the loss (token-mean per
# micro-batch): RLVR uses MICRO and run_opsd.sh sets PPO_MICRO=8, as in the paper runs.
# SCOPE is the lambda scope of the paper run.
case "$SCALE" in
  1.5b) GPUS=1; MEM=0.5;  MICRO=16; REF_OFFLOAD=True;  SCOPE=batch ;;
  3b)   GPUS=1; MEM=0.5;  MICRO=8;  REF_OFFLOAD=True;  SCOPE=episode ;;
  7b)   GPUS=2; MEM=0.3;  MICRO=4;  REF_OFFLOAD=False; SCOPE=episode ;;
  *) echo "SCALE must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac
LAMBDA_SCOPE="${LAMBDA_SCOPE:-$SCOPE}"
NUM_GPUS="${NUM_GPUS:-$GPUS}"
PPO_MICRO="${PPO_MICRO:-$MICRO}"
EXP_NAME="${EXP_NAME:-${REWARD_TYPE}_${SCALE}_${FOLD}_s${SEED}}"
export VLLM_ATTENTION_BACKEND=XFORMERS TOKENIZERS_PARALLELISM=false
export _JAVA_OPTIONS="${_JAVA_OPTIONS:--Xmx1g}"  # one ScienceWorld JVM per rollout

export PYTHONPATH="$(dirname "$HERE"):${PYTHONPATH:-}"  # the RLVMR reward imports xtree
cd "$RLVMR_DIR"
python3 -m examples.data_preprocess.prepare --mode text --local_dir "$DATA_DIR/rl" \
  --train_data_size 8 --val_data_size 32

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.rlvmr.enable=True \
  algorithm.rlvmr.reward_type="$REWARD_TYPE" \
  algorithm.rlvmr.xtree.tree="$HERE/data/xtree_tree.json" \
  algorithm.rlvmr.xtree.lambda_scope="$LAMBDA_SCOPE" \
  data.train_files="$DATA_DIR/rl/text/train.parquet" \
  data.val_files="$DATA_DIR/rl/text/test.parquet" \
  data.train_batch_size=8 \
  data.val_batch_size=32 \
  data.max_prompt_length=6000 \
  data.max_response_length=1024 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$MEM" \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO" \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO" \
  actor_rollout_ref.ref.fsdp_config.param_offload="$REF_OFFLOAD" \
  env.env_name=sciworld/ScienceWorldEnv \
  env.seed="$SEED" \
  env.max_steps=30 \
  env.rollout.n=8 \
  env.sciworld.generalization_level="$LEVEL" \
  env.sciworld.meta_think=True \
  trainer.critic_warmup=0 \
  trainer.logger='[console]' \
  trainer.project_name=xtree_scienceworld \
  trainer.experiment_name="$EXP_NAME" \
  trainer.default_local_dir="$OUTPUT_DIR/$EXP_NAME" \
  trainer.n_gpus_per_node="$NUM_GPUS" \
  trainer.nnodes=1 \
  trainer.resume_mode=auto \
  trainer.save_freq=20 \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.test_freq=10 \
  trainer.total_training_steps=100 \
  trainer.total_epochs=100 \
  trainer.val_before_train=True "$@"
echo "checkpoint: $OUTPUT_DIR/$EXP_NAME/global_step_100/actor"
