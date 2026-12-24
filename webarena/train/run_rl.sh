#!/usr/bin/env bash
# Offline X-Tree GRPO from the SFT checkpoint (stock verl), 2 H200 GPUs.
# MODEL_PATH is the SFT final_checkpoint; the merged HF model is written to $OUTPUT_DIR/hf.
# verl requires a validation file; validation is off (trainer.test_freq=-1), so data.val_files reuses the train file.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO/data/webarena}"
MODEL_PATH="${MODEL_PATH:-$REPO/checkpoints/webarena_sft/final_checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/checkpoints/webarena_rl}"
NUM_GPUS="${NUM_GPUS:-2}"
TRAIN_FILE="$DATA_DIR/rl_train.parquet"
MAX_LEN=16384

export PYTHONPATH="$REPO/webarena/train:$REPO:${PYTHONPATH:-}"
export VERL_USE_EXTERNAL_MODULES=agent_loop
export TOKENIZERS_PARALLELISM=false
unset ROCR_VISIBLE_DEVICES

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$TRAIN_FILE" \
  data.train_batch_size=6 \
  data.max_prompt_length=$MAX_LEN \
  data.max_response_length=$MAX_LEN \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=4 \
  data.truncation=left \
  data.dataloader_num_workers=0 \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.external_lib=agent_loop \
  +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((2 * MAX_LEN)) \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.checkpoint.save_contents="['model','extra']" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=2 \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
  actor_rollout_ref.rollout.max_model_len=$((2 * MAX_LEN)) \
  actor_rollout_ref.rollout.max_num_batched_tokens=$((2 * MAX_LEN)) \
  actor_rollout_ref.rollout.max_num_seqs=4 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=3072 \
  actor_rollout_ref.rollout.agent.default_agent_loop=xtree_offline_agent \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$((2 * MAX_LEN)) \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$((2 * MAX_LEN)) \
  reward.custom_reward_function.path=null \
  reward.custom_reward_function.name=null \
  reward.reward_manager.name=naive \
  reward.num_workers=2 \
  trainer.critic_warmup=0 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=10 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps=805 \
  trainer.n_gpus_per_node="$NUM_GPUS" \
  trainer.nnodes=1 \
  trainer.logger="${LOGGER:-console}" \
  trainer.project_name=xtree_webarena \
  trainer.experiment_name=offline_rl \
  trainer.default_local_dir="$OUTPUT_DIR" \
  "$@"

CKPT="$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -n 1)"
python3 -m verl.model_merger merge --backend fsdp --local_dir "$CKPT/actor" --target_dir "$OUTPUT_DIR/hf"
