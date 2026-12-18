#!/bin/bash
# GRPO from the SFT warm start with the gated X-Tree bonus (verl-agent + patches/verl_agent.patch).
# Usage: SCALE=1.5b|3b|7b [SEED=0] bash webshop/scripts/run_rlvr.sh
# Env: VERL_ROOT, DATA_DIR, OUTPUT_DIR, MODEL_PATH (default: the SFT model of run_sft.sh), NUM_GPUS (optional).
set -euo pipefail
: "${VERL_ROOT:?}" "${DATA_DIR:?}" "${OUTPUT_DIR:?}"
XTREE_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SCALE=${SCALE:-1.5b}; SEED=${SEED:-0}
case $SCALE in
  1.5b) GPUS=1; MEM=0.30; MICRO=8; LOGP=16 ;;
  3b)   GPUS=2; MEM=0.30; MICRO=4; LOGP=8 ;;
  7b)   GPUS=4; MEM=0.35; MICRO=4; LOGP=8 ;;
  *) echo "SCALE must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac
GPUS=${NUM_GPUS:-$GPUS}
MODEL_PATH=${MODEL_PATH:-$OUTPUT_DIR/webshop_sft_${SCALE}_hf}
EXP=webshop_xtree_${SCALE}_s$SEED
export VLLM_ATTENTION_BACKEND=XFORMERS
export PYTHONPATH=$XTREE_ROOT:${PYTHONPATH:-}

cd "$VERL_ROOT"
[ -d recipe/xtree_reward ] || { echo "copy webshop/recipe/xtree_reward into $VERL_ROOT/recipe/" >&2; exit 1; }
# verl-agent draws WebShop goals itself; the parquet only sets the batch size.
[ -f $DATA_DIR/verl/text/test.parquet ] || python3 -m examples.data_preprocess.prepare \
    --mode text --train_data_size 16 --val_data_size 128 --local_dir $DATA_DIR/verl

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/verl/text/train.parquet \
    data.val_files=$DATA_DIR/verl/text/test.parquet \
    data.train_batch_size=16 \
    data.val_batch_size=128 \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOGP \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$MEM \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOGP \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=Webshop \
    env.seed=$SEED \
    env.max_steps=15 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    +env.xtree_reward.enable=true \
    +env.xtree_reward.weights=$XTREE_ROOT/webshop/trees/webshop_weights.json \
    +env.xtree_reward.l0=0.75 \
    +env.xtree_reward.wref=0.85 \
    +env.xtree_reward.scale=10.0 \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=webshop_rlvr \
    trainer.experiment_name=$EXP \
    trainer.n_gpus_per_node=$GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.default_local_dir=$OUTPUT_DIR/$EXP \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True

python3 scripts/model_merger.py merge --backend fsdp \
    --local_dir $OUTPUT_DIR/$EXP/global_step_150/actor --target_dir $OUTPUT_DIR/${EXP}_hf
echo "RL model -> $OUTPUT_DIR/${EXP}_hf"
