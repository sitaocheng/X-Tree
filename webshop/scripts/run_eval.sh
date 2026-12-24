#!/bin/bash
# Evaluate a merged HF model: 512 test episodes per seed (4 x 128), seeds 123/456/789, temperature 0.4.
# Usage: CKPT=<merged HF model dir or Hub id> SCALE=1.5b|3b|7b bash webshop/scripts/run_eval.sh
# Env: VERL_ROOT, DATA_DIR, OUTPUT_DIR. Success and graded score are printed as val metrics.
set -euo pipefail
: "${VERL_ROOT:?}" "${DATA_DIR:?}" "${OUTPUT_DIR:?}" "${CKPT:?}"
SCALE=${SCALE:-1.5b}
case $SCALE in
  1.5b|3b) GPUS=1; TP=1 ;;
  7b)      GPUS=2; TP=2 ;;
  *) echo "SCALE must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac
NAME=$(basename "$CKPT")
export VLLM_ATTENTION_BACKEND=XFORMERS

cd "$VERL_ROOT"
[ -f $DATA_DIR/verl_eval/text/test.parquet ] || python3 -m examples.data_preprocess.prepare \
    --mode text --train_data_size 16 --val_data_size 512 --local_dir $DATA_DIR/verl_eval

for seed in 123 456 789; do
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/verl_eval/text/train.parquet \
    data.val_files=$DATA_DIR/verl_eval/text/test.parquet \
    data.train_batch_size=16 \
    data.val_batch_size=128 \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$CKPT \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=Webshop \
    env.seed=$seed \
    env.max_steps=15 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=webshop_eval \
    trainer.experiment_name=${NAME}_seed$seed \
    trainer.n_gpus_per_node=$GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.total_epochs=150 \
    trainer.default_local_dir=$OUTPUT_DIR/eval_$NAME \
    trainer.val_only=True \
    trainer.val_before_train=True
done
