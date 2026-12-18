#!/usr/bin/env bash
# SFT warm start on the 200 RLVMR cold-start trajectories (5 epochs, lr 1e-5, batch 256,
# max length 4192), with verl-project/verl @ 257d4fa0, then merge to a Hugging Face directory.
#   SCALE=1.5b|3b|7b  DATA_DIR (holds sft/train.parquet)  OUTPUT_DIR  [MODEL_PATH NUM_GPUS]
set -euo pipefail
SCALE="${SCALE:-1.5b}"
case "$SCALE" in
  1.5b) BASE=Qwen/Qwen2.5-1.5B-Instruct; GPUS=1; MICRO=8 ;;
  3b)   BASE=Qwen/Qwen2.5-3B-Instruct;   GPUS=1; MICRO=4 ;;
  7b)   BASE=Qwen/Qwen2.5-7B-Instruct;   GPUS=2; MICRO=2 ;;
  *) echo "SCALE must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac
MODEL_PATH="${MODEL_PATH:-$BASE}"
NUM_GPUS="${NUM_GPUS:-$GPUS}"
: "${DATA_DIR:?}" "${OUTPUT_DIR:?}"
SAVE="$OUTPUT_DIR/sft_$SCALE"

torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" -m verl.trainer.sft_trainer \
  data.train_files="$DATA_DIR/sft/train.parquet" \
  data.val_files=null \
  data.messages_key=messages \
  data.train_batch_size=256 \
  data.micro_batch_size_per_gpu="$MICRO" \
  data.max_length=4192 \
  data.max_token_len_per_gpu=4192 \
  data.truncation=left \
  data.enable_thinking_default=False \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  data.ignore_input_ids_mismatch=True \
  optim.lr=1e-5 \
  model.path="$MODEL_PATH" \
  +model.override_config.attn_implementation=flash_attention_2 \
  model.enable_gradient_checkpointing=True \
  trainer.default_local_dir="$SAVE" \
  trainer.project_name=xtree_scienceworld \
  trainer.experiment_name="sft_$SCALE" \
  trainer.logger=console \
  trainer.total_epochs=5 \
  trainer.n_gpus_per_node="$NUM_GPUS" \
  trainer.save_freq=after_each_epoch \
  trainer.test_freq=-1 \
  trainer.seed=0 "$@"

CKPT="$(ls -d "$SAVE"/global_step_* | sort -V | tail -n 1)"
python3 -m verl.model_merger merge --backend fsdp --local_dir "$CKPT" --target_dir "$SAVE/hf"
echo "warm start: $SAVE/hf"
