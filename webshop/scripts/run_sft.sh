#!/bin/bash
# SFT warm start on cover500 (verl fsdp_sft_trainer; lr 1e-5 cosine, global batch 256, 8,192 tokens).
# Usage: SCALE=1.5b|3b|7b bash webshop/scripts/run_sft.sh
# Env: VERL_ROOT, MODEL_PATH (base Qwen2.5-*-Instruct), DATA_DIR, OUTPUT_DIR, NUM_GPUS (optional).
set -euo pipefail
: "${VERL_ROOT:?}" "${MODEL_PATH:?}" "${DATA_DIR:?}" "${OUTPUT_DIR:?}"
SCALE=${SCALE:-1.5b}
case $SCALE in
  1.5b) MICRO=2; GPUS=1 ;;
  3b)   MICRO=1; GPUS=2 ;;
  7b)   MICRO=1; GPUS=4 ;;
  *) echo "SCALE must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac
GPUS=${NUM_GPUS:-$GPUS}
EXP=webshop_sft_$SCALE
CKPT=$OUTPUT_DIR/$EXP

cd "$VERL_ROOT"
torchrun --standalone --nnodes=1 --nproc_per_node=$GPUS -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA_DIR/sft/train.parquet \
    data.val_files=$DATA_DIR/sft/val.parquet \
    data.multiturn.enable=True \
    data.multiturn.messages_key=messages \
    data.max_length=8192 \
    data.truncation=error \
    data.train_batch_size=256 \
    data.micro_batch_size_per_gpu=$MICRO \
    model.partial_pretrain=$MODEL_PATH \
    model.enable_gradient_checkpointing=True \
    use_remove_padding=True \
    trainer.default_local_dir=$CKPT \
    trainer.default_hdfs_dir=null \
    trainer.project_name=webshop_sft \
    trainer.experiment_name=$EXP \
    trainer.total_epochs=5 \
    trainer.seed=1 \
    trainer.logger=['console']

# Each global_step_N is a full HF model; publish the last one.
LAST=$(ls -d $CKPT/global_step_* | sed 's/.*global_step_//' | sort -n | tail -1)
rm -rf "$CKPT"_hf && cp -r "$CKPT/global_step_$LAST" "$CKPT"_hf
echo "SFT model -> ${CKPT}_hf"
