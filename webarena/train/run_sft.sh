#!/usr/bin/env bash
# SFT warm start: Qwen2.5-7B-Instruct on the SFT half, 2 GPUs.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export SFT_DATA="${SFT_DATA:-${DATA_DIR:-$REPO/data/webarena}/sft_train.jsonl}"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO/checkpoints/webarena_sft}"
NUM_GPUS="${NUM_GPUS:-2}"

torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" "$REPO/webarena/train/sft.py"
