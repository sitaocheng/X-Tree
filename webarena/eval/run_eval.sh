#!/usr/bin/env bash
# Serve MODEL_PATH with vLLM on one GPU, run the 694 WebArena tasks, print SR and SR_norm.
# The WebArena sites must be up and the BrowserGym WA_* variables exported.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-$REPO/checkpoints/webarena_rl/hf}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/results/webarena}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-1}"
OUT="$OUTPUT_DIR/eval.jsonl"
mkdir -p "$OUTPUT_DIR"

vllm serve "$MODEL_PATH" --served-model-name xtree --port "$PORT" --dtype bfloat16 \
  --max-model-len 32768 --gpu-memory-utilization 0.80 --generation-config vllm \
  --enable-prefix-caching > "$OUTPUT_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do kill -0 $VLLM_PID; sleep 5; done

python "$REPO/webarena/eval/eval.py" --model-id xtree --base-url "http://127.0.0.1:$PORT/v1" \
  --out "$OUT" --concurrency "$CONCURRENCY"
python "$REPO/webarena/eval/score.py" "$OUT"
