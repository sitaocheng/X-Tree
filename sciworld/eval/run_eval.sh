#!/usr/bin/env bash
# Serve a model with vLLM and evaluate it on the given folds.
#   The model: HF_MODEL (a merged model dir or Hub id, e.g. sitao/X-Tree-ScienceWorld-RLVR-7B),
#   or CKPT (.../global_step_100/actor) with MODEL_PATH (its SFT warm start), which is merged first.
#   RLVMR_DIR  OUTPUT_DIR  [FOLDS="0 1" | "2"]  [PORT]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RLVMR_DIR:?}" "${OUTPUT_DIR:?}"
FOLDS="${FOLDS:-0 1}"; PORT="${PORT:-8000}"
mkdir -p "$OUTPUT_DIR"
if [[ -n "${HF_MODEL:-}" ]]; then
  HF="$HF_MODEL"
else
  : "${CKPT:?set HF_MODEL, or CKPT and MODEL_PATH}" "${MODEL_PATH:?}"
  HF="$OUTPUT_DIR/hf"
  [[ -f "$HF/config.json" ]] || python3 "$HERE/merge_fsdp_hf.py" --hf_model_path "$MODEL_PATH" \
    --local_dir "$CKPT" --target_dir "$HF"
fi

python3 -m vllm.entrypoints.openai.api_server --model "$HF" --served-model-name policy \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 --enable-prefix-caching \
  --host 127.0.0.1 --port "$PORT" > "$OUTPUT_DIR/vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  kill -0 $SERVER || { tail -n 40 "$OUTPUT_DIR/vllm.log"; exit 1; }
  sleep 10
done

export _JAVA_OPTIONS="${_JAVA_OPTIONS:--Xmx1g}"
for f in $FOLDS; do
  python3 "$HERE/eval_sciworld.py" --base-url "http://127.0.0.1:$PORT/v1" --model policy \
    --fold "$f" --rlvmr-dir "$RLVMR_DIR" --out "$OUTPUT_DIR/g$f.json"
done
