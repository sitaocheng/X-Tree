# X-Tree on WebArena

Qwen2.5-7B-Instruct: SFT on half of the successful Go-Browse trajectories, then offline GRPO on the
X-Tree nodes (levels 1-3) mined over all of them. Evaluation: the Go-Browse SolverAgent on the 694 deterministic WebArena tasks in `eval/task_ids.txt`
(the 812 tasks without the 118 fuzzy-match tasks).

## Setup

- Data and tests: `pip install pyyaml pandas pyarrow numpy huggingface_hub pytest`.
  The Go-Browse trajectories ([apurvaga/go-browse-wa](https://huggingface.co/datasets/apurvaga/go-browse-wa)) download on first use.
- SFT: `torch`, `transformers`, `trl==0.9.6`, `flash-attn`, `bitsandbytes`.
- RL: [verl](https://github.com/verl-project/verl) at commit `257d4fa0` with vLLM 0.10.2. No patch is needed.
- Eval: [Go-Browse](https://github.com/ApGa/Go-Browse) at commit `8742490f` (set `GO_BROWSE_ROOT`), and the
  WebArena sites from the [official Docker setup](https://github.com/web-arena-x/webarena/tree/main/environment_docker)
  with the BrowserGym `WA_*` variables exported ([BrowserGym WebArena](https://github.com/ServiceNow/BrowserGym/tree/main/browsergym/webarena)).

## Run

From the repository root:

```bash
# 1. Mine the tree (256 nodes over 139 primitives) and build the data in $DATA_DIR (default data/webarena)
python webarena/data/build_data.py
# 2. SFT, 2 GPUs -> checkpoints/webarena_sft/final_checkpoint
bash webarena/train/run_sft.sh
# 3. Offline RL, 2 H200 GPUs, 805 steps -> checkpoints/webarena_rl/hf
bash webarena/train/run_rl.sh
# 4. Evaluate on the 694 tasks and print SR and normalized SR
bash webarena/eval/run_eval.sh
```

`build_data.py` writes `sft_train.jsonl` (18,489 steps), `rl_train.parquet` (5,148 nodes: 3,515 / 1,249 / 384
at levels 1 / 2 / 3) and `manifest.json` (its merge log equals `tests/reference_merge_log.json`).
The node reward is in `train/reward.py`; its docstring gives the formula, including the answer-F1 term of
nodes that end with `send_msg_to_user`.
Normalized SR also counts an exact-match task as solved when the normalized gold answer appears in the final message.
The paper reports the mean of three evaluation passes: reset the sites and run `run_eval.sh` three times with
different `OUTPUT_DIR`. Each script reads `OUTPUT_DIR` as its own output directory, so when you set it, pass
`MODEL_PATH` to the next step.

## Tests

```bash
pytest webarena/tests   # the tree test runs when the Go-Browse data is in the local HF cache
```
