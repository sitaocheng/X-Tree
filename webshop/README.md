# X-Tree on WebShop

The X-Tree has 48 nodes over 17 primitive actions. It is mined from 1,824 ETO expert trajectories and shipped in `trees/`.
The tree drives two methods: the RLVR node bonus (`recipe/xtree_reward`) and the OPSD teacher skill bank (`opsd/bank`).

## Setup
```bash
git clone https://github.com/langfengQ/verl-agent $VERL_ROOT && git -C $VERL_ROOT checkout 20bd331b
git -C $VERL_ROOT apply $PWD/webshop/patches/verl_agent.patch
cp -r webshop/recipe/xtree_reward $VERL_ROOT/recipe/
git clone https://github.com/ZethWang/AgentOPSD $AGENTOPSD_ROOT && git -C $AGENTOPSD_ROOT checkout 0c478b2   # OPSD only
```
Use one Python 3.10 environment with openjdk 11, torch 2.6.0, vllm 0.8.3, and flash-attn 2.7.4.post1.
Install WebShop with `./setup.sh -d all` in `$VERL_ROOT/agent_system/environments/env_package/webshop/webshop`.
Then pin `numpy==1.26.4 spacy==3.7.2 pyserini==0.17.0 faiss-cpu==1.8.0.post1` with pip.
Install faiss from PyPI because the conda build upgrades numpy to 2.x.
For OPSD, link `data/` and `search_engine/indexes/` of that WebShop copy into the same path under `$AGENTOPSD_ROOT`.
Set `WEBSHOP_ROOT` to the WebShop dir. Also set `DATA_DIR`, `OUTPUT_DIR`, and `BASE_MODEL` (the Qwen2.5-Instruct dir of the same size as `SCALE`).
RLVR and OPSD start from the SFT model (`MODEL_PATH`, default `$OUTPUT_DIR/webshop_sft_${SCALE}_hf`).

## Pipeline
```bash
python webshop/data/build_corpus.py --webshop-data $WEBSHOP_ROOT/data --out $DATA_DIR/webshop_eto_train.jsonl
python webshop/data/mine.py --corpus $DATA_DIR/webshop_eto_train.jsonl          # rewrites trees/
python webshop/opsd/render_bank.py                                              # rewrites opsd/bank/
python webshop/data/build_cover.py --corpus $DATA_DIR/webshop_eto_train.jsonl --out $DATA_DIR/cover500_ids.json
python webshop/data/build_sft.py --corpus $DATA_DIR/webshop_eto_train.jsonl --eto $DATA_DIR/webshop_sft.json \
    --ids $DATA_DIR/cover500_ids.json --tokenizer $BASE_MODEL --out-dir $DATA_DIR/sft

SCALE=3b bash webshop/scripts/run_sft.sh                    # -> $OUTPUT_DIR/webshop_sft_3b_hf
SCALE=3b SEED=0 bash webshop/scripts/run_rlvr.sh            # GRPO + X-Tree bonus
SCALE=3b SEED=0 bash webshop/scripts/run_opsd.sh            # OPSD with the X-Tree bank, outcome reward
CKPT=$OUTPUT_DIR/webshop_xtree_3b_s0_hf SCALE=3b bash webshop/scripts/run_eval.sh
```
`SCALE` is `1.5b`, `3b`, or `7b`. SFT runs 5 epochs at every scale. Each scale has its own GPU count and micro-batch, set in the scripts.
The RL update micro-batch sets the token weighting of the loss, so the scripts keep the values of the paper runs.
The bonus uses `l0=0.75`, `wref=0.85`, and scale 10. OPSD uses `sdar_coef=0.01` and `gate_beta=5`.
OPSD runs the AgentOPSD SDAR trainer unchanged: the teacher is the current policy without gradient.
Its prompt adds `general_skills.md` and every bank card with a keyword that occurs in the prompt.
The gate is `sigmoid(5 * (log pi_teacher - log pi_student))`, detached.
Evaluation runs 512 test episodes per seed at temperature 0.4, with seeds 123, 456, and 789.
Run the tests with `pytest webshop/tests`. The re-mining test runs when `DATA_DIR` holds the corpus.
