# X-Tree on ScienceWorld

Mines the X-Tree over AgentTraj-L, trains an SFT warm start, and runs RLVR with the X-Tree
skill bonus or OPSD with the X-Tree skill bank on RLVMR's ScienceWorld harness (folds G0/G1/G2).

## Setup

1. RLVMR at the pinned commit, with our patch and new files:
   ```bash
   git clone https://github.com/Tencent/DigitalHuman && cd DigitalHuman && git checkout 59ff469f
   git apply /path/to/xtree/sciworld/rlvmr.patch
   cp -r /path/to/xtree/sciworld/rlvmr_files/* RLVMR/code/
   export RLVMR_DIR=$PWD/RLVMR/code
   ```
   Create RLVMR's environment as its README describes. Install Java 8 or newer, then
   `pip install -e $RLVMR_DIR/agent_system/environments/env_package/sciworld/ScienceWorld` (scienceworld 1.2.2).
2. SFT uses a separate environment with [verl](https://github.com/verl-project/verl) @ `257d4fa0` and flash-attn.
3. Install this repository (`pip install -e .`) in both environments. Set `DATA_DIR`, `OUTPUT_DIR` and, optionally, `NUM_GPUS`.

The patch sets the outcome reward of every run: 10 for an episode that reaches score 100, -1 for an episode
that ends below 0 (an irreversible violation), and 0 otherwise. The logged success rate counts score 100.
It also left-truncates prompts longer than `max_prompt_length`, and adds the X-Tree bonus (`reward_type=xtree`)
and the OPSD teacher and loss (`algorithm.opsd.enable`).

## Run (from the repository root)

```bash
# 0. Build the corpus (2,120 trajectories); build_corpus.py downloads AgentTraj-L to data/trajectories/raw_agenttrajl/ if absent
python sciworld/data/build_corpus.py
# 1. Mine the tree from the 1,673 trajectories with fewer than 30 actions (80 nodes; rewrites the shipped
#    data/xtree_tree.json) and render the OPSD bank
python sciworld/data/mine_tree.py && python sciworld/data/render_bank.py --out $DATA_DIR/bank
# 2. SFT warm start on 200 trajectories (verl environment); SCALE=1.5b|3b|7b
python sciworld/data/build_sft.py --out $DATA_DIR/sft/train.parquet
SCALE=1.5b bash sciworld/scripts/run_sft.sh
# 3. RLVR with the X-Tree bonus; FOLD=g01 (evaluate G0, G1) or g2
SCALE=1.5b FOLD=g01 MODEL_PATH=$OUTPUT_DIR/sft_1.5b/hf bash sciworld/scripts/run_rlvr.sh
#    w is the win rate of the whole batch at 1.5B (LAMBDA_SCOPE=batch) and the rollout's own outcome at 3B / 7B
#    (LAMBDA_SCOPE=episode); the script sets the scope of the paper run for each SCALE
# 4. OPSD with the X-Tree bank
SCALE=1.5b FOLD=g01 MODEL_PATH=$OUTPUT_DIR/sft_1.5b/hf bash sciworld/scripts/run_opsd.sh
# 5. Evaluate (greedy, 30 actions, SR = score 100); FOLDS="2" for a g2 run
CKPT=$OUTPUT_DIR/xtree_1.5b_g01_s0/global_step_100/actor MODEL_PATH=$OUTPUT_DIR/sft_1.5b/hf \
  OUTPUT_DIR=$OUTPUT_DIR/eval_xtree_1.5b FOLDS="0 1" bash sciworld/eval/run_eval.sh
#    a merged model, e.g. from the Hugging Face Hub, needs only HF_MODEL in place of CKPT and MODEL_PATH
```

`data/xtree_tree.json` and `data/bank/` are the tree and bank used in the paper. Re-rendering
reproduces every bank card. The retrieval keywords can differ where several words separate a family;
both keyword sets route all 2,120 task lines to their own family.
Tests: `RLVMR_DIR=$RLVMR_DIR pytest sciworld/tests` in the RLVMR environment.

## OPSD settings

The trainer adds `0.01 * mean_t g_t * (log pi_teacher - log pi_student)` to the outcome-reward GRPO loss
(`rlvmr_files/verl/trainer/ppo/opsd_utils.py`, `compute_opsd_loss`).

- Gap and gate: `delta_t = log pi_teacher - log pi_student` and `g_t = sigmoid(5 * (delta_t - 0.1))`.
  The teacher log-probability and `g_t` are detached, so the gradient is `-0.01 * g_t * grad log pi_student`.
- Teacher: the frozen reference policy (the SFT warm start) scores the student's own response with
  `general_skills.md` and at most one family card prepended to the prompt (`general_skills.md` alone when
  no family matches). The response tokens are identical, so
  the two log-probabilities align token for token.
- Retrieval: the first family whose keywords all occur in the task line. Observations are not matched.
- Identification families (`find_*`, `lifespan_*`, `measure_melting_point_*`, `test_conductivity*`,
  `mendelian_genetics_*`, `identify_life_stages*`): the answer (which object, box or stage) depends on what
  the agent observes, so the teacher cannot fill a slotted `focus on <obj>` step from the task line. These
  steps are removed from each chain when the card is loaded. The bank files on disk are unchanged.
- Aggregation: token-mean over each update micro-batch. The paper runs used a micro-batch of 8 per GPU at
  every scale, so `run_opsd.sh` sets `PPO_MICRO=8`. The micro-batch size changes the token weighting of the loss.
- Bank: `run_opsd.sh` reads the shipped `data/bank`. Set `SKILLS_DIR` to use a re-rendered bank.
- Reward: `REWARD_TYPE=meta` with `adv_estimator=grpo`. GRPO reads only the episode outcome; the RLVMR
  step rewards feed only RLVMR's own estimator, which OPSD does not use.
