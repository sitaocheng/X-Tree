# X-Tree: Tokenizing Reusable Experience for Efficient Agent Generalization

[**Project page**](https://sitaocheng.github.io/xtree/) · [**Paper**](https://arxiv.org/abs/2609.32993) · [**Hugging Face**](https://huggingface.co/papers/2609.32993) · [**Models and trees**](#models-and-trees-on-hugging-face) · [**Blog**](https://sitaocheng.github.io/xtree/blog.html)

<p align="center"><img src="assets/concept.png" width="95%" alt="Prior work versus X-Tree"></p>

X-Tree mines the routines that recur across agent trajectories into a tree of reusable skills, with no LLM calls, and uses the tree to guide training.
Each action becomes a typed token `verb<role>`.
Adjacent symbols merge by X-Score (recurrence × length × success) while the merge compresses the corpus, and the merges form the tree.

The [project page](https://sitaocheng.github.io/xtree/) explains the method with figures, shows the results, and has an interactive explorer of the mined trees.
This README covers the code.

## Example: one trajectory, tokenized

<p align="center"><img src="assets/sciworld_example.png" width="95%" alt="A ScienceWorld trajectory parsed with the X-Tree"></p>

An 18-command ScienceWorld trajectory, parsed with the shipped tree `sciworld/data/xtree_tree.json`.
Each command becomes a canonical token `verb<role>`, and the 18 commands become 6 symbols.
The first 7 commands are one node, S21 at depth 6.
The two routes share the nodes S1 and S2.
Node names are glosses written from each node's actions; the miner assigns only IDs.

The [interactive explorer](https://sitaocheng.github.io/xtree/#explorer) on the project page shows real trajectories from each environment.
The WebArena example below merges a 6-action trajectory depth by depth until it is one node, S127.
Its sub-skill S3 (fill two fields, then submit) occurs 411 times in the 7,974 Go-Browse trajectories and recurs on other sites.

<p align="center"><img src="assets/webarena_explorer.gif" width="80%" alt="A WebArena trajectory merged depth by depth"></p>

## The tree enters training in three ways

| Integration | What the tree gives | Environment | Code |
|---|---|---|---|
| Offline RL | Each node is one RL instance, rewarded for step matching and a depth-scaled completion bonus. | WebArena | [`webarena/`](webarena) |
| Online RLVR | A bonus for each mined node a rollout executes, weighted up when the outcome reward is scarce. | ScienceWorld, WebShop | [`sciworld/`](sciworld), [`webshop/`](webshop) |
| On-policy self-distillation (OPSD) | The rendered tree is the teacher's skill bank, in place of an LLM-written bank. | ScienceWorld, WebShop | [`sciworld/`](sciworld), [`webshop/`](webshop) |

<p align="center"><img src="assets/integrations.png" width="95%" alt="The three integrations of the X-Tree"></p>

Each environment folder has its own README with the setup and the exact commands of the paper's configuration.

### OPSD settings

OPSD adds `c * g_t * (log pi_teacher - log pi_student)` to the outcome-reward GRPO loss, averaged over response tokens.
The gap is `delta_t = log pi_teacher - log pi_student`, and the gate `g_t` and the teacher term are detached.
The two environments use different trainers, so the teacher and the retrieval differ.

| Setting | ScienceWorld | WebShop |
|---|---|---|
| Trainer | RLVMR with `sciworld/rlvmr.patch` | AgentOPSD SDAR trainer at `0c478b2`, unchanged |
| Coefficient `c` | 0.01 | 0.01 |
| Gate `g_t` | `sigmoid(5 * (delta_t - 0.1))` | `sigmoid(5 * delta_t)` |
| Teacher | Frozen SFT warm start | Current policy, no gradient |
| Bank in the teacher prompt | `general_skills.md` and the first family card whose keywords all occur in the task line | `general_skills.md` and every card with a keyword that occurs anywhere in the prompt |
| Update micro-batch | 8 at every scale | 8 / 4 / 4 at 1.5B / 3B / 7B |

The loss is a token-mean over each update micro-batch, so the micro-batch size changes the token weighting.
`sciworld/scripts/run_opsd.sh` and `webshop/scripts/run_opsd.sh` set these values.

## Repository layout

| Path | Contents |
|---|---|
| `xtree/` | The miner (canonicalization, X-Score merging, parameterization, tree format), the environment adapters in `xtree/envs/`, and the adaptive weight of the RLVR bonus (`rlvr.py`). Stdlib + PyYAML. |
| `configs/` | Mining configs for ScienceWorld and WebShop. The WebArena config is `webarena/configs/gobrowse.yaml`. |
| `webarena/` | SFT, then offline GRPO on the X-Tree nodes (verl); evaluation with Go-Browse. |
| `sciworld/` | RLVR with the X-Tree bonus and OPSD with the X-Tree bank, as a patch to RLVMR. |
| `webshop/` | RLVR with the X-Tree bonus (verl-agent patch) and OPSD with the X-Tree bank (AgentOPSD). |
| `tests/` | Miner tests on a synthetic corpus. Each environment folder has its own `tests/`. |
| `assets/` | The README figures, from the project page. |

## Mined trees

| Environment | Tree | Source trajectories |
|---|---|---|
| ScienceWorld | `sciworld/data/xtree_tree.json` (80 nodes) | 1,673 AgentTraj-L trajectories |
| WebShop | `webshop/trees/webshop_xtree.json` (48 nodes) and the node weights `webshop_weights.json` | 1,824 ETO expert trajectories |
| WebArena | Rebuilt by `webarena/data/build_data.py`; the reference merge log is `webarena/tests/reference_merge_log.json` | 7,974 successful Go-Browse trajectories |

The tests re-mine each tree from its source trajectories and check that the result is identical to the shipped tree.

## Models and trees on Hugging Face

All models and trees are in the [X-Tree collection](https://huggingface.co/collections/sitao/x-tree-6b250590f5282f25edc1ed19).
The three trees are in one export format: [sitao/X-Tree](https://huggingface.co/datasets/sitao/X-Tree).

| Environment | Integration | 1.5B | 3B | 7B |
|---|---|---|---|---|
| ScienceWorld | RLVR | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-RLVR-1.5B) | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-RLVR-3B) | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-RLVR-7B) |
| ScienceWorld | OPSD | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-OPSD-1.5B) | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-OPSD-3B) | [model](https://huggingface.co/sitao/X-Tree-ScienceWorld-OPSD-7B) |
| WebShop | RLVR | [model](https://huggingface.co/sitao/X-Tree-WebShop-RLVR-1.5B) | [model](https://huggingface.co/sitao/X-Tree-WebShop-RLVR-3B) | [model](https://huggingface.co/sitao/X-Tree-WebShop-RLVR-7B) |
| WebShop | OPSD | [model](https://huggingface.co/sitao/X-Tree-WebShop-OPSD-1.5B) | [model](https://huggingface.co/sitao/X-Tree-WebShop-OPSD-3B) | [model](https://huggingface.co/sitao/X-Tree-WebShop-OPSD-7B) |
| WebArena | Offline RL | | | [model](https://huggingface.co/sitao/X-Tree-WebArena-7B) |

Each model card gives the training setup and the evaluation command.
The evaluation scripts take a Hub id in place of a local checkpoint.

## Quick start

```bash
pip install -e ".[test]"
pytest tests
```

To mine a tree from your own trajectories, convert them to `xtree.trajectory.Trajectory` records, then run:

```python
from xtree.config import load_config
from xtree.pipeline import mine_xtree
from xtree.trajectory import load_trajectories

lib = mine_xtree(load_trajectories("trajs.jsonl"), dict(load_config("configs/webshop.yaml")))
lib.save("tree.json")
```

## Citation

```bibtex
@inproceedings{cheng2027xtree,
  title     = {{X-Tree}: Tokenizing Reusable Experience for Efficient Agent Generalization},
  author    = {Cheng, Sitao and Yin, Xunjian and Sun, Zhiyuan and Li, Yuxuan and Zhou, Ruiwen and Jian, Xiangru and Zhong, Victor},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Contact

Sitao Cheng (sitao.cheng@uwaterloo.ca) and Victor Zhong (victor.zhong@uwaterloo.ca).

## License

Apache-2.0.
The patches in `sciworld/` and `webshop/` apply to RLVMR and verl-agent; OPSD on WebShop runs AgentOPSD unchanged. These projects keep their own licenses.
