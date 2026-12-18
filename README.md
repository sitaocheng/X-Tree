# X-Tree: Tokenizing Reusable Experience for Efficient Agent Generalization

[**Project page**](https://sitaocheng.github.io/xtree/) · [**Paper**](https://arxiv.org/abs/2609.32993) · [**Hugging Face**](https://huggingface.co/papers/2609.32993) · [**Blog**](https://sitaocheng.github.io/xtree/blog.html)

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
| Online RLVR | A bonus for each mined skill a rollout executes, weighted up when the outcome reward is scarce. | ScienceWorld, WebShop | [`sciworld/`](sciworld), [`webshop/`](webshop) |
| On-policy self-distillation (OPSD) | The rendered tree is the teacher's skill bank, in place of an LLM-written bank. | ScienceWorld, WebShop | [`sciworld/`](sciworld), [`webshop/`](webshop) |

<p align="center"><img src="assets/integrations.png" width="95%" alt="The three integrations of the X-Tree"></p>

Each environment folder has its own README with the setup and the exact commands of the paper's configuration.

## Repository layout

| Path | Contents |
|---|---|
| `xtree/` | The miner: canonicalization, X-Score merging, parameterization, tree and node data. Stdlib + PyYAML. |
| `configs/` | Mining configs for ScienceWorld and WebShop. The WebArena config is `webarena/configs/gobrowse.yaml`. |
| `webarena/` | SFT, then offline GRPO on the X-Tree nodes (verl); evaluation with Go-Browse. |
| `sciworld/` | RLVR with the X-Tree bonus and OPSD with the X-Tree bank, as a patch to RLVMR. |
| `webshop/` | RLVR with the X-Tree bonus (verl-agent patch) and OPSD with the X-Tree bank (AgentOPSD). |
| `tests/` | Miner tests on a synthetic corpus. Each environment folder has its own `tests/`. |
| `assets/` | The README figures, from the project page. |

## Mined trees

| Environment | Tree | Source trajectories |
|---|---|---|
| ScienceWorld | `sciworld/data/xtree_tree.json` (80 skills) | 1,673 AgentTraj-L trajectories |
| WebShop | `webshop/trees/webshop_xtree.json` (48 nodes) and the node weights `webshop_weights.json` | 1,824 ETO expert trajectories |
| WebArena | Rebuilt by `webarena/data/build_data.py`; the reference merge log is `webarena/tests/reference_merge_log.json` | 7,974 successful Go-Browse trajectories |

The tests re-mine each tree from its source trajectories and check that the result is identical to the shipped tree.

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
The patches in `sciworld/` and `webshop/` apply to RLVMR, verl-agent and AgentOPSD, which keep their own licenses.
