#!/usr/bin/env python3
"""Render the X-Tree as the OPSD skill bank for ScienceWorld.

    <out>/general_skills.md    rubric shared by all task types
    <out>/<family>.md          the family's most specific mined chains, as slot patterns
    <out>/skill_mapping.json   {skill_files, task_to_skill, task_keywords}

The teacher sees general_skills plus the file of the first family whose keywords all occur
in the task line. Each chain line shows its node id, depth and support (expert episodes that run it).

    python sciworld/data/render_bank.py --out $DATA_DIR/bank
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_NODE_LEN = 8
TOP_PER_FAMILY = 6


def episode_actions(traj):
    out = []
    for s in traj.get("steps", []):
        a = (s.get("action") or {}).get("raw", {}).get("action_str")
        if a:
            out.append(a.strip())
    return out


def build_ngram_index(episodes):
    """tuple(actions) -> episodes containing it contiguously."""
    idx = collections.defaultdict(set)
    for ei, acts in enumerate(episodes):
        for i in range(len(acts)):
            for L in range(1, min(MAX_NODE_LEN, len(acts) - i) + 1):
                idx[tuple(acts[i:i + L])].add(ei)
    return idx


def parameterize(node):
    """Slot-diff a node's grounded variants into one pattern: varying words become <obj>."""
    variants = [v for v in node.get("actions", []) if v]
    if not variants:
        return []
    ref = min(variants, key=len)
    same_len = [v for v in variants if len(v) == len(ref)]
    if len(same_len) < 2:
        return list(ref)
    out = []
    for i in range(len(ref)):
        col = sorted({v[i] for v in same_len})
        if len(col) == 1:
            out.append(col[0])
            continue
        # word-wise common prefix and suffix; object names span 1-3 words
        ws = [c.split() for c in col]
        lcp = 0
        while all(len(w) > lcp for w in ws) and len({w[lcp] for w in ws}) == 1:
            lcp += 1
        lcs = 0
        while all(len(w) > lcp + lcs for w in ws) and len({w[-1 - lcs] for w in ws}) == 1:
            lcs += 1
        tail = ws[0][len(ws[0]) - lcs:] if lcs else []
        out.append(" ".join(ws[0][:lcp] + ["<obj>"] + tail))
    return out


def chain_line(node, n_eps, fams):
    fam_note = f", {fams} task types" if fams > 1 else ""
    return (f"- {' -> '.join(parameterize(node))}  [{node['id']}, depth {node['level']}, "
            f"{n_eps} expert episodes{fam_note}]")


def _words(u):
    out = set()
    for w in u.lower().replace("/", " ").split():
        w = w.strip(".,;:!?()[]'\"")
        if len(w) > 3 and w.replace("-", "").isalpha():
            out.add(w)
    return out


def distinctive_keywords(fam, utt_by_fam, all_fams, max_kw=3):
    """Greedy substring keywords that separate this family's utterances from all others."""
    inside = utt_by_fam[fam]
    remaining = [u.lower() for f2 in all_fams if f2 != fam for u in utt_by_fam[f2]]
    cand = collections.Counter()
    for u in inside:
        cand.update(_words(u))
    cands = sorted(w for w, c in cand.items() if c / max(1, len(inside)) >= 0.9) or [fam.split("-")[0]]
    chosen = []
    for _ in range(max_kw):
        best, best_left = None, None
        for w in cands:
            if w in chosen:
                continue
            left = [u for u in remaining if w in u]
            if best_left is None or len(left) < len(best_left):
                best, best_left = w, left
        if best is None:
            break
        chosen.append(best)
        remaining = best_left
        if not remaining:
            break
    return chosen, len(remaining)


def route(utterance, ordered_kw):
    u = utterance.lower()
    return next((name for name, kws in ordered_kw.items() if all(k in u for k in kws)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.join(HERE, "xtree_tree.json"))
    ap.add_argument("--corpus", default="data/trajectories/scienceworld_agenttrajl_train.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.tree) as f:
        nodes = [n for n in json.load(f)["nodes"] if n["level"] >= 1]
    with open(a.corpus) as f:
        trajs = [json.loads(line) for line in f]
    n_succ = sum(1 for t in trajs if t.get("success"))
    episodes = [episode_actions(t) for t in trajs]
    fam_of = [t["task_family"] for t in trajs]
    families = sorted(set(fam_of))
    utt_by_fam = collections.defaultdict(list)
    for t in trajs:
        utt_by_fam[t["task_family"]].append(t.get("utterance", ""))

    ngram_idx = build_ngram_index(episodes)
    node_eps, node_fams = {}, {}
    for nd in nodes:
        eps = set()
        for variant in nd["actions"]:
            eps |= ngram_idx.get(tuple(variant), set())
        node_eps[nd["id"]] = eps
        node_fams[nd["id"]] = collections.Counter(fam_of[e] for e in eps)
    pool = [nd for nd in nodes if node_eps[nd["id"]]]

    os.makedirs(a.out, exist_ok=True)
    files = {"general_skills": "general_skills.md"}
    task_to_skill, keywords, ambiguity = {}, {}, {}
    with open(os.path.join(a.out, "general_skills.md"), "w") as f:
        f.write(f"### GENERAL SKILLS (mined from {len(trajs)} expert ScienceWorld episodes, "
                f"{n_succ} successful) ###\n\n")
        f.write("These are contiguous action chains that expert episodes actually executed, mined by "
                "utility-aware BPE over canonicalized actions. Deeper chains compose shallower ones. "
                "Support is how many expert episodes ran the chain; every episode in this corpus "
                "succeeded, so support measures how standard a chain is, not how often it wins.\n\n")
        f.write("Universal rules: read the task text for the object and the target property; navigate to "
                "the room that holds the needed instrument before acting; `focus on` commits the answer "
                "and is irreversible, so focus only when the target is identified; finish within the "
                "30-action budget.\n\n")
        f.write("Cross-task macro chains:\n")

    for fam in families:
        name = fam.replace("-", "_")
        files[name], task_to_skill[name] = f"{name}.md", name
        keywords[name], ambiguity[name] = distinctive_keywords(fam, utt_by_fam, families)
        # rank by specificity to this family: precision x in-family support
        cands = [nd for nd in pool if node_fams[nd["id"]].get(fam, 0) > 0]
        cands.sort(key=lambda nd: (-(node_fams[nd["id"]][fam] / max(1, len(node_eps[nd["id"]])))
                                   * node_fams[nd["id"]][fam], -nd["level"]))
        n_fam = sum(1 for x in fam_of if x == fam)
        with open(os.path.join(a.out, f"{name}.md"), "w") as f:
            f.write(f"### TASK TYPE: {fam.replace('-', ' ')} ###\n\n")
            f.write(f"Mined from the {n_fam} expert episodes of this task type. "
                    f"Chains below are what those experts executed, most standard first:\n\n")
            for nd in cands[:TOP_PER_FAMILY]:
                f.write(chain_line(nd, node_fams[nd["id"]][fam], len(node_fams[nd["id"]])) + "\n")
            f.write("\nPlan: reproduce the standard chain for this task type, substituting the object "
                    "the instruction names; commit with `focus on` only once the target is identified.\n")

    # the provider takes the first match in file order, so the least ambiguous families go first
    ordered_kw = {k: keywords[k] for k in sorted(keywords, key=lambda k: (ambiguity[k], k))}
    with open(os.path.join(a.out, "skill_mapping.json"), "w") as f:
        json.dump({"skill_files": files, "task_to_skill": task_to_skill, "task_keywords": ordered_kw},
                  f, indent=2)
    hit = sum(route(t.get("utterance", ""), ordered_kw) == t["task_family"].replace("-", "_") for t in trajs)
    print(f"wrote {len(files)} files -> {a.out}; retrieval {hit}/{len(trajs)} utterances correct")


if __name__ == "__main__":
    main()
