"""Render the X-Tree as an AgentOPSD skill bank (the teacher's privileged context).

One file per goal option type (color, size, ...) lists the tree nodes that
select that option, with their corpus success rates; general_skills.md lists
the option-free nodes. AgentOPSD adds a file to the teacher prompt when one of its
keywords (skill_mapping.json) occurs in the prompt.

    python webshop/opsd/render_bank.py
"""

import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
HUMAN = {"search<query>": "search for the product", "click<item>": "open a result item",
         "click<buy>": "click Buy Now", "click<next>": "go to the next results page",
         "click<prev>": "go to the previous page", "click<back>": "go back to search",
         "click<desc>": "open the description", "click<features>": "open the features",
         "click<reviews>": "open the reviews",
         "click<option>": "select an option the goal does NOT ask for (wasted step)"}


def human(key):
    m = re.match(r"click<option-(.+)>", key)
    return f"select the goal's {m.group(1).replace('-', ' ')} option" if m else HUMAN.get(key, key)


def dedup(skills):
    """Drop a node when its '... -> click<buy>' extension is also listed."""
    with_buy = {tuple(s["primitive_keys"]) for s in skills if s["primitive_keys"][-1] == "click<buy>"}
    return [s for s in skills if tuple(s["primitive_keys"]) + ("click<buy>",) not in with_buy]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.join(HERE, "..", "trees", "webshop_xtree.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "bank", "webshop"))
    a = ap.parse_args()
    with open(a.tree) as f:
        lib = json.load(f)
    skills, meta = lib["skills"], lib["meta"]
    base = meta["n_successful_trajectories"] / meta["n_trajectories"]
    os.makedirs(a.out, exist_ok=True)

    def line(s):
        keys = s["primitive_keys"]
        tag = "ABOVE" if s["succ_rate"] > base + 0.02 else ("below" if s["succ_rate"] < base - 0.02 else "at")
        return (f"- {' -> '.join(keys)}: {s['succ_rate'] * 100:.0f}% success ({s['occurrences']} episodes, "
                f"{tag} base) -- {'; '.join(human(k) for k in keys)}.")

    by_type = collections.defaultdict(list)
    for s in skills:
        for k in s["primitive_keys"]:
            m = re.match(r"click<option-(.+)>", k)
            if m:
                by_type[m.group(1)].append(s)
    general = [s for s in skills if not any(k.startswith("click<option-") for k in s["primitive_keys"])]

    files, task_to_skill, keywords = {"general_skills": "general_skills.md"}, {}, {}
    with open(os.path.join(a.out, "general_skills.md"), "w") as f:
        f.write("### GENERAL SKILLS (mined from %d expert WebShop episodes, %d successful; base success %.1f%%) ###\n\n"
                % (meta["n_trajectories"], meta["n_successful_trajectories"], base * 100))
        f.write("These are the action patterns experts actually executed, ranked by how often each pattern led to a "
                "fully successful purchase. Patterns marked ABOVE the base rate are the ones to reproduce; patterns "
                "marked below it are traps.\n\n")
        f.write("Universal rule: the instruction lists the options the buyer needs (color, size, flavor, ...). Every "
                "required option must be clicked on the product page BEFORE Buy Now; a purchase that skips a required "
                "option or picks a value the goal did not ask for is not a success. Only click an option value that is "
                "actually shown on the current page.\n\n")
        f.write("Option-free macro patterns:\n")
        for s in sorted(dedup(general), key=lambda s: -s["succ_rate"])[:8]:
            f.write(line(s) + "\n")
    for t, ss in sorted(by_type.items()):
        name, words = t.replace("-", "_"), t.replace("-", " ")
        files[name], task_to_skill[name] = f"{name}.md", name
        word = t.split("-")[0]
        keywords[name] = ["fit type:", " fit type "] if word == "fit" else [f"{word}:", f" {word} "]
        top = sorted(dedup(ss), key=lambda x: (-x["succ_rate"], -x["occurrences"]))[:6]
        with open(os.path.join(a.out, f"{name}.md"), "w") as f:
            f.write(f"### TASK: goal requires a {words} option ###\n\n")
            f.write(f"The instruction names a {words}. Expert episodes that selected the goal's {words} "
                    f"on the product page before buying, and how they fared:\n\n")
            for s in top:
                f.write(line(s) + "\n")
            f.write(f"\nPlan: search with the product words plus the {words} value; open a matching item; click the exact "
                    f"{words} value the instruction asks for (it must be visible on the page); select any other required "
                    f"options the same way; then Buy Now.\n")
    with open(os.path.join(a.out, "skill_mapping.json"), "w") as f:
        json.dump({"skill_files": files, "task_to_skill": task_to_skill, "task_keywords": keywords}, f, indent=2)
    print(f"{len(files)} skill files -> {a.out}")


if __name__ == "__main__":
    main()
