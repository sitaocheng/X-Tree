"""X-Tree miner: greedy pair merging by X-Score over canonicalized action tokens.

Greedy pair-merging over canonicalized action tokens, in the spirit of BPE
tokenizer training, but with three departures from vanilla BPE that make the
merges *skills* rather than frequent noise:

  1. Utility-aware score instead of raw pair frequency:
         score(a,b) = freq(a.b) * (len_a+len_b) * succ_rate
     - freq         rewards reuse,
     - (len_a+len_b) rewards merging long compounds (so a real multi-step
       routine outranks "scroll then scroll"),
     - succ_rate    down-weights pairs that mostly occur in failed episodes.

  2. MDL stopping criterion (Sequitur / ADIOS style). A merge is only accepted
     when it actually compresses the corpus:
         dl_gain = (freq - 1) - mdl_lambda * (len_a + len_b)  > 0
     This prevents collapsing the whole corpus into one giant symbol.

  3. The result is a *tree*, not a flat vocab: every merged symbol keeps
     pointers to its two children, so lower-level skills compose into
     higher-level ones.

The miner is corpus-only and stdlib-only: no LLM calls, no network.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .canonicalize import CanonTrajectory


# ---------------------------------------------------------------------------
# Symbol = a node in the skill tree (primitive leaf or merged internal node).
# ---------------------------------------------------------------------------
@dataclass
class Symbol:
    id: str                                   # canonical key (primitive) or "S{n}" (merged)
    is_primitive: bool
    primitive_keys: List[str]                 # full left-to-right expansion
    level: int = 0                            # 0 for primitives
    children: Optional[Tuple[str, str]] = None  # (left_id, right_id) for merged
    # stats (filled during / after mining)
    merge_count: int = 0                      # # adjacent occurrences merged by BPE
    support: int = 0                          # # contiguous occurrences in raw corpus
    success_support: int = 0                  # ... of which lie in successful episodes
    traj_support: int = 0                     # # distinct trajectories with >=1 occurrence
    families: Set[str] = field(default_factory=set)
    merge_score: float = 0.0
    dl_gain: float = 0.0
    succ_rate: float = 0.0
    per_family_succ: Dict[str, float] = field(default_factory=dict)
    per_family_solo: Dict[str, float] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.primitive_keys)


@dataclass
class MineResult:
    symbols: Dict[str, Symbol]                # every symbol, incl. primitives
    skills: List[Symbol]                      # merged symbols only, in merge order
    merged_corpus: List[List[str]]            # each trajectory as a list of symbol ids
    corpus_meta: List[dict]                   # parallel: {task_id, task_family, success}
    merge_log: List[dict]                     # one record per accepted merge
    canon_trajs: List[CanonTrajectory]        # passthrough for the parameterizer

    def skill_by_id(self, sid: str) -> Optional[Symbol]:
        return self.symbols.get(sid)


# ---------------------------------------------------------------------------
# Miner
# ---------------------------------------------------------------------------
class XTreeMiner:
    def __init__(
        self,
        max_skills: int = 60,
        min_frequency: int = 4,
        mdl_lambda: float = 0.5,
        max_skill_len: int = 8,
        min_success_rate: float = 0.0,
        min_families: int = 1,
        verbose: bool = True,
    ):
        self.max_skills = max_skills
        self.min_frequency = min_frequency
        self.mdl_lambda = mdl_lambda
        self.max_skill_len = max_skill_len
        self.min_success_rate = min_success_rate
        self.min_families = min_families
        self.verbose = verbose

    # -- main entry --------------------------------------------------------
    def mine(self, canon_trajs: List[CanonTrajectory]) -> MineResult:
        # 1. Build the primitive symbol table + the initial symbol-id corpus.
        symbols: Dict[str, Symbol] = {}
        corpus: List[List[str]] = []
        corpus_meta: List[dict] = []
        for ct in canon_trajs:
            seq: List[str] = []
            for tok in ct.tokens:
                if tok.key not in symbols:
                    symbols[tok.key] = Symbol(
                        id=tok.key, is_primitive=True, primitive_keys=[tok.key], level=0
                    )
                seq.append(tok.key)
            corpus.append(seq)
            corpus_meta.append(
                {"task_id": ct.task_id, "task_family": ct.task_family, "success": ct.success}
            )

        skills: List[Symbol] = []
        merge_log: List[dict] = []
        next_sid = 0

        # 2. Greedy merge loop.
        while len(skills) < self.max_skills:
            pair_stats = self._count_pairs(corpus, corpus_meta, symbols)
            best = self._select_best_pair(pair_stats, symbols)
            if best is None:
                if self.verbose:
                    print(f"[miner] no merge passes the criterion; stopping at "
                          f"{len(skills)} skills.")
                break

            (a, b), stats = best
            sym_a, sym_b = symbols[a], symbols[b]
            new_id = f"S{next_sid}"
            next_sid += 1
            new_sym = Symbol(
                id=new_id,
                is_primitive=False,
                primitive_keys=sym_a.primitive_keys + sym_b.primitive_keys,
                level=max(sym_a.level, sym_b.level) + 1,
                children=(a, b),
                merge_count=stats["freq"],
                families=set(stats["families"]),
                merge_score=stats["score"],
                dl_gain=stats["dl_gain"],
                succ_rate=stats["succ_rate"],
            )
            symbols[new_id] = new_sym
            skills.append(new_sym)

            # 3. Rewrite the corpus: replace every non-overlapping (a,b) -> new.
            corpus = [self._replace_pair(seq, a, b, new_id) for seq in corpus]

            merge_log.append(
                {
                    "step": len(skills),
                    "new_id": new_id,
                    "left": a,
                    "right": b,
                    "primitive_keys": list(new_sym.primitive_keys),
                    "freq": stats["freq"],
                    "succ_rate": round(stats["succ_rate"], 4),
                    "score": round(stats["score"], 4),
                    "dl_gain": round(stats["dl_gain"], 4),
                    "level": new_sym.level,
                    "n_families": len(new_sym.families),
                }
            )
            if self.verbose:
                print(
                    f"[miner] +{new_id} L{new_sym.level} "
                    f"({a} . {b})  freq={stats['freq']} "
                    f"succ={stats['succ_rate']:.2f} score={stats['score']:.2f} "
                    f"dl_gain={stats['dl_gain']:.2f}"
                )

        # 4. Post-hoc support stats: re-scan the *raw* primitive corpus for
        #    contiguous occurrences of each skill (used by the parameterizer).
        self._compute_support(skills, canon_trajs)

        return MineResult(
            symbols=symbols,
            skills=skills,
            merged_corpus=corpus,
            corpus_meta=corpus_meta,
            merge_log=merge_log,
            canon_trajs=canon_trajs,
        )

    # -- pair counting -----------------------------------------------------
    def _count_pairs(
        self,
        corpus: List[List[str]],
        corpus_meta: List[dict],
        symbols: Dict[str, Symbol],
    ) -> Dict[Tuple[str, str], dict]:
        freq: Counter = Counter()
        succ: Counter = Counter()
        fams: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for seq, meta in zip(corpus, corpus_meta):
            is_succ = bool(meta["success"])
            fam = meta["task_family"]
            # count non-overlapping adjacent pairs the way BPE will merge them:
            # a left-to-right scan, skipping the next index after a hit.
            i = 0
            while i < len(seq) - 1:
                pair = (seq[i], seq[i + 1])
                freq[pair] += 1
                if is_succ:
                    succ[pair] += 1
                fams[pair].add(fam)
                # do NOT skip: we want true adjacency counts; the greedy
                # replacement step handles non-overlap at merge time.
                i += 1
        stats: Dict[Tuple[str, str], dict] = {}
        for pair, f in freq.items():
            stats[pair] = {
                "freq": f,
                "succ": succ.get(pair, 0),
                "succ_rate": succ.get(pair, 0) / f if f else 0.0,
                "families": fams[pair],
            }
        return stats

    # -- scoring + selection ----------------------------------------------
    def _score(self, freq: int, len_ab: int, succ_rate: float) -> float:
        return freq * len_ab * succ_rate

    def _select_best_pair(
        self,
        pair_stats: Dict[Tuple[str, str], dict],
        symbols: Dict[str, Symbol],
    ) -> Optional[Tuple[Tuple[str, str], dict]]:
        best_pair = None
        best = None
        for pair, st in pair_stats.items():
            a, b = pair
            len_ab = symbols[a].length + symbols[b].length
            freq = st["freq"]
            succ_rate = st["succ_rate"]

            # hard eligibility filters
            if freq < self.min_frequency:
                continue
            if len_ab > self.max_skill_len:
                continue
            if succ_rate < self.min_success_rate:
                continue
            if len(st["families"]) < self.min_families:
                continue

            # MDL stopping criterion: the merge must compress the corpus.
            dl_gain = (freq - 1) - self.mdl_lambda * len_ab
            if dl_gain <= 0:
                continue

            score = self._score(freq, len_ab, succ_rate)
            if score <= 0:
                continue

            record = {
                "freq": freq,
                "succ_rate": succ_rate,
                "families": st["families"],
                "score": score,
                "dl_gain": dl_gain,
                "len_ab": len_ab,
            }
            # tie-break: higher score, then higher dl_gain, then longer skill.
            key = (score, dl_gain, len_ab)
            if best is None or key > (best["score"], best["dl_gain"], best["len_ab"]):
                best = record
                best_pair = pair
        if best_pair is None:
            return None
        return best_pair, best

    # -- corpus rewrite ----------------------------------------------------
    @staticmethod
    def _replace_pair(seq: List[str], a: str, b: str, new_id: str) -> List[str]:
        out: List[str] = []
        i = 0
        n = len(seq)
        while i < n:
            if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                out.append(new_id)
                i += 2  # non-overlapping
            else:
                out.append(seq[i])
                i += 1
        return out

    # -- support re-scan ---------------------------------------------------
    def _compute_support(
        self, skills: List[Symbol], canon_trajs: List[CanonTrajectory]
    ) -> None:
        """For each skill, count contiguous occurrences of its primitive-key
        expansion in the raw (unmerged) corpus. Overlapping occurrences are
        counted; that is intentional -- the parameterizer wants every example
        of the skill it can get.
        """
        key_seqs = [(ct.keys, ct.task_family, ct.success) for ct in canon_trajs]
        for sk in skills:
            pat = sk.primitive_keys
            L = len(pat)
            support = 0
            succ_support = 0
            traj_support = 0
            fams: Set[str] = set()
            fam_cnt: Dict[str, int] = {}
            fam_succ: Dict[str, int] = {}
            fam_solo: Dict[str, int] = {}  # occurrences that span the full trajectory
            for keys, fam, succ in key_seqs:
                hit = False
                for i in range(0, len(keys) - L + 1):
                    if keys[i : i + L] == pat:
                        hit = True
                        support += 1
                        if succ:
                            succ_support += 1
                        fams.add(fam)
                        fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
                        if succ:
                            fam_succ[fam] = fam_succ.get(fam, 0) + 1
                        if len(keys) == L:  # skill is the complete trajectory
                            fam_solo[fam] = fam_solo.get(fam, 0) + 1
                if hit:
                    traj_support += 1
            sk.support = support
            sk.success_support = succ_support
            sk.traj_support = traj_support
            sk.succ_rate = (succ_support / support) if support else 0.0
            sk.per_family_succ = {
                fam: fam_succ.get(fam, 0) / cnt
                for fam, cnt in fam_cnt.items()
            }
            # Fraction of family occurrences where the skill spans the full trajectory.
            # Low solo_rate means this is a sub-pattern inside a longer sequence →
            # calling it standalone would leave the task incomplete.
            sk.per_family_solo = {
                fam: fam_solo.get(fam, 0) / cnt
                for fam, cnt in fam_cnt.items()
            }
            if fams:
                sk.families |= fams
