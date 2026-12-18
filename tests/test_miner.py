"""Unit tests for the X-Tree miner, canonicalizer and parameterizer (pytest tests/)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.synthetic import make_synthetic_corpus

from xtree.miner import XTreeMiner
from xtree.canonicalize import Canonicalizer
from xtree.parameterize import Parameterizer


def _mine(corpus, **kw):
    canon = Canonicalizer()
    ct = canon.transform(corpus)
    return canon, ct, XTreeMiner(verbose=False, **kw).mine(ct)


def test_miner_builds_a_tree():
    corpus = make_synthetic_corpus(n=200, seed=2)
    _, _, res = _mine(corpus, max_skills=20, min_frequency=4)
    assert len(res.skills) >= 3
    # at least one composed (level >= 2) skill => it's a tree, not a flat vocab
    assert any(s.level >= 2 for s in res.skills)
    # children pointers are consistent
    for s in res.skills:
        assert s.children is not None
        l, r = s.children
        assert l in res.symbols and r in res.symbols
        assert s.primitive_keys == (
            res.symbols[l].primitive_keys + res.symbols[r].primitive_keys
        )


def test_mdl_criterion_holds():
    corpus = make_synthetic_corpus(n=200, seed=3)
    _, _, res = _mine(corpus, max_skills=30, min_frequency=4, mdl_lambda=0.5)
    # every accepted merge must have compressed the corpus
    assert all(m["dl_gain"] > 0 for m in res.merge_log)


def test_min_frequency_is_respected():
    corpus = make_synthetic_corpus(n=200, seed=4)
    # an absurdly high threshold should block all merges
    _, _, res = _mine(corpus, max_skills=20, min_frequency=10_000)
    assert len(res.skills) == 0


def test_max_skills_cap():
    corpus = make_synthetic_corpus(n=300, seed=5)
    _, _, res = _mine(corpus, max_skills=2, min_frequency=2)
    assert len(res.skills) <= 2


def test_xscore_is_frequency_times_length_times_success():
    corpus = make_synthetic_corpus(n=200, seed=6)
    _, _, res = _mine(corpus, max_skills=20, min_frequency=4)
    assert res.merge_log
    for m in res.merge_log:
        expected = m["freq"] * len(m["primitive_keys"]) * m["succ_rate"]
        assert abs(m["score"] - expected) <= 1e-3 * max(1.0, m["freq"])


def test_parameterizer_promotes_varying_freezes_constant():
    corpus = make_synthetic_corpus(n=240, seed=7)
    canon, ct, res = _mine(corpus, max_skills=20, min_frequency=4)
    pskills = Parameterizer(const_min_fraction=0.8, min_occurrences=4).parameterize(res)
    # find the login skill (type, type, click<button>)
    login = next(
        (p for p in pskills
         if p.primitive_keys == ["type<text_input>", "type<text_input>", "click<button>"]),
        None,
    )
    assert login is not None
    # username + password vary -> >= 2 params
    assert len(login.parameters) >= 2
    # the submit button text is constant ("Login") -> not a param
    assert "text" not in login.steps[-1].params


def test_canonicalizer_collapses_argument_variation():
    corpus = make_synthetic_corpus(n=200, seed=8)
    ct = Canonicalizer().transform(corpus)
    login = [c for c in ct if c.task_family == "synthetic/login-v1"
             and len(c.tokens) == 3]
    # all clean login trajectories share ONE canonical key sequence
    assert len({tuple(c.keys) for c in login}) == 1


def test_min_families_filters_single_family_merges():
    corpus = make_synthetic_corpus(n=200, seed=9)
    # default (min_families=1) accepts single-family merges (checkbox routine
    # occurs only in synthetic/checkboxes-v1) -- the filter has something to cut
    _, ct, res1 = _mine(corpus, max_skills=20, min_frequency=4)
    assert any(m["n_families"] == 1 for m in res1.merge_log)
    # min_families=2 rejects every merge whose pair spans a single family
    res2 = XTreeMiner(
        max_skills=20, min_frequency=4, min_families=2, verbose=False
    ).mine(ct)
    assert len(res2.skills) > 0
    assert all(m["n_families"] >= 2 for m in res2.merge_log)


def test_traj_support_counts_distinct_trajectories():
    corpus = make_synthetic_corpus(n=200, seed=10)
    _, ct, res = _mine(corpus, max_skills=20, min_frequency=4)
    assert len(res.skills) > 0
    for sk in res.skills:
        pat = sk.primitive_keys
        L = len(pat)
        expected = sum(
            1 for c in ct
            if any(c.keys[i:i + L] == pat for i in range(len(c.keys) - L + 1))
        )
        assert sk.traj_support == expected
        # occurrence support counts every hit, traj support counts trajectories
        assert 0 < sk.traj_support <= sk.support
