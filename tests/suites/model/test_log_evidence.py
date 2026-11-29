"""``model.log_evidence()``: what the prior-strength fit maximises, exposed.

A model's rows are Dirichlet posteriors, level by level: level ``k`` keeps the
``k`` residues nearest the scored one, and its prior is centred on level
``k - 1``'s prediction with strength ``alpha[k]``. The log evidence of level
``k`` is the Dirichlet-multinomial likelihood of that level's observed rows,
both experts and every depth, given those centres; ``finalize`` maximises it
(plus a weak hyperprior) to choose ``alpha[k]``.

Held here to: an independent recomputation from the training sequences; the
maximum the fit found; and the additivity the docstring states.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np
import pytest

from BEAM import BeamModel

NT = "ACGT"
R = 5                                   # A, C, G, T, N


def _near(rng, root, n, mut=0.08):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


def _corpus(seed=3, n=40):
    rng = random.Random(seed)
    roots = ["".join(rng.choice(NT) for _ in range(L)) for L in (9, 11, 11)]
    seqs = [s for r in roots for s in _near(rng, r, n // 3)]
    abund = [float(rng.choice((1, 1, 2, 5))) for _ in seqs]
    return seqs, abund


# ── An independent recomputation ────────────────────────────────

def _oracle(seqs, abund, order, alpha, alpha_length, max_length):
    """The evidence from the sequences alone, by the formula."""
    # rows[k][(direction, depth, context)] -> {residue: count}
    rows = [defaultdict(lambda: defaultdict(float)) for _ in range(order + 1)]
    for s, w in zip(seqs, abund):
        L = len(s)
        for p, x in enumerate(s):
            before = s[max(0, p - order):p][::-1]          # nearest first
            after = s[p + 1:p + 1 + order]                 # nearest first
            for k in range(order + 1):
                rows[k][("f", p, before[:k])][x] += w
                rows[k][("b", L - 1 - p, after[:k])][x] += w

    def predict(k, key):
        """P_k(. | row), the posterior mean the model stores."""
        if k < 0:
            return defaultdict(lambda: 1.0 / R)
        d, depth, ctx = key
        parent = predict(k - 1, (d, depth, ctx[:k - 1] if k else ctx))
        cnt = rows[k][(d, depth, ctx[:k])]
        n, a = sum(cnt.values()), alpha[k]
        out = defaultdict(lambda: None)
        for x in "ACGTN":
            out[x] = (cnt.get(x, 0.0) + a * parent[x]) / (n + a)
        return out

    def row_term(cnt, a, m):
        n = sum(cnt.values())
        v = math.lgamma(a) - math.lgamma(n + a)
        for x, c in cnt.items():
            v += math.lgamma(c + a * m[x]) - math.lgamma(a * m[x])
        return v

    levels = []
    for k in range(order + 1):
        total = 0.0
        for key, cnt in rows[k].items():
            d, depth, ctx = key
            parent = predict(k - 1, (d, depth, ctx[:k - 1] if k else ctx))
            total += row_term(cnt, alpha[k], parent)
        levels.append(total)
    by_length = defaultdict(float)
    for s, w in zip(seqs, abund):
        by_length[len(s)] += w
    length = row_term(by_length, alpha_length,
                      defaultdict(lambda: 1.0 / max_length))
    return levels, length


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("sparse", [True, False])
def test_it_is_the_formula_evaluated_on_the_training_sequences(order, sparse):
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=order,
                  max_length=14, sparse=sparse)
    for alpha, alpha_length in ((None, None),
                                ([0.5, 2.0, 7.0, 30.0][:order + 1], 3.0),
                                (1.0, 0.25)):
        got = m.log_evidence(alpha=alpha, alpha_length=alpha_length, parts=True)
        a = (list(m.config["alpha"]) if alpha is None else
             [alpha] * (order + 1) if isinstance(alpha, float) else alpha)
        al = m.config["alpha_length"] if alpha_length is None else alpha_length
        levels, length = _oracle(seqs, abund, order, a, al, 14)
        assert got["levels"] == pytest.approx(levels, rel=1e-10)
        assert got["length"] == pytest.approx(length, rel=1e-10)


# ── What the fit maximised ──────────────────────────────────────

def _hyper(a):
    return -0.5 * ((math.log(a) - math.log(10.0)) / math.log(100.0)) ** 2


def test_the_fitted_strengths_maximise_it():
    seqs, abund = _corpus(seed=8, n=60)
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2, max_length=14)
    fitted = list(m.config["alpha"])
    assert m.config["alpha_auto"]
    for k, a_k in enumerate(fitted):
        def objective(a, k=k):
            alpha = list(fitted)
            alpha[k] = a
            return m.log_evidence(alpha=alpha, parts=True)["levels"][k] + _hyper(a)
        best = objective(a_k)
        for step in (1e-2, 0.1, 0.5, 2.0, 5.0):
            assert best >= objective(a_k * math.exp(step))
            assert best >= objective(a_k * math.exp(-step))
    a_len = m.config["alpha_length"]
    def length_objective(a):
        return m.log_evidence(alpha_length=a, parts=True)["length"] + _hyper(a)
    for step in (1e-2, 0.1, 0.5, 2.0):
        assert length_objective(a_len) >= length_objective(a_len * math.exp(step))
        assert length_objective(a_len) >= length_objective(a_len * math.exp(-step))


def test_the_default_is_the_models_own_strengths():
    seqs, abund = _corpus()
    for kw in ({}, {"alpha": 2.0, "alpha_length": 4.0}):
        m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2,
                      max_length=14, **kw)
        own = m.log_evidence(parts=True)
        given = m.log_evidence(alpha=m.config["alpha"],
                               alpha_length=m.config["alpha_length"], parts=True)
        assert own["levels"].tobytes() == given["levels"].tobytes()
        assert own["length"] == given["length"] and own["total"] == given["total"]
        assert m.log_evidence() == own["total"]


# ── Additivity ──────────────────────────────────────────────────

def test_the_total_is_the_sum_of_its_parts():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=3, max_length=14)
    parts = m.log_evidence(alpha=[1.0, 3.0, 9.0, 27.0], alpha_length=2.0, parts=True)
    assert parts["levels"].shape == (4,)
    total = 0.0
    for v in parts["levels"]:
        total += float(v)
    assert parts["total"] == total + parts["length"]
    assert m.log_evidence(alpha=[1.0, 3.0, 9.0, 27.0], alpha_length=2.0) == parts["total"]


def test_a_level_reads_only_the_strengths_at_and_below_it():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=3, max_length=14)
    base = m.log_evidence(alpha=[1.0, 3.0, 9.0, 27.0], alpha_length=2.0, parts=True)
    for k in range(4):
        alpha = [1.0, 3.0, 9.0, 27.0]
        alpha[k] *= 1.7
        moved = m.log_evidence(alpha=alpha, alpha_length=5.0, parts=True)
        assert moved["levels"][:k].tobytes() == base["levels"][:k].tobytes()
        assert moved["levels"][k] != base["levels"][k]
        assert moved["length"] != base["length"]


def test_it_reads_the_counts_and_not_the_way_they_arrived():
    """Counts are additive, so a model put together from shards has the
    evidence of the model built at once."""
    seqs, abund = _corpus()
    kw = dict(alphabet="nt", order=2, max_length=14, alpha=1.5, alpha_length=2.0)
    whole = BeamModel(seqs, abundances=abund, **kw)
    shards = BeamModel(seqs[:13], abundances=abund[:13], **kw)
    shards.add_sequences(seqs[13:], abundances=abund[13:], finalize=False)
    assert shards.log_evidence() == whole.log_evidence()


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0, 100.0])
def test_two_halves_of_one_family_merge_better_than_two_families(alpha):
    """The gain of a merge, evidence(x + y) - evidence(x) - evidence(y) at
    fixed strengths, is far larger for two samples of one source than for
    samples of two. Level 0 is centred on the even distribution, which no
    data moves, so it is a marginal likelihood outright and its gain has the
    sign of the answer; a higher level is centred on the level below as
    estimated from the same counts, so its gain ranks merges and its zero
    is not a boundary."""
    rng = random.Random(4)
    kw = dict(alphabet="nt", order=3, max_length=40, lengths="observed",
              alpha=alpha)
    roots = ["".join(rng.choice(NT) for _ in range(40)) for _ in range(2)]
    a1, a2, b = (_near(rng, roots[0], 20), _near(rng, roots[0], 20),
                 _near(rng, roots[1], 20))

    def gain(x, y):
        return (BeamModel(x + y, **kw).log_evidence(parts=True)["levels"]
                - BeamModel(x, **kw).log_evidence(parts=True)["levels"]
                - BeamModel(y, **kw).log_evidence(parts=True)["levels"])
    same, different = gain(a1, a2), gain(a1, b)
    assert same[0] > 0.0 > different[0]
    assert np.all(same > different + 50.0)
    assert same.sum() > different.sum() + 1000.0


# ── The length histogram ────────────────────────────────────────

def test_observed_lengths_have_no_length_term():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2, max_length=14,
                  lengths="observed")
    parts = m.log_evidence(parts=True)
    assert parts["length"] == 0.0
    total = 0.0
    for v in parts["levels"]:
        total += float(v)
    assert parts["total"] == total
    with pytest.raises(ValueError, match="observed"):
        m.log_evidence(alpha_length=2.0)


def test_listed_lengths_are_judged_over_the_list():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2, max_length=14,
                  lengths=[9, 10, 11])
    got = m.log_evidence(alpha_length=3.0, parts=True)["length"]
    by_length = defaultdict(float)
    for s, w in zip(seqs, abund):
        by_length[len(s)] += w
    n, a = sum(by_length.values()), 3.0
    want = math.lgamma(a) - math.lgamma(n + a)
    for c in by_length.values():
        want += math.lgamma(c + a / 3) - math.lgamma(a / 3)
    assert got == pytest.approx(want, rel=1e-10)


def test_a_vanishing_length_strength_is_its_limit():
    """``alpha_length=5e-324`` is the old way to ask for the empirical length
    prior. The evidence there is its limit: a single observed length is
    predicted by the even prior alone, and several are infinitely unlikely."""
    one = BeamModel(["ACGTACGTA", "ACGTACGTT", "ACGAACGTA"], alphabet="nt",
                    order=2, max_length=14, alpha_length=5e-324)
    assert one.log_evidence(parts=True)["length"] == pytest.approx(-math.log(14))
    assert one.log_evidence(alpha_length=1e-9, parts=True)["length"] == \
        pytest.approx(-math.log(14), abs=1e-6)
    two = BeamModel(["ACGTACGTA", "ACGTACGT", "ACGAACGTA"], alphabet="nt",
                    order=2, max_length=14, alpha_length=5e-324)
    assert two.log_evidence(parts=True)["length"] == -math.inf


# ── Refusals ────────────────────────────────────────────────────

def test_bad_strengths_are_refused():
    m = BeamModel(["ACGTACGTA", "ACGTACGTT", "ACGAACGTA"], alphabet="nt",
                  order=2, max_length=14)
    with pytest.raises(ValueError, match="3"):
        m.log_evidence(alpha=[1.0, 2.0])
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive"):
            m.log_evidence(alpha=bad)
        with pytest.raises(ValueError, match="positive"):
            m.log_evidence(alpha_length=bad)
    with pytest.raises(ValueError):
        m.log_evidence(alpha="auto")
