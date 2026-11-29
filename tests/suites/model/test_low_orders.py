"""Nucleotide models at order 1 and order 0, and a lower-order model derived
from a higher-order one's counts.

* Order 1 is the model at every other order, one residue of context.
* Order 0 has no context: each expert is a per-position residue distribution.
* ``model.coarsened(order)`` sums the counts over the residues the lower order
  drops, and is the model built at that order from the same sequences.

Orders 2 and above are not touched; the rest of the suite and the recorded
values hold them where they were.
"""
from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict

import numpy as np
import pytest

from BEAM import BeamModel

NT = "ACGT"
SYMBOLS = "ACGTN"


def _near(rng, root, n, mut=0.15):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


def _corpus(seed=6, lengths=(5, 6, 6), n=36):
    rng = random.Random(seed)
    seqs = []
    for L in lengths:
        seqs += _near(rng, "".join(rng.choice(NT) for _ in range(L)), n // len(lengths))
    abund = [float(rng.choice((1, 1, 2, 4))) for _ in seqs]
    return seqs, abund


def _all(length):
    return ["".join(t) for t in itertools.product(SYMBOLS, repeat=length)]


def _smoothed(seqs, abund, alpha0, length=None):
    """Per-depth residue distributions of each expert: (n_x + a/5) / (n + a)."""
    f = defaultdict(lambda: defaultdict(float))
    b = defaultdict(lambda: defaultdict(float))
    for s, w in zip(seqs, abund):
        for p, x in enumerate(s):
            f[p][x] += w
            b[len(s) - 1 - p][x] += w

    def dist(cnt):
        n = sum(cnt.values())
        return {x: (cnt.get(x, 0.0) + alpha0 / 5) / (n + alpha0) for x in SYMBOLS}
    return (lambda d: dist(f[d])), (lambda d: dist(b[d]))


# ── Order 0 ──────────────────────────────────────────────────────

def test_order_zero_marginals_are_the_smoothed_position_frequencies():
    """With every sequence one length, a position's forward depth and its
    backward depth are the same position, so the two experts hold the same
    distribution and the model is that distribution, position by position."""
    seqs, abund = _corpus(lengths=(7,), n=30)
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=7,
                  alpha=2.0, lengths="observed")
    fwd, _ = _smoothed(seqs, abund, 2.0)
    want = np.array([[fwd(p)[x] for x in SYMBOLS] for p in range(7)])
    assert np.allclose(m.positional_marginals(7), want, rtol=1e-12, atol=0)
    # And a sequence's probability is the product over its positions.
    for s in (seqs[0], "ACGTACG", "NNNNNNN"):
        assert m.log_pseq(s) == pytest.approx(
            sum(math.log(fwd(p)[x]) for p, x in enumerate(s)), rel=1e-12)


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.8, 0.2), (1.0, 0.0)])
def test_order_zero_is_the_product_of_two_position_distributions(weights):
    """Across several lengths a position has two depths, and the model is the
    weighted product of the two experts' distributions there, normalised."""
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=6,
                  alpha=1.5, weights=weights)
    fwd, bwd = _smoothed(seqs, abund, 1.5)
    for L in (5, 6):
        strings = _all(L)
        raw = np.array([sum(weights[0] * math.log(fwd(p)[x])
                            + weights[1] * math.log(bwd(L - 1 - p)[x])
                            for p, x in enumerate(s)) for s in strings])
        want = raw - np.log(np.exp(raw).sum()) + m.log_length_prior(L)
        assert np.allclose(m.log_pseq_batch(strings), want, rtol=1e-11, atol=1e-11)


def test_order_zero_reports_itself_as_order_zero():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=6)
    assert m.config["order"] == 0 and m.config["order"] == 0
    assert len(m.config["alpha"]) == 1 and math.isfinite(m.config["alpha"][0])
    assert m.config["alpha_auto"]
    given = BeamModel(seqs, abundances=abund, alphabet="nt", order=0,
                      max_length=6, alpha=[3.0])
    assert given.config["alpha"] == (3.0,) and not given.config["alpha_auto"]
    with pytest.raises(ValueError, match="1 "):
        BeamModel(seqs, alphabet="nt", order=0, max_length=6, alpha=[1.0, 2.0])


def test_order_zero_survives_the_ways_a_model_is_remade(tmp_path):
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=6)
    probes = _all(5)[::37] + seqs
    want = m.log_pseq_batch(probes).tobytes()
    path = tmp_path / "zero.beam"
    m.save(path)
    again = [m.copy(), BeamModel.from_file(path)]
    shards = BeamModel(seqs[:10], abundances=abund[:10], alphabet="nt", order=0,
                       max_length=6)
    shards.add_sequences(seqs[10:], abundances=abund[10:])
    again.append(shards)
    back = m.copy()
    back.add_sequences(["ACGTA"])
    back.remove_sequences(["ACGTA"])
    again.append(back)
    for other in again:
        assert other.config["order"] == 0 and len(other.config["alpha"]) == 1
        assert other.log_pseq_batch(probes).tobytes() == want
    assert m.without(seqs[:3]).config["order"] == 0


def test_the_rest_of_the_model_works_at_order_zero():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=6)
    total = sum(float(np.exp(m.log_pseq_batch(_all(L))).sum()) for L in range(1, 7))
    assert total == pytest.approx(1.0, rel=1e-12)
    strings = _all(5)
    p = np.exp(m.log_pseq_batch(strings))
    p /= p.sum()
    want = np.zeros((5, 5))
    for s, q in zip(strings, p):
        for i, c in enumerate(s):
            want[i, SYMBOLS.index(c)] += q
    assert np.allclose(m.positional_marginals(5), want, rtol=1e-11, atol=1e-14)
    assert len(m.sample(50, length=5, seed=1)) == 50
    assert m.calibrate(bins=128).lengths == (1, 2, 3, 4, 5, 6)
    ev = m.log_evidence(parts=True)
    assert ev["levels"].shape == (1,) and math.isfinite(ev["total"])
    assert m.log_pseq_by_position("ACGTA").sum() == pytest.approx(
        m.log_pseq("ACGTA"), rel=1e-12)
    assert m.consensus(5) == "".join(SYMBOLS[i] for i in want.argmax(axis=1))
    # The expected counts are addressed in the tables the model keeps, which
    # have one residue of context: every row's depth is a real depth, and
    # each expert's cells total the length.
    ec = m.expected_counts(length=5)
    for side in ("forward", "backward"):
        assert ec[side]["depth"].max() == 4 and ec[side]["depth"].min() == 0
        assert ec[side]["counts"].sum() == pytest.approx(5.0, rel=1e-12)


# ── Order 1 ──────────────────────────────────────────────────────

@pytest.mark.parametrize("sparse", [True, False])
def test_order_one_is_a_model_like_any_other(sparse):
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=1, max_length=6,
                  sparse=sparse)
    assert m.config["order"] == 1 and len(m.config["alpha"]) == 2
    total = sum(float(np.exp(m.log_pseq_batch(_all(L))).sum()) for L in range(1, 7))
    assert total == pytest.approx(1.0, rel=1e-12)
    strings = _all(6)
    p = np.exp(m.log_pseq_batch(strings))
    p /= p.sum()
    want = np.zeros((6, 5))
    for s, q in zip(strings, p):
        for i, c in enumerate(s):
            want[i, SYMBOLS.index(c)] += q
    assert np.allclose(m.positional_marginals(6), want, rtol=1e-11, atol=1e-14)
    assert m.log_evidence(parts=True)["levels"].shape == (2,)


def test_order_one_reads_one_residue_of_context():
    """Two sequences that agree on a residue and the one before it give that
    residue the same forward term, whatever came earlier."""
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=1, max_length=6)
    a = m.explain("ACGTAC")["forward"]
    b = m.explain("TTGTAC")["forward"]
    assert a[3] == b[3] and a[4] == b[4] and a[2] != b[2]
    z = BeamModel(seqs, abundances=abund, alphabet="nt", order=0, max_length=6)
    a0, b0 = z.explain("ACGTAC")["forward"], z.explain("TTGTAC")["forward"]
    assert a0[2] == b0[2] and a0[0] != b0[0]


# ── Coarsening ───────────────────────────────────────────────────

@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("extra", [
    {}, {"lengths": "observed"}, {"alpha": 2.0, "alpha_length": 3.0},
    {"lengths": [5, 6, 7]},
])
def test_a_coarsened_model_is_the_model_built_at_that_order(order, sparse, extra):
    seqs, abund = _corpus()
    kw = dict(alphabet="nt", max_length=8, sparse=sparse, **extra)
    top = BeamModel(seqs, abundances=abund, order=3, **kw)
    got = top.coarsened(order)
    want = BeamModel(seqs, abundances=abund, order=order, **kw)
    assert got.config["order"] == order and got.config == want.config
    probes = _all(5)[::11] + _all(6)[::53] + seqs
    assert got.log_pseq_batch(probes).tobytes() == want.log_pseq_batch(probes).tobytes()
    assert got.positional_marginals(6).tobytes() == want.positional_marginals(6).tobytes()
    assert (got.n_observed, got.total_weight) == (want.n_observed, want.total_weight)
    assert got.log_evidence() == want.log_evidence()
    # And the model it came from is as it was.
    assert top.config["order"] == 3


def test_coarsening_goes_down_in_steps_or_at_once():
    seqs, abund = _corpus()
    top = BeamModel(seqs, abundances=abund, alphabet="nt", order=3, max_length=8)
    probes = _all(5)[::11] + seqs
    for order in (2, 1, 0):
        at_once = top.coarsened(order).log_pseq_batch(probes).tobytes()
        stepwise = top
        for k in range(2, order - 1, -1):
            stepwise = stepwise.coarsened(k)
        assert stepwise.log_pseq_batch(probes).tobytes() == at_once


def test_a_coarsened_model_is_still_a_model_of_its_counts():
    seqs, abund = _corpus()
    top = BeamModel(seqs, abundances=abund, alphabet="nt", order=3, max_length=8)
    low = top.coarsened(1)
    low.add_sequences(["ACGTAC"], abundances=[2.0])
    want = BeamModel(seqs + ["ACGTAC"], abundances=abund + [2.0], alphabet="nt",
                     order=1, max_length=8)
    assert low.log_pseq_batch(seqs).tobytes() == want.log_pseq_batch(seqs).tobytes()


def test_given_strengths_carry_over_for_the_levels_kept():
    seqs, abund = _corpus()
    top = BeamModel(seqs, abundances=abund, alphabet="nt", order=3, max_length=8,
                    alpha=[1.0, 2.0, 4.0, 8.0])
    assert top.coarsened(1).config["alpha"] == (1.0, 2.0)
    assert top.coarsened(0).config["alpha"] == (1.0,)


def test_amino_acid_models_coarsen_down_to_their_own_floor():
    seqs = ["CASSLGQYF", "CASSLGNYF", "CASRLGQYF", "CASSPGQYF"]
    top = BeamModel(seqs, alphabet="aa", order=3, max_length=10)
    want = BeamModel(seqs, alphabet="aa", order=2, max_length=10)
    assert top.coarsened(2).log_pseq_batch(seqs).tobytes() == \
        want.log_pseq_batch(seqs).tobytes()
    with pytest.raises(ValueError, match="order"):
        top.coarsened(1)


def test_coarsening_refuses_what_it_cannot_do():
    seqs, abund = _corpus()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2, max_length=8)
    assert m.coarsened(2).log_pseq_batch(seqs).tobytes() == \
        m.log_pseq_batch(seqs).tobytes()
    with pytest.raises(ValueError, match="order"):
        m.coarsened(3)
    with pytest.raises(ValueError, match="order"):
        m.coarsened(-1)
    with pytest.raises(TypeError):
        m.coarsened(1.5)
    m.compact()
    with pytest.raises(RuntimeError, match="compact"):
        m.coarsened(1)


# ── What did not move ────────────────────────────────────────────

def test_amino_acids_still_start_at_order_two():
    for order in (0, 1):
        with pytest.raises(ValueError, match="order"):
            BeamModel(["CASSF", "CASSY"], alphabet="aa", order=order, max_length=6)
