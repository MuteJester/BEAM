"""Per-position scores for many sequences, region scores, and a per-position
ratio between two models -- each held to the calls it stands in for.

* ``model.log_pseq_by_position_batch(seqs)``: row ``i`` is
  ``log_pseq_by_position(seqs[i])``.
* ``BEAM.log_pseq_by_position_matrix(models, seqs)``: slab ``k`` is model
  ``k``'s batch.
* ``model.log_pseq_ratio_by_position(other, seqs)``: this model's rows minus
  the other's.
* ``model.log_pseq_region(seq, start, stop, given=None)``: the probability of
  a stretch of a sequence at the sequence's length, by enumeration, and
  ``log P(whole) = log P(region) + log P(rest | region)``.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel
from BEAM.errors import InvalidSequence
from BEAM.query.errors import ImpossibleCondition

NT = "ACGT"
SYMBOLS = "ACGTN"


def _near(rng, root, n, mut=0.1):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


@pytest.fixture(scope="module")
def models():
    rng = random.Random(13)
    out = []
    for order, kw in ((2, {}), (3, {"lengths": "observed"}), (2, {"sparse": False})):
        seqs = []
        for L in (7, 9, 9):
            seqs += _near(rng, "".join(rng.choice(NT) for _ in range(L)), 8)
        out.append(BeamModel(seqs, alphabet="nt", order=order, max_length=12, **kw))
    return out


PROBES = ["ACGTACG", "ACGTACGTA", "TTGACCATG", "ACGTACN", "GGGGGGG", "ACGTACGTA",
          "ACGTA"]


def _same(a, b):
    """Equal to the bit, a NaN matching a NaN."""
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def _padded(rows):
    width = max(len(r) for r in rows)
    out = np.full((len(rows), width), np.nan)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


# ── Many sequences ───────────────────────────────────────────────

def test_each_row_is_the_single_call(models):
    for m in models:
        got = m.log_pseq_by_position_batch(PROBES)
        want = _padded([m.log_pseq_by_position(s) for s in PROBES])
        assert got.dtype == np.float64 and _same(got, want)
        # The rows still add up to the scores.
        with np.errstate(invalid="ignore"):
            sums = np.array([got[i, :len(s)].sum() for i, s in enumerate(PROBES)])
        assert np.allclose(sums, m.log_pseq_batch(PROBES), rtol=1e-12, atol=1e-12)


def test_sequences_of_one_length_fill_the_array(models):
    seqs = [s for s in PROBES if len(s) == 9]
    got = models[0].log_pseq_by_position_batch(seqs)
    assert got.shape == (len(seqs), 9) and not np.isnan(got).any()
    assert _same(got, models[0].log_pseq_by_position_batch(iter(seqs)))


def test_a_shorter_sequence_is_padded_with_nan(models):
    got = models[0].log_pseq_by_position_batch(["ACGTA", "ACGTACGTA"])
    assert got.shape == (2, 9)
    assert np.isnan(got[0, 5:]).all() and not np.isnan(got[0, :5]).any()


def test_a_length_the_model_lacks_is_minus_infinity_at_its_end(models):
    observed = models[1]                         # lengths 7 and 9 only
    got = observed.log_pseq_by_position_batch(["ACGTA", "ACGTACG"])
    want = _padded([observed.log_pseq_by_position(s) for s in ("ACGTA", "ACGTACG")])
    assert _same(got, want) and got[0, 4] == -math.inf


def test_the_batch_does_not_depend_on_the_thread_count(models):
    before = BEAM.threads()
    try:
        got = []
        for n in (1, 3):
            BEAM.set_threads(n)
            got.append(models[0].log_pseq_by_position_batch(PROBES * 5).tobytes())
    finally:
        BEAM.set_threads(before)
    assert got[0] == got[1]


def test_bad_batches_are_refused(models):
    m = models[0]
    assert m.log_pseq_by_position_batch([]).shape == (0, 0)
    with pytest.raises(TypeError, match="list of sequences"):
        m.log_pseq_by_position_batch("ACGTACG")
    with pytest.raises(InvalidSequence, match="sequence 1"):
        m.log_pseq_by_position_batch(["ACGTACG", "ACGXACG"])
    with pytest.raises(InvalidSequence, match="sequence 0"):
        m.log_pseq_by_position_batch([""])
    with pytest.raises(InvalidSequence):
        m.log_pseq_by_position_batch(["ACGTACGTACGTACGT"])
    with pytest.raises(TypeError):
        m.log_pseq_by_position_batch(["ACGTACG", 7])


# ── Many models ──────────────────────────────────────────────────

def test_each_slab_is_one_models_batch(models):
    got = BEAM.log_pseq_by_position_matrix(models, PROBES)
    assert got.shape == (len(models), len(PROBES), 9)
    for k, m in enumerate(models):
        assert _same(got[k], m.log_pseq_by_position_batch(PROBES))
    assert BEAM.log_pseq_by_position_matrix([], PROBES).shape == (0, len(PROBES), 9)
    assert BEAM.log_pseq_by_position_matrix(models, []).shape == (len(models), 0, 0)
    with pytest.raises(TypeError, match="list of models"):
        BEAM.log_pseq_by_position_matrix(models[0], PROBES)
    with pytest.raises(TypeError, match="BeamModel"):
        BEAM.log_pseq_by_position_matrix([models[0], "x"], PROBES)
    with pytest.raises(TypeError, match="list of sequences"):
        BEAM.log_pseq_by_position_matrix(models, "ACGTACG")


# ── The ratio ────────────────────────────────────────────────────

def test_the_ratio_is_the_difference_of_the_two_calls(models):
    a, b = models[0], models[2]
    for s in PROBES:
        got = a.log_pseq_ratio_by_position(b, s)
        assert got.shape == (len(s),)
        assert _same(got, a.log_pseq_by_position(s) - b.log_pseq_by_position(s))
        # Its sum is the log ratio of the two scores.
        assert got.sum() == pytest.approx(a.log_pseq(s) - b.log_pseq(s),
                                          rel=1e-11, abs=1e-11)
    got = a.log_pseq_ratio_by_position(b, PROBES)
    assert _same(got, a.log_pseq_by_position_batch(PROBES)
                 - b.log_pseq_by_position_batch(PROBES))
    assert got.shape == (len(PROBES), 9)


def test_the_ratio_refuses_what_cannot_be_compared(models):
    a = models[0]
    aa = BeamModel(["CASSLGQ", "CASSLGN"], alphabet="aa", order=2, max_length=12)
    with pytest.raises(TypeError, match="BeamModel"):
        a.log_pseq_ratio_by_position("ACGTACG", "ACGTACG")
    with pytest.raises(InvalidSequence):
        a.log_pseq_ratio_by_position(aa, "CASSLGQ")


def test_where_neither_model_can_score_the_ratio_is_nan(models):
    """A length neither model produces scores -inf at its last position under
    both, and the difference of two such is not a number."""
    kw = dict(alphabet="nt", order=2, max_length=12, lengths="observed")
    a = BeamModel(["ACGTACG", "ACGTACC"], **kw)
    b = BeamModel(["ACGTACG", "TCGTACC"], **kw)
    got = a.log_pseq_ratio_by_position(b, "ACGTA")
    assert math.isnan(got[-1]) and np.isfinite(got[:-1]).all()


# ── Regions ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small():
    rng = random.Random(17)
    seqs = _near(rng, "ACGTTGC", 10) + _near(rng, "ACGTTG", 8)
    return BeamModel(seqs, alphabet="nt", order=2, max_length=8)


def _enumerated(model, length):
    strings = ["".join(t) for t in itertools.product(SYMBOLS, repeat=length)]
    p = np.exp(model.log_pseq_batch(strings))
    return strings, p / p.sum()


@pytest.mark.parametrize("seq", ["ACGTTGC", "TTGACA", "ACNTTGC"])
def test_a_region_is_its_enumerated_probability(small, seq):
    L = len(seq)
    strings, p = _enumerated(small, L)

    def mass(spans):
        keep = np.array([all(t[a:b] == seq[a:b] for a, b in spans)
                         for t in strings])
        return float(p[keep].sum())
    for a, b in ((0, 2), (2, 5), (L - 2, L), (0, L), (3, 4)):
        assert small.log_pseq_region(seq, a, b) == pytest.approx(
            math.log(mass([(a, b)])), rel=1e-10)
        for c, d in ((0, 1), (1, 4), (L - 1, L)):
            want = math.log(mass([(a, b), (c, d)]) / mass([(c, d)]))
            assert small.log_pseq_region(seq, a, b, given=(c, d)) == \
                pytest.approx(want, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("seq", ["ACGTTGC", "TTGACA"])
def test_the_whole_is_a_region_and_the_rest_given_it(small, seq):
    L = len(seq)
    whole = small.log_pseq(seq) - small.log_length_prior(L)
    assert small.log_pseq_region(seq, 0, L) == pytest.approx(whole, rel=1e-11)
    for a, b in ((0, 3), (2, 5), (4, L)):
        region = small.log_pseq_region(seq, a, b)
        rest = small.log_pseq_region(seq, 0, L, given=(a, b))
        assert region + rest == pytest.approx(whole, rel=1e-11)
        assert region >= whole and rest <= 0.0
        # Given itself, a region is certain.
        assert small.log_pseq_region(seq, a, b, given=(a, b)) == 0.0


def test_a_region_reads_only_its_own_residues(small):
    assert small.log_pseq_region("ACGTTGC", 2, 5) == \
        small.log_pseq_region("TTGTTAA", 2, 5)
    assert small.log_pseq_region("ACGTTGC", 2, 5, given=(0, 1)) == \
        small.log_pseq_region("ATGTTAA", 2, 5, given=(0, 1))


def test_bad_regions_are_refused(small):
    for a, b in ((-1, 3), (3, 3), (4, 2), (0, 8), (7, 9)):
        with pytest.raises(ValueError, match="region"):
            small.log_pseq_region("ACGTTGC", a, b)
    with pytest.raises(ValueError, match="given"):
        small.log_pseq_region("ACGTTGC", 0, 3, given=(5, 9))
    with pytest.raises(TypeError):
        small.log_pseq_region(["ACGTTGC"], 0, 3)
    with pytest.raises(InvalidSequence):
        small.log_pseq_region("ACGXTGC", 0, 3)
    with pytest.raises(InvalidSequence):
        small.log_pseq_region("", 0, 1)


def test_a_length_the_model_lacks_has_no_region_to_score():
    m = BeamModel(["ACGTTGC", "ACGTTGA"], alphabet="nt", order=2, max_length=8,
                  lengths="observed")
    assert math.isfinite(m.log_pseq_region("ACGTTGC", 0, 3))
    with pytest.raises(ValueError, match="length 6"):
        m.log_pseq_region("ACGTTG", 0, 3)
