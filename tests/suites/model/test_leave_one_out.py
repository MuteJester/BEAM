"""``model.log_pseq_leave_one_out(sequences)``: each member scored by the
model without it.

Held to the long way, one member at a time:
``model.without([s], abundances=[a]).log_pseq(s)``.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from BEAM import BeamModel

NT = "ACGT"


def _near(rng, root, n, mut=0.1):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


def _family(seed=2, n=14, lengths=(15, 15, 17)):
    rng = random.Random(seed)
    seqs = []
    for L in lengths:
        seqs += _near(rng, "".join(rng.choice(NT) for _ in range(L)), n // len(lengths))
    abund = [float(rng.choice((1, 1, 2, 3))) for _ in seqs]
    return seqs, abund


def _long_way(model, seqs, abund):
    return np.array([model.without([s], abundances=[a]).log_pseq(s)
                     for s, a in zip(seqs, abund)])


@pytest.mark.parametrize("kw", [
    dict(order=2),
    dict(order=3, lengths="observed"),
    dict(order=2, alpha=1.0, alpha_length=2.0),
    dict(order=2, lengths="observed", alpha=[0.5, 1.0, 4.0], sparse=False),
])
def test_it_is_without_one_member_at_a_time(kw):
    seqs, abund = _family()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", max_length=20, **kw)
    got = m.log_pseq_leave_one_out(seqs, abundances=abund)
    assert got.dtype == np.float64 and got.shape == (len(seqs),)
    assert got.tobytes() == _long_way(m, seqs, abund).tobytes()
    assert np.all(np.isfinite(got)) or kw.get("lengths") == "observed"
    # A member is less likely without itself.
    assert np.all(got <= m.log_pseq_batch(seqs))


def test_abundances_default_to_one_each():
    seqs, _ = _family()
    m = BeamModel(seqs, alphabet="nt", order=2, max_length=20)
    got = m.log_pseq_leave_one_out(seqs)
    assert got.tobytes() == _long_way(m, seqs, [1.0] * len(seqs)).tobytes()
    assert got.tobytes() == m.log_pseq_leave_one_out(iter(seqs)).tobytes()


def test_part_of_a_members_abundance_can_be_removed():
    seqs, abund = _family()
    m = BeamModel(seqs, abundances=[a + 2.0 for a in abund], alphabet="nt",
                  order=2, max_length=20)
    got = m.log_pseq_leave_one_out(seqs[:5], abundances=[2.0] * 5)
    assert got.tobytes() == _long_way(m, seqs[:5], [2.0] * 5).tobytes()


def test_the_model_is_left_as_it_was():
    seqs, abund = _family()
    m = BeamModel(seqs, abundances=abund, alphabet="nt", order=2, max_length=20)
    before = (m.log_pseq_batch(seqs).tobytes(), m.n_observed, m.total_weight)
    m.log_pseq_leave_one_out(seqs, abundances=abund)
    assert (m.log_pseq_batch(seqs).tobytes(), m.n_observed, m.total_weight) == before


def test_the_only_member_of_its_length_is_scored_as_without_scores_it():
    seqs = ["ACGTACGTAC", "ACGTACGTAA", "ACGAACGTAC", "ACGTACGTACGT"]
    smoothed = BeamModel(seqs, alphabet="nt", order=2, max_length=14)
    observed = BeamModel(seqs, alphabet="nt", order=2, max_length=14,
                         lengths="observed")
    a = smoothed.log_pseq_leave_one_out(seqs)
    b = observed.log_pseq_leave_one_out(seqs)
    assert a.tobytes() == _long_way(smoothed, seqs, [1.0] * 4).tobytes()
    assert math.isfinite(a[3])
    assert b[3] == -math.inf and np.all(np.isfinite(b[:3]))


def test_a_member_whose_removal_empties_the_model_is_nan():
    """`without` refuses to return an empty model. A model with nothing in it
    assigns no probability, high or low, so the score is not a number."""
    one = BeamModel(["ACGTACGTAC"], alphabet="nt", order=2, max_length=14)
    with pytest.raises(ValueError, match="empty"):
        one.without(["ACGTACGTAC"])
    got = one.log_pseq_leave_one_out(["ACGTACGTAC"])
    assert got.shape == (1,) and math.isnan(got[0])
    # In a model of several, removing everything at once is not asked for:
    # each member leaves the others behind.
    two = BeamModel(["ACGTACGTAC", "ACGTACGTAA"], alphabet="nt", order=2,
                    max_length=14)
    assert np.all(np.isfinite(two.log_pseq_leave_one_out(
        ["ACGTACGTAC", "ACGTACGTAA"])))


def test_an_empty_list_is_an_empty_array():
    m = BeamModel(["ACGTACGTAC", "ACGTACGTAA"], alphabet="nt", order=2,
                  max_length=14)
    got = m.log_pseq_leave_one_out([])
    assert got.shape == (0,) and got.dtype == np.float64


def test_bad_input_is_refused():
    m = BeamModel(["ACGTACGTAC", "ACGTACGTAA"], alphabet="nt", order=2,
                  max_length=14)
    with pytest.raises(TypeError, match="list of sequences"):
        m.log_pseq_leave_one_out("ACGTACGTAC")
    with pytest.raises(ValueError, match="abundances"):
        m.log_pseq_leave_one_out(["ACGTACGTAC"], abundances=[1.0, 2.0])
    with pytest.raises(ValueError):
        m.log_pseq_leave_one_out(["ACGTACGTAC", "ACGTXCGTAC"])
    with pytest.raises(ValueError):
        m.log_pseq_leave_one_out(["ACGTACGTAC"], abundances=[0.0])
