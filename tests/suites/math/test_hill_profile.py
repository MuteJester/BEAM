"""Many Mellin orders in one pass, and the Hill profile built on it.

`log_mellin_many` is held to `log_mellin` bit for bit, because making it faster
is its only reason to exist. `hill_profile` is held to `hill_numbers` to
machine precision and no closer, because `hill_number` reaches the same sum
through a different sweep that rounds differently; its two corners, `q = 0`
and `q = 1`, take `hill_number`'s own routes and are held to it exactly.
"""
from __future__ import annotations

import math

import os

import numpy as np
import pytest

from BEAM import BeamModel, memory_budget, set_memory_budget, set_threads
from BEAM.errors import BeamTypeError, BeamValueError

from _engineering.corpora import make_corpus, make_nt_corpus

ORDERS = np.round(np.arange(0.0, 3.0001, 0.1), 4)
STRESS = np.array([1e-3, 0.5, 0.99, 0.999, 1.001, 1.01, 1.5, 5.0, -0.5, -2.0])


def bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


@pytest.fixture(scope="module", params=["aa", "nt"])
def m(request):
    if request.param == "nt":
        s, a = make_nt_corpus(n=600)
        # max_length at the corpus's longest (33) rather than the nucleotide
        # default of 81: every length up to max_length is generated, so the
        # default would sweep 81 lengths to test what 33 test as well.
        return BeamModel(s, abundances=a, alphabet="nt", order=4,
                         max_length=33)
    s, a = make_corpus(n=600, seed=31, lo=6, hi=11)
    return BeamModel(s, abundances=a, order=2, max_length=12)


def _forget(m):
    """Make the next call sweep.

    A model remembers the length weights of the orders it has swept and
    answers them again without sweeping, so a test that holds one sweep to
    another has to ask a model that has forgotten: otherwise the second call
    reads what the first one left, and the comparison is of a number with
    itself. `drop_caches` forgets the frontiers as well; one entropy puts them
    back, under whatever budget is in force when this is called, so that a
    budget set afterwards is the sweep's alone as it was before.
    """
    m.drop_caches()
    m.entropy()


def test_log_mellin_many_is_log_mellin_bit_for_bit(m):
    qs = np.concatenate([ORDERS, STRESS])
    want = np.array([m.log_mellin(q) for q in qs])
    _forget(m)
    assert (bits(m.log_mellin_many(qs)) == bits(want)).all()


def _real_sweep_bytes(S, R, A, Wp, threads):
    """`beam_jet_real_bytes` (internal/beam/dp.h), restated: what one sweep of
    Wp real orders holds, planes and per-thread scratch included."""
    E = max(A * R, 256)
    d = 256 + 4 * Wp + E
    u = E + A + 1
    scratch = (d + (u + 1) // 2 + 7) // 8 * 8
    row = Wp + (8 if Wp >= 64 else 0)
    return (S * R * 8 + S * 8 + 2 * S * row * 8 + S + (S + 1) * 4
            + Wp * (9 * 8 + 4 + 1) + (S + 255) // 256 + threads * 8 * scratch)


def test_no_schedule_and_no_company_moves_a_bit(m):
    """One thread, a budget that cuts the orders into stretches of eight --
    on one thread and on all of them -- and the orders reversed: different
    paths through the driver, one set of bits."""
    qs = np.concatenate([ORDERS, STRESS])
    want = bits([m.log_mellin(q) for q in qs])
    S, R = m.n_states, (5 if m.config["alphabet"] == "nt" else 20)
    A = int(round(S ** (1.0 / m.config["order"])))
    got = {}
    old = memory_budget()
    try:
        _forget(m)
        set_threads(1)
        got["one thread"] = m.log_mellin_many(qs)
        _forget(m)
        # One vector of orders a stretch, so the list is cut into stretches.
        set_memory_budget(_real_sweep_bytes(S, R, A, 8, 1))
        got["stretches of eight, one thread"] = m.log_mellin_many(qs)
        set_memory_budget(old)
        _forget(m)
        set_threads(0)
        set_memory_budget(_real_sweep_bytes(S, R, A, 8, os.cpu_count() or 1))
        got["stretches of eight"] = m.log_mellin_many(qs)
    finally:
        set_threads(0)
        set_memory_budget(old)
    _forget(m)
    got["reversed"] = m.log_mellin_many(qs[::-1])[::-1]
    for how, v in got.items():
        assert (bits(v) == want).all(), how


def test_hill_profile_agrees_with_hill_numbers_to_machine_precision(m):
    """1e-12 relative, on the default grid and on every order at least 0.01
    from 1. Measured worst on the default grid: 1.4e-14."""
    qs = np.concatenate([ORDERS, STRESS[np.abs(STRESS - 1.0) >= 0.01]])
    hp, hn = m.hill_profile(qs), m.hill_numbers(qs)
    assert np.max(np.abs(hp - hn) / np.abs(hn)) <= 1e-12


def test_near_one_the_difference_is_conditioning_not_disagreement(m):
    """Within 1e-3 of q = 1 the RELATIVE difference in D is no longer at
    machine precision -- 4.4e-13 measured at q = 1.001 on both fixtures, thirty
    times the worst elsewhere, and 1.33e-12 on an earlier fixture -- and this
    test does not pretend otherwise. D = exp(ln M / (1 - q)) multiplies any
    rounding in ln M by 1 / |1 - q|, a thousand here, and both routes pay it.
    What the two actually disagree on, ln M itself, stays at a few units in
    the last place, which is what this asserts."""
    qs = np.concatenate([ORDERS, STRESS])
    hp, hn = m.hill_profile(qs), m.hill_numbers(qs)
    gen = (qs != 0.0) & (np.abs(qs - 1.0) >= 1e-12)
    d_ln_m = np.abs(np.log(hp[gen]) - np.log(hn[gen])) * np.abs(1.0 - qs[gen])
    assert d_ln_m.max() <= 1e-13


def test_the_corners_are_hill_number_bit_for_bit(m):
    qs = np.array([0.0, 1.0, 1.0 + 1e-13, 2.0])
    hp = m.hill_profile(qs)
    want = [m.hill_number(0.0), m.hill_number(1.0), m.hill_number(1.0 + 1e-13)]
    assert (bits(hp[:3]) == bits(want)).all()


def test_the_profile_is_non_increasing(m):
    h = m.hill_profile(ORDERS)
    assert np.all(np.diff(h) <= 1e-9 * h[:-1])


def test_orders_are_checked_before_anything_runs(m):
    assert m.log_mellin_many([]).shape == (0,)
    assert m.hill_profile([]).shape == (0,)
    with pytest.raises(BeamValueError):
        m.log_mellin_many([0.5, math.nan])
    with pytest.raises(BeamValueError):
        m.hill_profile([math.inf])
    with pytest.raises(BeamValueError):
        m.log_mellin_many(np.ones((2, 2)))
    with pytest.raises(BeamTypeError):
        m.log_mellin_many(2.0)
    with pytest.raises(BeamTypeError):
        m.hill_profile("0.5")
    # A generator is an iterable of orders like any other.
    assert m.hill_profile(q for q in (0.5, 2.0)).shape == (2,)


def test_the_callers_array_is_not_what_the_c_reads(m):
    """The facade hands the C a private copy, so the caller's array is left
    exactly as it was -- dtype, values and writeability."""
    qs = np.array([0.5, 2.0, 3.0], dtype=np.float32)
    before = qs.copy()
    m.log_mellin_many(qs)
    assert qs.dtype == np.float32 and (qs == before).all()


def test_entropy_base_is_keyword_only(model):
    """`base` is keyword-only, and must stay so.

    A delegating method written without the `*` would silently make
    `entropy(2.0)` legal, which widens the public API rather than preserving
    it. The recorded signature list would catch that too; this says it in
    the suite, where it is read.
    """
    # Matched, not bare: a bare TypeError here also passes for every
    # unrelated reason a call can raise one, which would make this test
    # claim more than it checks.
    with pytest.raises(TypeError, match="positional"):
        model.entropy(2.0)


def test_entropy_rejects_a_degenerate_base(model):
    """Base 1 would divide by log(1) = 0, and a non-positive base has no log."""
    for bad in (1.0, 0.0, -2.0):
        with pytest.raises(ValueError, match="base must be positive and not 1"):
            model.entropy(base=bad)
