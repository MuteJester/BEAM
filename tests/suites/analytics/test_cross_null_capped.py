"""``calibrate_against`` for a caller that reads the lower tail only.

Two opt-in keywords and a wrapper, each held to the slower path it replaces:

* ``max_surprisal=`` keeps the grid up to a cap. Every read at or below the
  cap is the uncapped call's at the same ``bins``;
* ``bound="upper"`` rounds every step down, so the lower tail it returns is
  never below the true one (by enumeration) and never above today's
  ``high``;
* both together are the rounded-down grid below the cap;
* ``lower_tail_against`` is those two in one call;
* without the keywords nothing is different.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel
from BEAM.analytics.calibration import Calibration, LowerTailCalibration

NT = "ACGT"
SYMBOLS = "ACGTN"
MAX_LENGTH = 7
# One ulp of the total: the uncapped call divides by the sum of every bin,
# the capped one by the source's prior of the length, which that sum equals.
ULPS = 1e-13


def _near(rng, root, n, mut):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


@pytest.fixture(scope="module")
def corpus():
    rng = random.Random(23)
    family = (_near(rng, "ACGTTGC", 10, 0.06) + _near(rng, "ACGTTG", 8, 0.06))
    background = ["".join(rng.choice(NT) for _ in range(rng.choice((5, 6, 7))))
                  for _ in range(200)]
    return family, background


def _model(seqs, order, **kw):
    return BeamModel(seqs, alphabet="nt", order=order, max_length=MAX_LENGTH, **kw)


def _strings(length):
    return ["".join(t) for t in itertools.product(SYMBOLS, repeat=length)]


def _true_lower_tail(model, source, length):
    """Sorted surprisals and the source's share at or below each."""
    strings = _strings(length)
    u = -model.log_pseq_batch(strings)
    p = np.exp(source.log_pseq_batch(strings))
    p /= p.sum()
    order = np.argsort(u)
    return u[order], np.cumsum(p[order])


def _exact(us, below, x):
    k = np.searchsorted(us, x, side="right")
    return float(below[k - 1]) if k else 0.0


def _scores(cap, spacing):
    """Scores up to and including the cap, on and off the bin edges."""
    grid = np.arange(0.0, cap, spacing * 0.37)
    return np.concatenate([grid, [cap, cap - 1e-12, 0.0, -1.0,
                                  math.floor(cap / spacing) * spacing]])


# ── Nothing existing is different ────────────────────────────────

def test_without_the_keywords_it_is_todays_calibration(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    cal = model.calibrate_against(source, bins=256)
    again = model.calibrate_against(source, bins=256, max_surprisal=None,
                                    bound=None)
    assert type(cal) is Calibration and type(again) is Calibration
    for L in cal.lengths:
        assert cal.lower[L].tobytes() == again.lower[L].tobytes()
        assert cal.survival[L].tobytes() == again.survival[L].tobytes()


def test_the_bins_total_the_sources_prior_of_the_length(corpus):
    # What the capped call divides by, held to what the uncapped one sums.
    family, background = corpus
    for order in (0, 1, 2, 3):
        model, source = _model(family, 3), _model(background, order)
        cal = model.calibrate_against(source, bins=256)
        for L in cal.lengths:
            assert cal.prior[L] == pytest.approx(
                math.exp(source.log_length_prior(L)), rel=1e-13)


# ── 1. The cap ───────────────────────────────────────────────────

@pytest.mark.parametrize("source_order", [0, 1, 3])
@pytest.mark.parametrize("bins", [128, 1024])
@pytest.mark.parametrize("cap", [0.9, 4.0, 7.3, 12.25])
def test_below_the_cap_it_is_the_uncapped_call(corpus, source_order, bins, cap):
    family, background = corpus
    model, source = _model(family, 3), _model(background, source_order)
    full = model.calibrate_against(source, bins=bins)
    capped = model.calibrate_against(source, bins=bins, max_surprisal=cap)
    assert isinstance(capped, LowerTailCalibration)
    assert capped.spacing == full.spacing
    assert capped.max_surprisal == cap and capped.bound is None
    assert capped.lengths == full.lengths
    assert capped.bins == full.bins and capped.kept_bins <= full.bins
    assert capped.is_fine_grained == full.is_fine_grained
    held = 0
    for L in full.lengths:
        u = _scores(cap, full.spacing)
        want = full.pvalue(L, u, tail="lower")
        got = capped.pvalue(L, u, tail="lower")
        np.testing.assert_allclose(got, want, rtol=ULPS, atol=0.0)
        w_low, w_high = full.pvalue(L, u, tail="lower", bounds=True)
        g_low, g_high = capped.pvalue(L, u, tail="lower", bounds=True)
        np.testing.assert_allclose(g_low, w_low, rtol=ULPS, atol=0.0)
        np.testing.assert_allclose(g_high, w_high, rtol=ULPS, atol=0.0)
        s_w = full.scale(L, u, tail="lower", bounds=True)
        s_g = capped.scale(L, u, tail="lower", bounds=True)
        np.testing.assert_allclose(s_g[0], s_w[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_g[1], s_w[1], rtol=1e-12, atol=1e-12)
        # One score, not an array.
        assert capped.pvalue(L, cap, tail="lower") == pytest.approx(
            full.pvalue(L, cap, tail="lower"), rel=ULPS)
        assert isinstance(capped.pvalue(L, cap, tail="lower"), float)
        held += int(np.any(want > 0))
    assert held or cap < 1.0


def test_a_small_cap_keeps_a_small_grid(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    full = model.calibrate_against(source, bins=4096)
    capped = model.calibrate_against(source, bins=4096, max_surprisal=3.0)
    assert capped.kept_bins < full.bins // 4
    # A cap above the whole grid keeps all of it.
    assert model.calibrate_against(source, bins=128,
                                   max_surprisal=1e9).kept_bins == 128


def test_above_the_cap_a_read_says_so(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    cap = 5.0
    capped = model.calibrate_against(source, bins=512, max_surprisal=cap)
    L = 6
    over = np.array([cap + 1e-9, cap + 3.0, 80.0])
    assert np.all(np.isnan(capped.pvalue(L, over, tail="lower")))
    assert math.isnan(capped.pvalue(L, cap + 1.0, tail="lower"))
    assert np.all(np.isnan(capped.scale(L, over, tail="lower")))
    # The bracket still holds there: at least the tail at the cap, at most 1.
    low, high = capped.pvalue(L, over, tail="lower", bounds=True)
    at_cap = capped.pvalue(L, cap, tail="lower", bounds=True)
    assert np.all(high == 1.0) and np.all(low == at_cap[0])
    # What the model cannot spell scores below nothing: every sequence does
    # at least as well, as in the uncapped call.
    assert capped.pvalue(L, math.inf, tail="lower") == 1.0
    assert capped.pvalue(L, math.inf, tail="lower", bounds=True) == (1.0, 1.0)
    # A length neither model has is not evidence of anything.
    assert capped.pvalue(40, 1.0, tail="lower") == 1.0
    assert capped.pvalue(40, 1.0, tail="lower", bounds=True) == (0.0, 1.0)


def test_it_holds_the_lower_tail_and_says_so_when_asked_for_more(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    capped = model.calibrate_against(source, bins=256, max_surprisal=5.0)
    # The tail it has is the default.
    assert capped.pvalue(6, 2.0) == capped.pvalue(6, 2.0, tail="lower")
    assert capped.scale(6, 2.0) == capped.scale(6, 2.0, tail="lower")
    with pytest.raises(ValueError, match="lower tail only"):
        capped.pvalue(6, 2.0, tail="upper")
    with pytest.raises(ValueError, match="lower tail only"):
        capped.scale(6, 2.0, tail="upper")
    with pytest.raises(ValueError, match="lower tail only"):
        capped.scale(6, 2.0, method="robust")
    with pytest.raises(ValueError, match="lower tail only"):
        model.scale_score("ACGTTG", capped)            # the upper tail
    for ask in (lambda: capped.quantile(6, 0.5), lambda: capped.median(6),
                lambda: capped.iqr(6), lambda: capped.pooled_survival,
                lambda: capped.resolution_floor):
        with pytest.raises(ValueError, match="lower tail only"):
            ask()
    assert "max_surprisal=5" in repr(capped)
    # scale_score reads it like any calibration.
    s = "ACGTTG"
    assert model.scale_score(s, capped, tail="lower") == pytest.approx(
        capped.scale(6, -model.log_pseq(s), tail="lower"))


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, "3", True])
def test_a_cap_that_is_no_score_is_refused(corpus, bad):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    with pytest.raises((ValueError, TypeError), match="max_surprisal"):
        model.calibrate_against(source, max_surprisal=bad)


@pytest.mark.parametrize("bad", ["lower", "both", 1, True])
def test_an_unknown_bound_is_refused(corpus, bad):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    with pytest.raises(ValueError, match="bound"):
        model.calibrate_against(source, bound=bad)


# ── 2. Rounding down ─────────────────────────────────────────────

@pytest.mark.parametrize("source_order", [0, 1, 2, 3])
@pytest.mark.parametrize("length", [5, 6, 7])
def test_the_bound_is_never_below_the_true_tail_or_above_todays_high(
        corpus, source_order, length):
    family, background = corpus
    model, source = _model(family, 3), _model(background, source_order)
    us, below = _true_lower_tail(model, source, length)
    closer = 0
    for bins in (64, 1024):
        split = model.calibrate_against(source, bins=bins)
        one = model.calibrate_against(source, bins=bins, bound="upper")
        assert isinstance(one, LowerTailCalibration)
        assert one.bound == "upper" and one.max_surprisal == math.inf
        assert one.spacing == split.spacing and one.kept_bins == bins
        picked = np.unique(us)[:: max(1, len(us) // 120)]
        xs = np.concatenate([picked, picked + 1e-9, picked - 1e-9,
                             picked + 0.4 * one.spacing,
                             [us.min() - 3.0, us.max() + 3.0]])
        got = one.pvalue(length, xs, tail="lower")
        low, high = one.pvalue(length, xs, tail="lower", bounds=True)
        _, todays_high = split.pvalue(length, xs, tail="lower", bounds=True)
        todays_low, _ = split.pvalue(length, xs, tail="lower", bounds=True)
        for i, x in enumerate(xs):
            exact = _exact(us, below, x)
            assert got[i] >= exact * (1 - 1e-11) - 1e-15       # a true bound
            assert got[i] <= todays_high[i] * (1 + 1e-11) + 1e-15
            assert high[i] == got[i]                 # the bound IS the high end
            assert low[i] <= exact * (1 + 1e-11) + 1e-15
            assert low[i] >= todays_low[i] * (1 - 1e-11) - 1e-15
        closer += int(np.sum(got < todays_high * (1 - 1e-6)))
        assert np.all((got >= 0.0) & (got <= 1.0))
    assert closer > 20              # tighter than today's, not only as tight


def test_which_bins_a_read_takes_on_a_grid_made_by_hand():
    # The enumerated models never put a sequence within a bin of an edge, so
    # they cannot tell a read from the read one bin over. This grid can.
    spacing, length = 0.5, 2                       # the bracket reaches 3 bins
    mass = np.array([0.0, 0.1, 0.0, 0.2, 0.05, 0.0, 0.3, 0.05, 0.0, 0.1, 0.2, 0.0])
    cum = np.cumsum(mass)
    n = len(mass)

    def made(bound, cap=None, kept=n):
        return LowerTailCalibration(
            surprisal=np.arange(kept) * spacing, spacing=spacing,
            lower={length: cum[:kept]}, prior={length: 1.0}, max_length=4,
            bins=n, max_surprisal=cap, bound=bound)

    def at(j):
        return float(cum[j]) if j >= 0 else 0.0

    one, split = made("upper"), made(None)
    for j in range(n):
        for u in ((j + 0.3) * spacing, j * spacing, (j + 1) * spacing - 1e-9):
            # Rounded down: the bound is the bins up to the score's own.
            assert one.pvalue(length, u) == at(j)
            assert one.pvalue(length, u, bounds=True) == (at(j - 3), at(j))
            # Split: the same read, and a bracket three bins either side.
            assert split.pvalue(length, u) == at(j)
            assert split.pvalue(length, u, bounds=True) == (
                at(j - 3), at(min(j + 3, n - 1)))
    # A cap at 2.2 nats is in bin 4; the split grid keeps three bins more.
    for cal in (made("upper", 2.2, 5), made(None, 2.2, 8)):
        assert cal.pvalue(length, 2.2) == at(4)
        assert cal.pvalue(length, 2.2, bounds=True)[0] == at(1)
        low, high = cal.pvalue(length, 2.3, bounds=True)
        assert (low, high) == (at(1), 1.0)
    assert made("upper", 2.2, 5).pvalue(length, 2.3) == 1.0
    assert math.isnan(made(None, 2.2, 8).pvalue(length, 2.3))
    assert made(None, 2.2, 8).pvalue(length, 2.2, bounds=True)[1] == at(7)
    with pytest.raises(ValueError, match="bound"):
        made("lower")


def test_the_bound_reads_as_a_score_too(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    one = model.calibrate_against(source, bins=512, bound="upper")
    s = "ACGTTG"
    u = -model.log_pseq(s)
    p = one.pvalue(6, u, tail="lower")
    assert one.scale(6, u, tail="lower") == pytest.approx(-math.log10(p))
    assert model.scale_score(s, one, tail="lower") == pytest.approx(-math.log10(p))
    low, high = model.scale_score(s, one, tail="lower", bounds=True)
    assert low == pytest.approx(-math.log10(p)) and high >= low


# ── 3. Both ──────────────────────────────────────────────────────

@pytest.mark.parametrize("source_order", [0, 1])
@pytest.mark.parametrize("cap", [1.5, 6.0, 12.25])
def test_capped_and_rounded_down_is_the_rounded_down_grid_below_the_cap(
        corpus, source_order, cap):
    family, background = corpus
    model, source = _model(family, 3), _model(background, source_order)
    one = model.calibrate_against(source, bins=1024, bound="upper")
    both = model.calibrate_against(source, bins=1024, bound="upper",
                                   max_surprisal=cap)
    assert both.kept_bins < one.kept_bins
    for L in one.lengths:
        u = _scores(cap, one.spacing)
        # The same division by the same total: these are equal to the bit.
        assert np.array_equal(both.pvalue(L, u, tail="lower"),
                              one.pvalue(L, u, tail="lower"))
        a, b = both.pvalue(L, u, tail="lower", bounds=True)
        c, d = one.pvalue(L, u, tail="lower", bounds=True)
        assert np.array_equal(a, c) and np.array_equal(b, d)
    # Above the cap the bound that is always true: 1.
    assert both.pvalue(6, cap + 0.5, tail="lower") == 1.0
    assert both.pvalue(6, cap + 0.5, tail="lower", bounds=True)[1] == 1.0


def test_the_capped_null_does_not_depend_on_the_thread_count(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    before = BEAM.threads()
    try:
        got = []
        for n in (1, 3):
            BEAM.set_threads(n)
            for kw in (dict(max_surprisal=6.0),
                       dict(max_surprisal=6.0, bound="upper")):
                cal = model.calibrate_against(source, bins=512, **kw)
                got.append(b"".join(cal.lower[L].tobytes() for L in cal.lengths))
    finally:
        BEAM.set_threads(before)
    assert got[0] == got[2] and got[1] == got[3]


# ── 5. One call for given scores ─────────────────────────────────

def test_lower_tail_against_is_the_two_keywords_in_one_call(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    L = 6
    scores = np.array([2.0, 0.4, 6.5, 3.3])
    got = model.lower_tail_against(source, L, scores, bins=1024)
    want = model.calibrate_against(
        source, bins=1024, bound="upper",
        max_surprisal=6.5).pvalue(L, scores, tail="lower")
    assert np.array_equal(got, want)
    assert got.shape == scores.shape and np.all(np.isfinite(got))
    # One score in, one number out.
    one = model.lower_tail_against(source, L, 2.0, bins=1024)
    assert isinstance(one, float)
    assert one == model.calibrate_against(
        source, bins=1024, bound="upper",
        max_surprisal=2.0).pvalue(L, 2.0, tail="lower")
    # A cap of the caller's: scores above it get the bound that is always true.
    capped = model.lower_tail_against(source, L, scores, bins=1024,
                                      max_surprisal=3.0)
    assert capped[2] == 1.0 and capped[3] == 1.0
    assert capped[0] == got[0] and capped[1] == got[1]
    # The default grid is calibrate_against's.
    assert np.array_equal(
        model.lower_tail_against(source, L, scores),
        model.calibrate_against(source, bound="upper", max_surprisal=6.5)
        .pvalue(L, scores, tail="lower"))


def test_lower_tail_against_bounds_the_true_tail(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 1)
    L = 6
    us, below = _true_lower_tail(model, source, L)
    xs = np.unique(us)[::40]
    got = model.lower_tail_against(source, L, xs, bins=2048)
    for x, g in zip(xs, got):
        assert g >= _exact(us, below, x) * (1 - 1e-11)


def test_lower_tail_against_handles_scores_at_the_edges(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    L = 6
    got = model.lower_tail_against(source, L, [math.inf, -1.0, 0.0, 2.0])
    assert got[0] == 1.0 and got[1] == 0.0 and got[2] == 0.0 and 0 < got[3] < 1
    assert model.lower_tail_against(source, L, math.inf) == 1.0
    assert model.lower_tail_against(source, L, []).shape == (0,)
    with pytest.raises(ValueError, match="length"):
        model.lower_tail_against(source, 40, [1.0])
    with pytest.raises(ValueError, match="scores"):
        model.lower_tail_against(source, L, [1.0, math.nan])
    observed = _model(family, 3, lengths="observed")
    with pytest.raises(ValueError, match="length"):
        observed.lower_tail_against(_model(background, 0), 5, [1.0])
    with pytest.raises(TypeError, match="source"):
        model.lower_tail_against("ACGT", L, [1.0])
    with pytest.raises(ValueError, match="order"):
        _model(family, 2).lower_tail_against(_model(background, 3), L, [1.0])


def test_one_length_per_model_is_the_intended_use(corpus):
    family, background = corpus
    members = [s for s in family if len(s) == 7]
    model = _model(members, 3, lengths="observed", alpha=1.0)
    source = _model([s for s in background if len(s) == 7], 0,
                    lengths="observed")
    u = -model.log_pseq_batch(members)
    full = model.calibrate_against(source, bins=2048)
    got = model.lower_tail_against(source, 7, u, bins=2048)
    _, high = full.pvalue(7, u, tail="lower", bounds=True)
    assert np.all(got <= high * (1 + 1e-11))
    us, below = _true_lower_tail(model, source, 7)
    for x, g in zip(u, got):
        assert g >= _exact(us, below, x) * (1 - 1e-11)
