"""The cross-model null: one model's surprisal under another model's draws.

``A.calibrate()`` is the law of ``-ln P_A(s)`` for ``s`` drawn from ``A``.
``A.calibrate_against(B)`` is the law of the same quantity for ``s`` drawn from
``B``: how well a sequence of ``B`` scores under ``A``. It is held here to

* ``A.calibrate()`` when ``B`` is ``A``, bit for bit;
* the enumerated law on models small enough to enumerate: the mean to
  rounding, and the tail to the grid's stated resolution;
* a large sample drawn from ``B`` and scored under ``A``.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from BEAM import BeamModel

NT = "ACGT"
SYMBOLS = "ACGTN"


def _near(rng, root, n, mut):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


@pytest.fixture(scope="module")
def pair():
    """A tight family and a broad background, short enough to enumerate."""
    rng = random.Random(5)
    kw = dict(alphabet="nt", order=2, max_length=8)
    root = "ACGTTGCA"
    family = BeamModel(_near(rng, root[:6], 12, 0.05)
                       + _near(rng, root[:7], 9, 0.05), **kw)
    background = BeamModel(
        ["".join(rng.choice(NT) for _ in range(rng.choice((5, 6, 7))))
         for _ in range(300)], **kw)
    return family, background


def _enumerated(scored, source, length):
    """Every string of one length: its surprisal under `scored` and its
    probability under `source` given the length."""
    strings = ["".join(t) for t in itertools.product(SYMBOLS, repeat=length)]
    u = -scored.log_pseq_batch(strings)
    p = np.exp(source.log_pseq_batch(strings))
    return u, p / p.sum()


def _pmf(cal, length):
    sf = cal.survival[length]
    return sf - np.append(sf[1:], 0.0)


# ── A model against itself ───────────────────────────────────────

def test_a_model_against_itself_is_its_own_calibration(pair):
    family, _ = pair
    own = family.calibrate(bins=256)
    for source in (family, family.copy()):
        cross = family.calibrate_against(source, bins=256)
        assert cross.lengths == own.lengths
        assert cross.spacing == own.spacing
        assert cross.surprisal.tobytes() == own.surprisal.tobytes()
        assert cross.prior == own.prior
        for L in own.lengths:
            assert cross.survival[L].tobytes() == own.survival[L].tobytes()


def test_the_grid_grows_with_the_longest_sequence():
    """A grid's first ``max_length + 9`` bins are headroom, so a fixed 512
    would leave a long model a handful of wide bins to resolve a tail with.
    The default is sixteen bins a residue, and never fewer than 512."""
    short = BeamModel(["ACGTTGCA", "ACGTTGCC"], alphabet="nt", order=2, max_length=8)
    assert short.calibrate_against(short).surprisal.size == 512
    rng = random.Random(2)
    kw = dict(alphabet="nt", order=2, max_length=60, lengths="observed")
    root = "".join(rng.choice(NT) for _ in range(60))
    long_a = BeamModel(_near(rng, root, 8, 0.05), **kw)
    long_b = BeamModel(["".join(rng.choice(NT) for _ in range(60)) for _ in range(40)], **kw)
    null = long_a.calibrate_against(long_b)
    assert null.surprisal.size == 960
    assert null.survival[60].tobytes() == \
        long_a.calibrate_against(long_b, bins=960).survival[60].tobytes()


def test_the_cross_null_does_not_depend_on_the_thread_count(pair):
    import BEAM
    family, background = pair
    before = BEAM.threads()
    try:
        got = []
        for n in (1, 3):
            BEAM.set_threads(n)
            cal = family.calibrate_against(background, bins=256)
            got.append(b"".join(cal.survival[L].tobytes() for L in cal.lengths))
    finally:
        BEAM.set_threads(before)
    assert got[0] == got[1]


# ── Against enumeration ──────────────────────────────────────────

@pytest.mark.parametrize("length", [5, 6, 7])
def test_the_mean_is_the_enumerated_mean(pair, length):
    """Linear splitting keeps every sequence's mean position, so the grid's
    mean is the exact mean and not an estimate of it."""
    family, background = pair
    cal = family.calibrate_against(background, bins=1024)
    u, p = _enumerated(family, background, length)
    assert np.all(np.isfinite(u))
    grid_mean = float(np.dot(_pmf(cal, length), cal.surprisal))
    assert grid_mean == pytest.approx(float(np.dot(p, u)), rel=1e-11)


@pytest.mark.parametrize("length", [5, 6, 7])
def test_both_tails_are_exact_to_the_stated_resolution(pair, length):
    """A sequence's mass lands within ``length + 1`` bins of its surprisal --
    one split per residue and one at the end -- so the grid's tail at ``u``
    lies between the exact tail a little below ``u`` and a little above it.
    No mass is invented and none is lost, at any depth of the tail."""
    family, background = pair
    cal = family.calibrate_against(background, bins=4096)
    u, p = _enumerated(family, background, length)
    order = np.argsort(u)
    u, cdf = u[order], np.cumsum(p[order])
    slack = (length + 2) * cal.spacing

    def exact_lower(x):                       # P(U <= x), enumerated
        k = np.searchsorted(u, x, side="right")
        return cdf[k - 1] if k else 0.0

    for x in np.quantile(u, [0.0, 1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.999, 1.0]):
        lower = cal.pvalue(length, x, tail="lower")
        upper = cal.pvalue(length, x)
        assert exact_lower(x - slack) * (1 - 1e-9) <= lower
        assert lower <= exact_lower(x + slack) * (1 + 1e-9)
        assert 1.0 - exact_lower(x + slack) - 1e-9 <= upper
        assert upper <= 1.0 - exact_lower(x - slack) + 1e-9


def test_the_lower_tail_is_summed_from_below():
    """What matters is how often a background sequence scores as WELL as a
    family member, which is a very small number. It is the sum of the bins
    below the score, not one minus the bins above it, so it is not lost to
    rounding against 1."""
    rng = random.Random(9)
    length = 30
    kw = dict(alphabet="nt", order=2, max_length=length, lengths="observed")
    root = "".join(rng.choice(NT) for _ in range(length))
    family = BeamModel(_near(rng, root, 12, 0.03), **kw)
    background = BeamModel(["".join(rng.choice(NT) for _ in range(length))
                            for _ in range(300)], **kw)
    cal = family.calibrate_against(background, bins=2048)
    slack = (length + 2) * cal.spacing
    u_root = -family.log_pseq(root)
    lower = cal.pvalue(length, u_root + slack, tail="lower")
    # At least the root itself scores this well, and it is one sequence of a
    # background that spreads over 4**30 of them.
    assert math.exp(background.log_pseq(root)) <= lower < 1e-9
    assert cal.pvalue(length, u_root + slack) == 1.0     # 1 - lower is gone
    low = cal.lower[length]
    assert np.all(np.diff(low) >= 0.0) and low[-1] == pytest.approx(1.0, rel=1e-12)
    first = int(np.argmax(low > 0.0))
    assert 0.0 < low[first] < 1e-12


# ── Against a sample ─────────────────────────────────────────────

def test_the_mean_matches_a_large_sample(pair):
    family, background = pair
    length = 6
    cal = family.calibrate_against(background, bins=1024)
    draws = background.sample(40000, length=length, seed=11)
    u = -family.log_pseq_batch(draws)
    grid_mean = float(np.dot(_pmf(cal, length), cal.surprisal))
    assert abs(u.mean() - grid_mean) < 5 * u.std() / math.sqrt(len(u))
    # And the tail: the fraction of draws scoring at least this well.
    x = float(np.quantile(u, 0.05))
    slack = (length + 2) * cal.spacing
    assert (cal.pvalue(length, x - slack, tail="lower") - 0.01
            <= np.mean(u <= x)
            <= cal.pvalue(length, x + slack, tail="lower") + 0.01)


# ── scale_score ──────────────────────────────────────────────────

def test_scale_score_reads_either_tail(pair):
    family, background = pair
    cal = family.calibrate_against(background, bins=512)
    seqs = ["ACGTTG", "ACGTTGC", "TTTTTT"]
    u = -family.log_pseq_batch(seqs)
    low = family.scale_score(seqs, cal, tail="lower")
    for s, v, got in zip(seqs, u, low):
        assert got == pytest.approx(
            -math.log10(cal.pvalue(len(s), float(v), tail="lower")), rel=1e-14)
    assert family.scale_score(seqs[0], cal, tail="lower") == low[0]
    up = family.scale_score(seqs, cal)
    assert up.tobytes() == family.scale_score(seqs, cal, tail="upper").tobytes()
    # A family member is unusual for the background on the low side, and a
    # background sequence is not.
    assert low[0] > 2.0 > low[2]


def test_the_default_calibration_also_carries_its_lower_tail(pair):
    family, _ = pair
    cal = family.calibrate(bins=256)
    for L in cal.lengths:
        pmf = _pmf(cal, L)
        assert cal.lower[L][-1] == pytest.approx(1.0, rel=1e-12)
        assert np.allclose(cal.lower[L], np.cumsum(pmf), rtol=1e-9, atol=1e-300)


# ── Refusals ─────────────────────────────────────────────────────

def test_a_source_of_another_shape_is_refused(pair):
    family, _ = pair
    seqs = ["ACGTTG", "ACGTTC", "ACGATG"]
    for other in (BeamModel(seqs, alphabet="nt", order=3, max_length=8),
                  BeamModel(seqs, alphabet="nt", order=2, max_length=9),
                  BeamModel(["CASSLG", "CASSLA"], alphabet="aa", order=2,
                            max_length=8)):
        with pytest.raises(ValueError, match="same alphabet, order and "
                                             "max_length"):
            family.calibrate_against(other)
    with pytest.raises(TypeError, match="BeamModel"):
        family.calibrate_against("ACGT")


def test_no_shared_length_is_refused():
    kw = dict(alphabet="nt", order=2, max_length=8, lengths="observed")
    a = BeamModel(["ACGTTG", "ACGTTC"], **kw)
    b = BeamModel(["ACGTTGA", "ACGTTCA"], **kw)
    with pytest.raises(ValueError, match="no length"):
        a.calibrate_against(b)


def test_an_unknown_tail_is_refused(pair):
    family, background = pair
    cal = family.calibrate_against(background, bins=256)
    with pytest.raises(ValueError, match="tail"):
        cal.pvalue(6, 3.0, tail="both")
    with pytest.raises(ValueError, match="tail"):
        family.scale_score("ACGTTG", cal, tail="low")
    with pytest.raises(ValueError, match="robust"):
        family.scale_score("ACGTTG", cal, method="robust", tail="lower")


# ── The bracket around a tail ────────────────────────────────────

def _exact_tails(u, p):
    """P(U <= x) and P(U >= x) by enumeration, as functions of x."""
    order = np.argsort(u)
    us, ps = u[order], p[order]
    below = np.cumsum(ps)
    above = np.cumsum(ps[::-1])[::-1]

    def lower(x):
        k = np.searchsorted(us, x, side="right")
        return float(below[k - 1]) if k else 0.0

    def upper(x):
        k = np.searchsorted(us, x, side="left")
        return float(above[k]) if k < len(us) else 0.0
    return lower, upper


def _scores_to_try(u, spacing):
    """Every kind of place a score can fall: on a sequence's own score, just
    either side of it, between two, on a bin edge, and off both ends."""
    picked = np.unique(u)[:: max(1, len(np.unique(u)) // 60)]
    edges = np.arange(0.0, u.max() + 3 * spacing, spacing)[::7]
    return np.concatenate([picked, picked - 1e-9, picked + 1e-9,
                           picked + 0.37 * spacing, edges,
                           [u.min() - 5.0, u.max() + 5.0, -1.0, 0.0]])


@pytest.mark.parametrize("bins", [32, 256, 4096])
@pytest.mark.parametrize("length", [5, 6, 7])
def test_the_bracket_holds_the_true_tail_at_every_score(pair, length, bins):
    """``bounds=True`` returns the two ends of what the grid can say: the true
    tail is never below the first or above the second, on a coarse grid as on
    a fine one, for the cross-model null and for a model's own."""
    family, background = pair
    for cal, source in ((family.calibrate_against(background, bins=bins), background),
                        (family.calibrate(bins=bins), family)):
        u, p = _enumerated(family, source, length)
        lower, upper = _exact_tails(u, p)
        for x in _scores_to_try(u, cal.spacing):
            for tail, exact in (("lower", lower(x)), ("upper", upper(x))):
                low, high = cal.pvalue(length, float(x), tail=tail, bounds=True)
                point = cal.pvalue(length, float(x), tail=tail)
                assert 0.0 <= low <= high <= 1.0
                assert low <= exact * (1 + 1e-11) + 1e-15, (tail, x)
                assert exact <= high * (1 + 1e-11) + 1e-15, (tail, x)
                assert low <= point <= high


def test_the_bracket_is_length_plus_one_bins_to_either_side():
    """The rule itself, on a grid made by hand so every bin is told apart. A
    sequence's mass lies in the bins from ``k`` to ``k + length + 1`` with
    its surprisal between those two, so for a score in bin ``i``: everything
    at or below bin ``i - length - 1`` is certainly at or below the score,
    and nothing at or below the score lies above bin ``i + length + 1``.
    One bin tighter on either side and a sequence whose steps all fall just
    short of a whole bin escapes it, by an amount no enumeration would show."""
    from BEAM import Calibration
    n, length = 40, 3
    mass = np.arange(1.0, n + 1.0)
    mass /= mass.sum()
    cal = Calibration(surprisal=np.arange(n) * 0.5, spacing=0.5,
                      survival={length: np.cumsum(mass[::-1])[::-1]},
                      lower={length: np.cumsum(mass)})
    # A probability is never reported above 1, so the hand-made sums are
    # read the same way.
    low_tail = np.minimum(cal.lower[length], 1.0)
    sf = np.minimum(cal.survival[length], 1.0)
    for i in (0, 3, 4, 5, 20, 34, 35, 36, 39):
        inside, on_edge = (i + 0.3) * 0.5, i * 0.5
        for x in (inside, on_edge):
            low, high = cal.pvalue(length, x, tail="lower", bounds=True)
            assert low == (low_tail[i - 4] if i >= 4 else 0.0)
            assert high == low_tail[min(i + 4, n - 1)]
        # The upper tail: bins at or above ceil + length + 1 are certainly
        # at or above the score, and nothing at or above it lies below bin
        # floor - length.
        low, high = cal.pvalue(length, inside, bounds=True)
        assert low == (sf[i + 5] if i + 5 < n else 0.0)
        assert high == sf[max(i - 3, 0)]
        low, high = cal.pvalue(length, on_edge, bounds=True)
        assert low == (sf[i + 4] if i + 4 < n else 0.0)
        assert high == sf[max(i - 3, 0)]


def test_the_bracket_closes_as_the_grid_is_refined(pair):
    family, background = pair
    u, _ = _enumerated(family, background, 7)
    x = float(np.quantile(u, 0.3))                # well inside the distribution
    widths = []
    for bins in (64, 512, 4096, 32768):
        low, high = family.calibrate_against(background, bins=bins).pvalue(
            7, x, tail="lower", bounds=True)
        assert high > 0.0
        widths.append(math.log(high) - math.log(low) if low > 0 else math.inf)
    assert widths[0] > widths[1] > widths[2] > widths[3]
    assert widths[3] < 0.05
    # At the best score there is nothing below to bound it with: the low
    # end is zero, and the high end is what there is to act on.
    low, high = family.calibrate_against(background, bins=512).pvalue(
        7, float(u.min()), tail="lower", bounds=True)
    assert low == 0.0 < high < 1e-2


def test_the_bracket_takes_arrays_and_knows_what_it_cannot_say(pair):
    family, background = pair
    cal = family.calibrate_against(background, bins=256)
    xs = np.array([3.0, 9.0, 20.0, math.inf])
    low, high = cal.pvalue(6, xs, tail="lower", bounds=True)
    assert low.shape == high.shape == xs.shape
    for k, x in enumerate(xs):
        a, b = cal.pvalue(6, float(x), tail="lower", bounds=True)
        assert (low[k], high[k]) == (a, b)
    assert (low[-1], high[-1]) == (1.0, 1.0)      # everything scores below infinity
    # A length the null does not cover: nothing is known, and it says so.
    assert cal.pvalue(3_000, 5.0, tail="lower", bounds=True) == (0.0, 1.0)
    assert cal.pvalue(3_000, 5.0, bounds=True) == (0.0, 1.0)


def test_scale_score_returns_the_bracket_as_scores(pair):
    """The safe end for "is this score too good to be a draw from the
    source" is the LOW score: the largest the probability could be."""
    family, background = pair
    cal = family.calibrate_against(background, bins=1024)
    seqs = ["ACGTTG", "ACGTTGC", "TTTTTT"]
    low, high = family.scale_score(seqs, cal, tail="lower", bounds=True)
    point = family.scale_score(seqs, cal, tail="lower")
    assert np.all(low <= point) and np.all(point <= high)
    for s, a, b in zip(seqs, low, high):
        p_low, p_high = cal.pvalue(len(s), float(-family.log_pseq(s)),
                                   tail="lower", bounds=True)
        assert a == pytest.approx(-math.log10(p_high), rel=1e-14)
        assert b == (math.inf if p_low == 0.0
                     else pytest.approx(-math.log10(p_low), rel=1e-14))
    one = family.scale_score(seqs[0], cal, tail="lower", bounds=True)
    assert one == (low[0], high[0])
    up_low, up_high = family.scale_score(seqs, cal, bounds=True)
    up = family.scale_score(seqs, cal)
    assert np.all(up_low <= up) and np.all(up <= up_high)
    with pytest.raises(ValueError, match="robust"):
        family.scale_score(seqs, cal, method="robust", bounds=True)


# ── Whether the grid is fine enough ──────────────────────────────

def test_a_calibration_says_how_fine_its_grid_is():
    """Sixteen bins for every residue of ``max_length`` is the rule
    ``calibrate_against`` sizes its own grid by. ``calibrate`` keeps its 512,
    and its calibration says when that is not enough."""
    rng = random.Random(2)
    short = BeamModel(["ACGTTGCA", "ACGTTGCC"], alphabet="nt", order=2, max_length=8)
    cal = short.calibrate()
    assert (cal.bins, cal.max_length) == (512, 8)
    assert cal.bins_per_residue == 64.0 and cal.is_fine_grained
    assert cal.spacing == cal.surprisal[1] - cal.surprisal[0]
    assert cal.resolution(8) == 9 * cal.spacing

    kw = dict(alphabet="nt", order=2, max_length=60, lengths="observed")
    root = "".join(rng.choice(NT) for _ in range(60))
    long_model = BeamModel(_near(rng, root, 8, 0.05), **kw)
    coarse = long_model.calibrate()                       # 512 bins, as ever
    assert coarse.bins == 512 and coarse.bins_per_residue == pytest.approx(512 / 60)
    assert not coarse.is_fine_grained
    assert long_model.calibrate(bins=960).is_fine_grained
    assert long_model.calibrate_against(long_model.copy()).is_fine_grained
    # The coarse grid's bracket is wide in nats, and says so.
    assert coarse.resolution(60) > 4 * long_model.calibrate(bins=4096).resolution(60)


def test_a_calibration_made_by_hand_takes_its_longest_length():
    from BEAM import Calibration
    cal = Calibration(surprisal=np.arange(64) * 0.5, spacing=0.5,
                      survival={4: np.linspace(1.0, 0.0, 64)})
    assert cal.max_length == 4 and cal.bins_per_residue == 16.0
    assert cal.is_fine_grained
