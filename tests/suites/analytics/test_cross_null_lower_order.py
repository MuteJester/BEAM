"""``calibrate_against`` with a source of LOWER order than the model.

A lower-order model is a higher-order one whose conditionals ignore the
extra context, so the null it gives must be the one its distribution gives,
however that distribution is written. Held here to a slow way of getting the
same numbers that reads the source only through ``source.log_pseq``: every
sequence of a length is enumerated, its mass is placed on the grid by the
transport's own rule, and the masses are added up.

* the Calibration is that reference's, for sources of order 0, 1 and 2 --
  and for a source of the model's own order, which is how the reference
  itself is checked;
* the true tail lies inside the bracket at every score tried;
* the mean matches a large sample drawn from the source;
* a source of a HIGHER order is refused.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel

NT = "ACGT"
SYMBOLS = "ACGTN"
MAX_LENGTH = 7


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


def _reference(model, source, length, bins, spacing):
    """The grid by enumeration: (mass per bin, total mass).

    The transport accumulates a sequence's surprisal one step per residue
    and one at the end, and at each step splits the mass between the bin the
    running value falls in and the next. Step ``i`` is the forward term of
    residue ``i`` and the backward term of the residue ``order`` places
    before it; the last step is the backward terms still owed and the
    length's constant. The mass is the source's probability of the sequence.
    """
    order = max(int(model.config["order"]), 1)       # the order the walk runs at
    w_f, w_b = model.config["weights"]
    strings = _strings(length)
    mass = np.exp(source.log_pseq_batch(strings))
    constant = model.log_partition(length) - model.log_length_prior(length)
    grid = np.zeros(bins + length + 2)
    for s, m in zip(strings, mass):
        ex = model.explain(s)
        f, b = ex["forward"], ex["backward"]
        steps = [-(w_f * f[i] + (w_b * b[i - order] if i >= order else 0.0))
                 for i in range(length)]
        steps.append(-sum(w_b * b[p] for p in range(max(0, length - order), length))
                     + constant)
        placed = {0: float(m)}
        for step in steps:
            x = step / spacing
            k = math.floor(x)
            hi = x - k
            moved = {}
            for at, v in placed.items():
                moved[at + k] = moved.get(at + k, 0.0) + v * (1.0 - hi)
                moved[at + k + 1] = moved.get(at + k + 1, 0.0) + v * hi
            placed = moved
        for at, v in placed.items():
            if 0 <= at < bins:
                grid[at] += v
    return grid[:bins], float(mass.sum())


def _agrees(cal, model, source, length):
    want, total = _reference(model, source, length, cal.bins, cal.spacing)
    assert want.sum() == pytest.approx(total, rel=1e-12)       # nothing fell off
    assert np.allclose(cal.lower[length], np.cumsum(want) / total,
                       rtol=1e-10, atol=1e-300)
    assert np.allclose(cal.survival[length], np.cumsum(want[::-1])[::-1] / total,
                       rtol=1e-10, atol=1e-300)


# ── The reference, checked where the answer is already known ─────

@pytest.mark.parametrize("order", [2, 3])
def test_the_reference_reproduces_a_source_of_the_models_own_order(corpus, order):
    family, background = corpus
    model, source = _model(family, order), _model(background, order)
    cal = model.calibrate_against(source, bins=128)
    for length in (5, 6):
        _agrees(cal, model, source, length)
    own = model.calibrate(bins=128)
    _agrees(own, model, model, 5)


# ── A source of lower order ──────────────────────────────────────

@pytest.mark.parametrize("model_order,source_order", [
    (3, 0), (3, 1), (3, 2), (2, 0), (2, 1), (1, 0),
])
def test_a_lower_order_source_gives_the_null_its_distribution_gives(
        corpus, model_order, source_order):
    family, background = corpus
    model, source = _model(family, model_order), _model(background, source_order)
    cal = model.calibrate_against(source, bins=128)
    assert cal.lengths == (1, 2, 3, 4, 5, 6, 7)
    for length in (5, 6):
        _agrees(cal, model, source, length)


@pytest.mark.parametrize("kw", [
    dict(sparse=False), dict(lengths="observed"), dict(weights=(0.7, 0.3)),
    dict(alpha=1.0, alpha_length=2.0),
])
def test_it_holds_for_other_ways_of_building_the_two_models(corpus, kw):
    family, background = corpus
    model, source = _model(family, 3, **kw), _model(background, 0, **kw)
    cal = model.calibrate_against(source, bins=128)
    for length in (L for L in (5, 6) if L in cal.lengths):
        _agrees(cal, model, source, length)


@pytest.mark.parametrize("source_order", [0, 1, 2])
@pytest.mark.parametrize("length", [5, 6, 7])
def test_the_true_tail_lies_inside_the_bracket(corpus, source_order, length):
    family, background = corpus
    model, source = _model(family, 3), _model(background, source_order)
    strings = _strings(length)
    u = -model.log_pseq_batch(strings)
    p = np.exp(source.log_pseq_batch(strings))
    p /= p.sum()
    order = np.argsort(u)
    us, below = u[order], np.cumsum(p[order])
    for bins in (64, 1024):
        cal = model.calibrate_against(source, bins=bins)
        picked = np.unique(us)[:: max(1, len(us) // 80)]
        for x in np.concatenate([picked, picked + 1e-9, picked - 1e-9,
                                 picked + 0.4 * cal.spacing,
                                 [us.min() - 3.0, us.max() + 3.0]]):
            k = np.searchsorted(us, x, side="right")
            exact = float(below[k - 1]) if k else 0.0
            low, high = cal.pvalue(length, float(x), tail="lower", bounds=True)
            assert low <= exact * (1 + 1e-11) + 1e-15
            assert exact <= high * (1 + 1e-11) + 1e-15


@pytest.mark.parametrize("source_order", [0, 1])
def test_the_mean_matches_a_large_sample(corpus, source_order):
    family, background = corpus
    model, source = _model(family, 3), _model(background, source_order)
    length = 6
    cal = model.calibrate_against(source, bins=2048)
    sf = cal.survival[length]
    grid_mean = float(np.dot(sf - np.append(sf[1:], 0.0), cal.surprisal))
    draws = source.sample(60000, length=length, seed=5)
    u = -model.log_pseq_batch(draws)
    assert abs(u.mean() - grid_mean) < 5 * u.std() / math.sqrt(len(u))
    x = float(np.quantile(u, 0.02))
    low, high = cal.pvalue(length, x, tail="lower", bounds=True)
    assert low - 0.004 <= np.mean(u <= x) <= high + 0.004


def test_the_null_does_not_depend_on_the_thread_count(corpus):
    family, background = corpus
    model, source = _model(family, 3), _model(background, 0)
    before = BEAM.threads()
    try:
        got = []
        for n in (1, 3):
            BEAM.set_threads(n)
            cal = model.calibrate_against(source, bins=256)
            got.append(b"".join(cal.lower[L].tobytes() for L in cal.lengths))
    finally:
        BEAM.set_threads(before)
    assert got[0] == got[1]


# ── What is still refused ────────────────────────────────────────

def test_a_source_of_higher_order_is_refused(corpus):
    family, background = corpus
    for model_order, source_order in ((2, 3), (0, 1), (1, 2)):
        with pytest.raises(ValueError, match="order"):
            _model(family, model_order).calibrate_against(
                _model(background, source_order))
    longer = BeamModel(background, alphabet="nt", order=0, max_length=9)
    with pytest.raises(ValueError, match="max_length"):
        _model(family, 3).calibrate_against(longer)
