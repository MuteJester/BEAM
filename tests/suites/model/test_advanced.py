"""`BEAM.advanced`: handing a model a value it would otherwise sweep for.

A pipeline that builds thousands of models often knows a model's
`accumulator_max` already -- it built the same model a moment ago -- and the
sweep that finds it costs about as much as the build. `advanced.provide`
takes the number, `advanced.known` says what a model holds and where it came
from, and `advanced.verify` recomputes what was supplied.

It is a module of its own so that none of it is on `BeamModel`: a value BEAM
cannot check is a sharp edge, and the ordinary interface does not have it.

What is held here is that a supplied value is used as given and never
silently outlives the model it was true of, and that nothing a model does
changes for a caller who never imports this module.
"""
import math
import random

import pytest

import BEAM
from BEAM import BeamModel, advanced

#: Under this many bytes no per-length sweep of the models here can start.
STARVED = 2048

AA = "ACDEFGHIKLMNPQRSTVWY"


def _seqs(n, seed):
    r = random.Random(seed)
    return ["CAS" + "".join(r.choice(AA) for _ in range(r.randint(2, 6))) + "QYF"
            for _ in range(n)]


def _build(n=120, seed=7, **kw):
    return BeamModel(_seqs(n, seed), order=2, max_length=12, **kw)


@pytest.fixture
def restore_budget():
    saved = BEAM.memory_budget()
    yield
    BEAM.set_memory_budget(saved)


def test_a_fresh_model_knows_nothing():
    assert advanced.known(_build()) == {}


def test_what_beam_computes_is_reported_as_computed():
    m = _build()
    hi = m.accumulator_max()
    held = advanced.known(m)
    assert set(held) == {"accumulator_max"}
    assert held["accumulator_max"].value == hi
    assert held["accumulator_max"].source == "computed"


def test_a_supplied_value_is_used_without_a_sweep(restore_budget):
    """The value is read back under a budget no sweep fits in -- and that
    budget does stop a sweep, on a model that was handed nothing."""
    truth = _build().accumulator_max()
    m, unprovided = _build(), _build()
    advanced.provide(m, accumulator_max=truth)
    held = advanced.known(m)["accumulator_max"]
    assert (held.value, held.source) == (truth, "supplied")

    BEAM.set_memory_budget(STARVED)
    with pytest.raises(BEAM.BudgetExceeded):
        unprovided.accumulator_max()
    assert m.accumulator_max() == truth


def test_a_supplied_value_gives_the_answers_a_computed_one_does():
    """Everything spaced by it: the grid of a cross-model tail is laid out
    from this number, so the tail must be the same to the bit."""
    scored, background = _build(60, 3), _build(200, 4)
    probe = _seqs(5, 99)[0]
    L = len(probe)
    score = -scored.log_pseq(probe)
    want = scored.lower_tail_against(background, L, [score], bins=512)

    again = _build(60, 3)
    advanced.provide(again, accumulator_max=scored.accumulator_max())
    got = again.lower_tail_against(background, L, [score], bins=512)
    assert advanced.known(again)["accumulator_max"].source == "supplied"
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("change", [
    lambda m: m.add_sequences(_seqs(15, 55)),
    lambda m: m.remove_sequences(_seqs(120, 7)[:10]),
    lambda m: m.set_alpha([1.0, 2.0, 3.0]),
    lambda m: m.add(_build(30, 8)),
    lambda m: m.drop_caches(),
], ids=["add_sequences", "remove_sequences", "set_alpha", "add", "drop_caches"])
def test_a_supplied_value_does_not_outlive_the_model_it_was_true_of(change):
    m = _build()
    advanced.provide(m, accumulator_max=1234.5)      # not this model's
    change(m)
    assert advanced.known(m) == {}
    hi = m.accumulator_max()
    assert hi != 1234.5
    assert advanced.known(m)["accumulator_max"].source == "computed"


def test_a_copy_is_handed_nothing():
    m = _build()
    advanced.provide(m, accumulator_max=m.copy().accumulator_max())
    assert advanced.known(m.copy()) == {}


def test_supplying_what_beam_already_computed_is_checked_for_free():
    """BEAM knows the answer then, so the same number is accepted -- and stays
    BEAM's own -- and another is a mistake it can name."""
    m = _build()
    hi = m.accumulator_max()
    advanced.provide(m, accumulator_max=hi)
    assert advanced.known(m)["accumulator_max"].source == "computed"
    with pytest.raises(ValueError) as exc:
        advanced.provide(m, accumulator_max=hi * 2)
    assert "accumulator_max" in str(exc.value)
    assert repr(hi) in str(exc.value) and repr(hi * 2) in str(exc.value)
    assert m.accumulator_max() == hi


def test_supplying_again_replaces_what_was_supplied():
    m = _build()
    advanced.provide(m, accumulator_max=10.0)
    advanced.provide(m, accumulator_max=20.0)
    held = advanced.known(m)["accumulator_max"]
    assert (held.value, held.source) == (20.0, "supplied")


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_a_value_that_cannot_be_one_is_refused(bad):
    m = _build()
    with pytest.raises(ValueError):
        advanced.provide(m, accumulator_max=bad)
    assert advanced.known(m) == {}


@pytest.mark.parametrize("bad", ["31.2", None, [31.2], True])
def test_a_value_that_is_not_a_number_is_refused(bad):
    m = _build()
    with pytest.raises(TypeError):
        advanced.provide(m, accumulator_max=bad)
    assert advanced.known(m) == {}


def test_only_named_quantities_are_taken():
    m = _build()
    with pytest.raises(TypeError):
        advanced.provide(m, entropy=3.0)
    with pytest.raises(TypeError):
        advanced.provide(m)                          # nothing to provide
    with pytest.raises(TypeError):
        advanced.provide("a model", accumulator_max=3.0)
    with pytest.raises(TypeError):
        advanced.known("a model")
    with pytest.raises(TypeError):
        advanced.verify("a model")


def test_verify_finds_nothing_wrong_with_a_right_value():
    m = _build()
    advanced.provide(m, accumulator_max=_build().accumulator_max())
    assert advanced.verify(m) == {}
    # Recomputed, so it is BEAM's own now.
    assert advanced.known(m)["accumulator_max"].source == "computed"


def test_verify_names_a_wrong_value_and_leaves_the_right_one():
    truth = _build().accumulator_max()
    m = _build()
    advanced.provide(m, accumulator_max=truth + 1.0)
    wrong = advanced.verify(m)
    assert set(wrong) == {"accumulator_max"}
    assert wrong["accumulator_max"].supplied == truth + 1.0
    assert wrong["accumulator_max"].computed == truth
    held = advanced.known(m)["accumulator_max"]
    assert (held.value, held.source) == (truth, "computed")
    assert m.accumulator_max() == truth


def test_verify_of_a_model_handed_nothing_computes_nothing():
    m = _build()
    assert advanced.verify(m) == {}
    assert advanced.known(m) == {}
    hi = m.accumulator_max()
    assert advanced.verify(m) == {}
    assert advanced.known(m)["accumulator_max"].value == hi


def test_a_model_that_owes_a_finalize_is_finalized_first():
    """`finalize=False` postpones the rebuild; a value supplied in between is
    supplied to the model as it will be, not dropped by the rebuild."""
    m = _build()
    m.add_sequences(_seqs(15, 55), finalize=False)
    truth = BeamModel(_seqs(120, 7) + _seqs(15, 55), order=2,
                      max_length=12).accumulator_max()
    advanced.provide(m, accumulator_max=truth)
    held = advanced.known(m)["accumulator_max"]
    assert (held.value, held.source) == (truth, "supplied")
    assert advanced.verify(m) == {}


def test_none_of_it_is_on_the_model():
    """The point of a module of its own."""
    for name in ("provide", "known", "verify", "advanced"):
        assert not hasattr(BeamModel, name)
