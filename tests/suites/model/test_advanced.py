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


# ── The fast search for the strengths ───────────────────────────────────────
#
# `advanced.build(..., fit="fast")` makes a model whose prior strengths are
# found with about a third of the evaluations the standard search makes. It
# reaches the same optimum, not the same double, so it is a choice, made model
# by model -- and the first thing held is that a model nobody made that choice
# for is the model it always was.

def _strengths(m):
    return list(m.config["alpha"])


def _same_model(a, b, probes):
    return (_strengths(a) == _strengths(b)
            and a.log_pseq_batch(probes).tolist() == b.log_pseq_batch(probes).tolist())


PROBES = _seqs(12, 321)


def test_a_model_built_the_ordinary_way_is_standard():
    assert advanced.fit(_build()) == "standard"


def test_a_standard_model_is_not_moved_by_fast_ones_around_it():
    """Built before, between and after fast fits in one process: the same
    strengths and the same scores, to the bit."""
    seqs = _seqs(150, 41)
    before = BeamModel(seqs, order=2, max_length=12)
    advanced.build(seqs, order=2, max_length=12, fit="fast")
    between = BeamModel(seqs, order=2, max_length=12)
    advanced.build(_seqs(80, 42), order=3, max_length=12, fit="fast")
    after = BeamModel(seqs, order=2, max_length=12)
    assert _same_model(before, between, PROBES)
    assert _same_model(before, after, PROBES)


def test_build_with_the_standard_fit_is_the_ordinary_model():
    seqs, ab = _seqs(150, 43), [float(1 + i % 4) for i in range(150)]
    m = advanced.build(seqs, abundances=ab, order=2, max_length=12, fit="standard")
    assert advanced.fit(m) == "standard"
    assert _same_model(m, BeamModel(seqs, abundances=ab, order=2, max_length=12), PROBES)


def test_a_fast_fit_is_close_to_the_standard_one():
    """The same optimum by another road: strengths within 3e-4 in the log and
    scores within 1e-3 nats, and not the same bits -- or it was not a
    different search and this proves nothing."""
    moved = False
    for n, seed, order in ((1, 44, 2), (6, 45, 2), (60, 46, 2), (200, 47, 3)):
        seqs = _seqs(n, seed)
        std = BeamModel(seqs, order=order, max_length=12)
        fast = advanced.build(seqs, order=order, max_length=12, fit="fast")
        assert advanced.fit(fast) == "fast"
        for a, b in zip(_strengths(std), _strengths(fast)):
            assert abs(math.log(a) - math.log(b)) <= 3e-4
        d = abs(std.log_pseq_batch(PROBES) - fast.log_pseq_batch(PROBES)).max()
        assert d <= 1e-3
        moved = moved or _strengths(std) != _strengths(fast)
    assert moved


def test_a_fast_model_stays_fast_and_is_a_function_of_its_counts():
    """The choice is the model's: grown a few sequences at a time, each
    re-fit is a fast one, and the result is the model built in one step."""
    seqs = _seqs(90, 48)
    whole = advanced.build(seqs, order=2, max_length=12, fit="fast")
    grown = advanced.build(seqs[:1], order=2, max_length=12, fit="fast")
    grown.add_sequences(seqs[1:40])
    grown.add_sequences(seqs[40:], finalize=False)
    grown.finalize()
    assert advanced.fit(grown) == "fast"
    assert _same_model(whole, grown, PROBES)
    # ... and it is not the standard model, so "fast" above means something.
    assert not _same_model(whole, BeamModel(seqs, order=2, max_length=12), PROBES)


def test_set_fit_changes_the_next_fit_and_nothing_before_it():
    seqs = _seqs(90, 49)
    m = BeamModel(seqs[:60], order=2, max_length=12)
    held = (_strengths(m), m.log_pseq_batch(PROBES).tolist())
    advanced.set_fit(m, "fast")
    assert advanced.fit(m) == "fast"
    assert (_strengths(m), m.log_pseq_batch(PROBES).tolist()) == held
    m.add_sequences(seqs[60:])
    assert _same_model(m, advanced.build(seqs, order=2, max_length=12, fit="fast"), PROBES)
    # And back: the next fit is the standard one again.
    advanced.set_fit(m, "standard")
    m.add_sequences(_seqs(5, 50))
    assert _same_model(m, BeamModel(seqs + _seqs(5, 50), order=2, max_length=12), PROBES)


def test_a_copy_is_fitted_the_way_its_original_is():
    """A copy is re-fitted from the counts, so it has to search the way its
    original did to be its original."""
    seqs = _seqs(90, 51)
    fast = advanced.build(seqs, order=2, max_length=12, fit="fast")
    c = fast.copy()
    assert advanced.fit(c) == "fast"
    assert _same_model(fast, c, PROBES)
    std = BeamModel(seqs, order=2, max_length=12)
    assert advanced.fit(std.copy()) == "standard"
    assert _same_model(std, std.copy(), PROBES)


def test_the_choice_is_not_in_a_saved_file(tmp_path):
    """A file carries the strengths that fit its counts and nothing about how
    they were found: it loads as the model saved, and as a standard one."""
    fast = advanced.build(_seqs(90, 52), order=2, max_length=12, fit="fast")
    path = tmp_path / "fast.beam"
    fast.save(str(path))
    back = BeamModel.from_file(str(path))
    assert advanced.fit(back) == "standard"
    assert _same_model(fast, back, PROBES)


def test_a_fit_that_is_neither_is_refused():
    seqs = _seqs(20, 53)
    with pytest.raises(ValueError):
        advanced.build(seqs, order=2, max_length=12, fit="quick")
    with pytest.raises(TypeError):
        advanced.build(seqs, order=2, max_length=12)            # fit is not optional
    m = _build()
    with pytest.raises(ValueError):
        advanced.set_fit(m, "quick")
    assert advanced.fit(m) == "standard"
    with pytest.raises(TypeError):
        advanced.set_fit("a model", "fast")
    with pytest.raises(TypeError):
        advanced.fit("a model")


def test_the_fit_is_not_on_the_model_either():
    for name in ("build", "set_fit", "fit"):
        assert not hasattr(BeamModel, name)


def test_build_takes_everything_the_constructor_takes():
    """Found by the first real caller: a clonal family, nucleotides, one
    length, `lengths="observed"` -- an argument the streaming builder does not
    have, which is what `build` was first written on. It is the constructor
    with one more choice, so whatever the constructor takes, it takes, and
    with the standard fit gives the constructor's model to the bit."""
    r = random.Random(60)
    base = "".join(r.choice("ACGT") for _ in range(30))
    fam = [base] + ["".join(c if r.random() > 0.08 else r.choice("ACGT") for c in base)
                    for _ in range(11)]
    cfg = dict(alphabet="nt", order=3, max_length=30, lengths="observed")
    ab = [10.0] * len(fam)
    std = BeamModel(fam, abundances=ab, **cfg)
    same = advanced.build(fam, abundances=ab, fit="standard", **cfg)
    fast = advanced.build(fam, abundances=ab, fit="fast", **cfg)
    assert _same_model(std, same, fam) and same.config == std.config
    assert fast.config["lengths"] == "observed" and advanced.fit(fast) == "fast"
    assert abs(std.log_pseq_batch(fam) - fast.log_pseq_batch(fam)).max() <= 1e-3
    assert _strengths(fast) != _strengths(std)
    # the other shapes of the same arguments
    data = advanced.build(fam, fit="fast", alphabet="nt", order=2, max_length="data")
    assert data.config["max_length"] == 30
    listed = advanced.build(fam, fit="fast", alphabet="nt", order=2, max_length=40,
                            lengths=[30, 31])
    assert advanced.fit(listed) == "fast"
    given = advanced.build(fam, fit="fast", alphabet="nt", order=2, max_length=30,
                           alpha=[1.0, 2.0, 3.0])
    assert _strengths(given) == [1.0, 2.0, 3.0]          # nothing to search for
    with pytest.raises(TypeError):
        advanced.build(fam, fit="fast", alphabet="nt", no_such_argument=1)


def test_the_cost_warning_still_points_at_the_callers_line():
    """`build` is one library frame further from the constructor than a
    direct call, and the warning about an expensive build has to name the
    line that asked for it, not a line of this library."""
    seqs = ["ACGT" * 5] * 3
    with pytest.warns(BEAM.BeamPerformanceWarning) as caught:
        advanced.build(seqs, fit="fast", alphabet="nt", order=1, max_length=300)
    assert caught[0].filename == __file__
    with pytest.warns(BEAM.BeamPerformanceWarning) as direct:
        BeamModel(seqs, alphabet="nt", order=1, max_length=300)
    assert direct[0].filename == __file__
