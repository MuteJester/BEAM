"""Changing a model in place: raw sequences in and out, and finalizing once.

``model.add_sequences(seqs)`` is ``model.add(BeamModel(seqs, <same config>))``
without building the throwaway model's tables, and ``remove_sequences`` is the
same for ``subtract``. Every one of ``add``, ``subtract``, ``add_sequences`` and
``remove_sequences`` takes ``finalize=False``, which leaves the model marked as
changed; it is finalized once, by the next call that needs its tables or by
``model.finalize()``.

Each is held to the long way of doing the same thing, bit for bit.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel
from BEAM.model import facade

NT = "ACGT"


def _near(rng, root, n, mut=0.08):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


def _corpus(seed=3):
    rng = random.Random(seed)
    a = "".join(rng.choice(NT) for _ in range(21))
    b = "".join(rng.choice(NT) for _ in range(24))
    return _near(rng, a, 20) + _near(rng, b, 20), _near(rng, a, 4) + _near(rng, b, 3)


KWS = [
    dict(alphabet="nt", order=3, max_length=30),
    dict(alphabet="nt", order=3, max_length=30, lengths="observed"),
    dict(alphabet="nt", order=2, max_length=30, alpha=1.5, alpha_length=2.0),
    dict(alphabet="nt", order=3, max_length=30, sparse=False),
]
IDS = ["default", "observed", "fixed-prior", "dense"]


def _state(m, probes):
    """Everything two equal models must agree on, as bytes where it is floats."""
    cfg = m.config
    return (np.asarray(m.log_pseq_batch(probes)).tobytes(), m.length_pmf().tobytes(),
            cfg["alpha"], cfg["alpha_length"], m.n_observed, m.n_skipped,
            m.total_weight if hasattr(m, "total_weight") else None)


# ── add_sequences / remove_sequences ─────────────────────────────

@pytest.mark.parametrize("kw", KWS, ids=IDS)
@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "abundances"])
def test_add_sequences_is_add_of_a_model_built_from_them(kw, weighted):
    base, new = _corpus()
    ab = [1.5, 2.0, 0.25, 7.0, 1.0, 3.3, 0.1] if weighted else None
    long_way = BeamModel(base, **kw)
    long_way.add(BeamModel(new, abundances=ab, **kw))
    short = BeamModel(base, **kw)
    assert short.add_sequences(new, abundances=ab) is None
    probes = base[:8] + new + ["ACGT" * 5]
    assert _state(short, probes) == _state(long_way, probes)


@pytest.mark.parametrize("kw", KWS, ids=IDS)
@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "abundances"])
def test_remove_sequences_is_subtract_of_a_model_built_from_them(kw, weighted):
    base, new = _corpus()
    ab = [1.5, 2.0, 0.25, 7.0, 1.0, 3.3, 0.1] if weighted else None
    whole = base + new
    wab = ([1.0] * len(base) + ab) if weighted else None
    long_way = BeamModel(whole, abundances=wab, **kw)
    long_way.subtract(BeamModel(new, abundances=ab, **kw))
    short = BeamModel(whole, abundances=wab, **kw)
    assert short.remove_sequences(new, abundances=ab) is None
    probes = base[:8] + new
    assert _state(short, probes) == _state(long_way, probes)


def test_adding_then_removing_returns_the_model():
    base, new = _corpus()
    kw = KWS[0]
    m = BeamModel(base, **kw)
    before = _state(m, base[:10])
    m.add_sequences(new)
    assert _state(m, base[:10]) != before
    m.remove_sequences(new)
    assert _state(m, base[:10]) == before


def test_add_sequences_with_nothing_usable_says_so():
    base, _ = _corpus()
    m = BeamModel(base, **KWS[0])
    before = _state(m, base[:5])
    with pytest.raises(ValueError):
        m.add_sequences([])
    with pytest.raises(ValueError):
        m.add_sequences(["NOT-A-SEQUENCE", "ZZZZ"])
    with pytest.raises(ValueError, match="abundances"):
        m.add_sequences(["ACGTACGT"], abundances=[1.0, 2.0])
    assert _state(m, base[:5]) == before


def test_removing_everything_fails_as_subtract_does():
    """The same exception, and the same unusable model afterwards."""
    base, _ = _corpus()
    kw = KWS[0]
    a, b = BeamModel(base, **kw), BeamModel(base, **kw)
    with pytest.raises(Exception) as long_way:
        a.subtract(BeamModel(base, **kw))
    with pytest.raises(Exception) as short:
        b.remove_sequences(base)
    assert type(short.value) is type(long_way.value)
    assert str(short.value) == str(long_way.value)


def test_a_listed_model_refuses_a_new_length_and_stays_as_it_was():
    base, _ = _corpus()
    m = BeamModel(base, alphabet="nt", order=3, max_length=30, lengths=[21, 24])
    before = _state(m, base[:5])
    with pytest.raises(ValueError, match="22"):
        m.add_sequences(["ACGTACGTACGTACGTACGTAC"])
    assert _state(m, base[:5]) == before


# ── finalize=False ───────────────────────────────────────────────

class _Counted:
    """Counts the finalizes the Python layer asks the C layer for."""

    def __init__(self, monkeypatch):
        self.n = 0
        real = facade._c.finalize

        def counted(handle):
            self.n += 1
            return real(handle)
        monkeypatch.setattr(facade._c, "finalize", counted)


@pytest.mark.parametrize("kw", KWS, ids=IDS)
def test_deferred_changes_finalize_once_and_give_the_same_model(kw, monkeypatch):
    base, new = _corpus()
    other = BeamModel(_near(random.Random(9), base[0], 5), **kw)
    gone = BeamModel(base[:3], **kw)

    eager = BeamModel(base, **kw)
    eager.add_sequences(new[:3])
    eager.add(other)
    eager.remove_sequences(new[:1])
    eager.subtract(gone)
    eager.add_sequences(new[3:])

    lazy = BeamModel(base, **kw)
    counted = _Counted(monkeypatch)
    lazy.add_sequences(new[:3], finalize=False)
    lazy.add(other, finalize=False)
    lazy.remove_sequences(new[:1], finalize=False)
    lazy.subtract(gone, finalize=False)
    lazy.add_sequences(new[3:], finalize=False)
    assert counted.n == 0, "a deferred change finalized"
    probes = base[:8] + new
    got = _state(lazy, probes)
    assert counted.n == 1, "the changes were not finalized exactly once"
    assert got == _state(eager, probes)
    lazy.log_pseq(base[0]); lazy.entropy(); lazy.config
    assert counted.n == 1, "a finalized model was finalized again"


def test_finalize_can_be_asked_for(monkeypatch):
    base, new = _corpus()
    kw = KWS[1]
    m = BeamModel(base, **kw)
    counted = _Counted(monkeypatch)
    assert m.finalize() is None and counted.n == 0     # nothing owed
    m.add_sequences(new, finalize=False)
    assert m.finalize() is None and counted.n == 1
    m.finalize()
    assert counted.n == 1
    whole = BeamModel(base + new, **kw)
    assert _state(m, base[:5] + new)[0] == _state(whole, base[:5] + new)[0]


def test_an_eager_change_after_deferred_ones_finalizes_them_all(monkeypatch):
    base, new = _corpus()
    kw = KWS[0]
    eager = BeamModel(base, **kw)
    eager.add_sequences(new[:2])
    eager.add_sequences(new[2:])
    m = BeamModel(base, **kw)
    m.add_sequences(new[:2], finalize=False)
    m.add_sequences(new[2:])                             # the default
    counted = _Counted(monkeypatch)
    got = _state(m, base[:5] + new)
    assert counted.n == 0, "an eager change left the model unfinalized"
    assert got == _state(eager, base[:5] + new)


def test_removing_everything_is_refused_at_once_deferred_or_not():
    """The C layer refuses before it changes anything, so there is nothing to
    defer: the same error either way, and the model as it was."""
    base, _ = _corpus()
    kw = KWS[0]
    eager = BeamModel(base, **kw)
    with pytest.raises(Exception) as now:
        eager.remove_sequences(base)
    m = BeamModel(base, **kw)
    before = _state(m, base[:5])
    with pytest.raises(type(now.value), match="empty the model"):
        m.remove_sequences(base, finalize=False)
    assert _state(m, base[:5]) == before


def test_a_finalize_that_fails_is_reported_by_the_call_that_needed_it(monkeypatch):
    """A deferred finalize is the next reader's, and so is its failure; the
    model goes on owing it."""
    base, new = _corpus()
    m = BeamModel(base, **KWS[0])
    m.add_sequences(new, finalize=False)
    real = facade._c.finalize
    calls = []

    def failing(handle):
        calls.append(handle)
        raise BEAM.errors.BeamValueError("finalize: made to fail")
    monkeypatch.setattr(facade._c, "finalize", failing)
    with pytest.raises(BEAM.errors.BeamValueError, match="made to fail"):
        m.log_pseq(base[0])
    with pytest.raises(BEAM.errors.BeamValueError, match="made to fail"):
        m.finalize()
    assert len(calls) == 2
    monkeypatch.setattr(facade._c, "finalize", real)
    whole = BeamModel(base + new, **KWS[0])
    assert _state(m, base[:5])[0] == _state(whole, base[:5])[0]


def test_a_deferred_operand_is_read_as_it_stands():
    """Adding a model that itself owes a finalize adds its counts as they are."""
    base, new = _corpus()
    kw = KWS[0]
    a = BeamModel(base[:20], **kw)
    b = BeamModel(base[20:], **kw)
    b.add_sequences(new, finalize=False)
    a.add(b, finalize=False)
    whole = BeamModel(base + new, **kw)
    probes = base[:5] + new
    assert _state(a, probes)[0] == _state(whole, probes)[0]
    assert _state(b, probes)[0] == _state(BeamModel(base[20:] + new, **kw), probes)[0]


def test_the_default_still_finalizes_at_once(monkeypatch):
    base, new = _corpus()
    m = BeamModel(base, **KWS[0])
    m.add_sequences(new)
    m.remove_sequences(new[:1])
    counted = _Counted(monkeypatch)
    m.log_pseq(base[0])
    assert counted.n == 0


def test_copy_and_save_see_the_deferred_changes(tmp_path):
    base, new = _corpus()
    kw = KWS[1]
    m = BeamModel(base, **kw)
    m.add_sequences(new, finalize=False)
    c = m.copy()
    whole = BeamModel(base + new, **kw)
    probes = base[:5] + new
    assert _state(c, probes) == _state(whole, probes)
    m.add_sequences(new[:1], finalize=False)
    m.save(tmp_path / "m.beam")
    back = BeamModel.from_file(tmp_path / "m.beam")
    assert _state(back, probes)[0] == _state(m, probes)[0]
