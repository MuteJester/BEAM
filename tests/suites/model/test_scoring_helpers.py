"""Three scoring conveniences, each held to the long way of doing the same.

* ``BEAM.log_pseq_matrix(models, sequences)``: every sequence against every
  model, as ``log_pseq_batch`` on each model gives it.
* ``model.log_pseq_substitutions(sequence)``: every single-residue change of a
  sequence, as building those strings and scoring them gives it.
* ``model.consensus(length)``: the most probable residue at each position, the
  argmax of ``positional_marginals(length)``.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel
from BEAM.model import alphabets

NT = "ACGT"


def _near(rng, root, n, mut=0.08):
    return ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
            for _ in range(n)]


@pytest.fixture(scope="module")
def families():
    rng = random.Random(21)
    kw = dict(alphabet="nt", order=3, max_length=30, lengths="observed")
    out = []
    for L in (18, 21, 21, 24):
        root = "".join(rng.choice(NT) for _ in range(L))
        out.append(BeamModel(_near(rng, root, 15), **kw))
    return out


@pytest.fixture(scope="module")
def probes():
    rng = random.Random(4)
    return ["".join(rng.choice(NT) for _ in range(L))
            for L in (18, 21, 24, 21, 18, 20, 30, 24)] + ["", "ACGX", "A" * 31]


# ── log_pseq_matrix ──────────────────────────────────────────────

def test_the_matrix_is_log_pseq_batch_on_each_model(families, probes):
    got = BEAM.log_pseq_matrix(families, probes)
    want = np.stack([m.log_pseq_batch(probes) for m in families])
    assert got.shape == (4, len(probes)) and got.dtype == np.float64
    assert got.tobytes() == want.tobytes()


def test_the_matrix_does_not_depend_on_the_thread_count(families, probes):
    want = BEAM.log_pseq_matrix(families, probes).tobytes()
    before = BEAM.threads()
    try:
        for n in (1, 3):
            BEAM.set_threads(n)
            assert BEAM.log_pseq_matrix(families, probes).tobytes() == want
    finally:
        BEAM.set_threads(before)


def test_the_matrix_takes_models_of_different_shapes(probes):
    a = BeamModel(["ACGTACGTAC", "ACGTACGTAG"], alphabet="nt", order=2, max_length=12)
    b = BeamModel(["CASSLGQYF", "CASSLGNYF"], alphabet="aa", order=2, max_length=14)
    seqs = ["ACGTACGTAC", "CASSLGQYF", "ACGT"]
    got = BEAM.log_pseq_matrix([a, b], seqs)
    assert got.tobytes() == np.stack([a.log_pseq_batch(seqs), b.log_pseq_batch(seqs)]).tobytes()


def test_the_matrix_of_nothing_is_empty(families, probes):
    assert BEAM.log_pseq_matrix([], probes).shape == (0, len(probes))
    assert BEAM.log_pseq_matrix(families, []).shape == (4, 0)
    assert BEAM.log_pseq_matrix(iter(families), iter(probes)).shape == (4, len(probes))


def test_the_matrix_finalizes_a_model_that_owes_it(families, probes):
    kw = dict(alphabet="nt", order=3, max_length=30, lengths="observed")
    lazy = BeamModel(["ACGTACGTACGTACGTAC"] * 2, **kw)
    lazy.add_sequences(["ACGTACGTACGTACGTAG"], finalize=False)
    whole = BeamModel(["ACGTACGTACGTACGTAC"] * 2 + ["ACGTACGTACGTACGTAG"], **kw)
    got = BEAM.log_pseq_matrix([lazy, families[0]], probes)
    assert got[0].tobytes() == whole.log_pseq_batch(probes).tobytes()


def test_the_matrix_refuses_what_is_not_a_model(families, probes):
    with pytest.raises(TypeError, match="BeamModel"):
        BEAM.log_pseq_matrix([families[0], "not a model"], probes)
    with pytest.raises(TypeError):
        BEAM.log_pseq_matrix(families[0], probes)
    with pytest.raises(TypeError):
        BEAM.log_pseq_matrix(families, "ACGT")       # one string is not a list of them


# ── log_pseq_substitutions ───────────────────────────────────────

@pytest.mark.parametrize("alphabet,seq,train", [
    ("nt", "ACGTACGTACGTACGTAC", None),
    ("aa", "CASSLGQYF", ["CASSLGQYF", "CASSLGNYF", "CASRLGQYF", "CASSPGQYEQYF"]),
])
def test_substitutions_are_the_strings_scored(families, alphabet, seq, train):
    m = families[0] if train is None else BeamModel(train, alphabet="aa", order=2, max_length=14)
    symbols = alphabets.symbols(alphabet)
    got = m.log_pseq_substitutions(seq)
    assert got.shape == (len(seq), len(symbols)) and got.dtype == np.float64
    strings = [seq[:i] + a + seq[i + 1:] for i in range(len(seq)) for a in symbols]
    want = m.log_pseq_batch(strings).reshape(len(seq), len(symbols))
    assert got.tobytes() == want.tobytes()
    # The cell of the residue already there is the sequence's own score.
    own = m.log_pseq(seq)
    for i, c in enumerate(seq):
        assert got[i, symbols.index(c)] == own


def test_substitutions_of_what_cannot_be_read_are_refused(families):
    m = families[0]
    for bad in ("", "ACGX", "A" * 31):
        with pytest.raises(ValueError):
            m.log_pseq_substitutions(bad)
    with pytest.raises(TypeError):
        m.log_pseq_substitutions(["ACGT"])


def test_substitutions_at_an_unprepared_length_are_all_minus_infinity(families):
    got = families[0].log_pseq_substitutions("ACGT" * 5)       # 20 was not prepared
    assert got.shape == (20, 5) and np.all(got == -math.inf)


# ── consensus ────────────────────────────────────────────────────

@pytest.mark.parametrize("which,length", [(0, 18), (1, 21), (3, 24)])
def test_the_consensus_is_the_argmax_of_the_marginals(families, which, length):
    m = families[which]
    symbols = alphabets.symbols(m.alphabet)
    marg = m.positional_marginals(length)
    want = "".join(symbols[int(a)] for a in np.argmax(marg, axis=1))
    got = m.consensus(length)
    assert isinstance(got, str) and len(got) == length and got == want


def test_the_consensus_of_an_amino_acid_model():
    seqs = ["CASSLGQYF"] * 6 + ["CASSLGNYF", "CASRLGQYF"]
    m = BeamModel(seqs, alphabet="aa", order=2, max_length=14)
    assert m.consensus(9) == "CASSLGQYF"


def test_the_consensus_of_a_length_the_model_lacks_is_refused(families):
    with pytest.raises(ValueError):
        families[0].consensus(20)
    with pytest.raises(ValueError):
        families[0].consensus(0)
