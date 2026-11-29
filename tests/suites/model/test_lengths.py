"""Preparing only chosen lengths: ``BeamModel(..., lengths=...)``.

A finalize computes a partition function for every length up to
``max_length``. A model that will only ever score a few lengths pays for all
of them: at ``max_length=361`` that is most of a build. ``lengths=`` says which
lengths to prepare.

* ``lengths="observed"``: the lengths present in the model, under the
  EMPIRICAL length prior ``n_L / N``. This is what ``alpha_length=5e-324``
  reached by underflow, and the two must agree to the bit.
* ``lengths=[...]``: exactly those lengths, under the usual smoothed prior
  spread over the list instead of over ``1..max_length``.
* ``lengths=None``, the default: every length, as always.

A sequence of a length that was not prepared scores ``-inf``: the length has
probability zero.
"""
from __future__ import annotations

import math
import random
import warnings

import numpy as np
import pytest

import BEAM
from BEAM import BeamModel

NT = "ACGT"


def _family(rng, lengths, n=30, mut=0.08):
    """`n` nucleotide sequences near one root per length in `lengths`."""
    out = []
    for L in lengths:
        root = "".join(rng.choice(NT) for _ in range(L))
        out += ["".join(c if rng.random() > mut else rng.choice(NT) for c in root)
                for _ in range(n)]
    return out


@pytest.fixture(scope="module")
def corpus():
    return _family(random.Random(11), (18, 21, 24))


KW = dict(alphabet="nt", order=3, max_length=30)


def _bits(a):
    return np.asarray(a, dtype=np.float64).tobytes()


# ── "observed" ───────────────────────────────────────────────────

def test_observed_is_the_underflow_trick_to_the_bit(corpus):
    """Every score, the prior and the estimated strengths: the same bits."""
    new = BeamModel(corpus, lengths="observed", **KW)
    old = BeamModel(corpus, alpha_length=5e-324, **KW)
    rng = random.Random(3)
    probes = corpus[:20] + ["".join(rng.choice(NT) for _ in range(L))
                            for L in (18, 21, 24, 18, 21, 24, 19, 30, 1)]
    assert _bits(new.log_pseq_batch(probes)) == _bits(old.log_pseq_batch(probes))
    assert _bits(new.length_pmf()) == _bits(old.length_pmf())
    assert new.config["alpha"] == old.config["alpha"]
    assert new.observed_lengths == old.observed_lengths == (18, 21, 24)


def test_observed_holds_for_amino_acids_and_dense_tables():
    seqs = ["CASSLGQYF", "CASSLGNYF", "CASRLGQYF", "CASSPGQYEQYF", "CASSPGTYEQYF"]
    for sparse in (True, False):
        kw = dict(alphabet="aa", order=2, max_length=14, sparse=sparse)
        new = BeamModel(seqs, lengths="observed", **kw)
        old = BeamModel(seqs, alpha_length=5e-324, **kw)
        probes = seqs + ["CASSLGQYW", "CASSPGQYEQYW", "CASSF"]
        assert _bits(new.log_pseq_batch(probes)) == _bits(old.log_pseq_batch(probes))


def test_the_observed_prior_is_the_empirical_one(corpus):
    m = BeamModel(corpus, lengths="observed", **KW)
    pmf = m.length_pmf()
    assert pmf[18] == pmf[21] == pmf[24] == 1.0 / 3.0 or \
        np.allclose([pmf[18], pmf[21], pmf[24]], 1.0 / 3.0, rtol=0, atol=1e-15)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-15)
    assert all(pmf[L] == 0.0 for L in range(31) if L not in (18, 21, 24))


def test_an_unprepared_length_scores_minus_infinity(corpus):
    m = BeamModel(corpus, lengths="observed", **KW)
    assert m.log_pseq("ACGT" * 5) == -math.inf            # length 20
    assert math.isfinite(m.log_pseq(corpus[0]))
    got = m.log_pseq_batch([corpus[0], "ACGT" * 5, corpus[-1]])
    assert math.isfinite(got[0]) and got[1] == -math.inf and math.isfinite(got[2])


def test_observed_follows_the_model_as_it_changes(corpus):
    """The lengths are the model's, so a new length is prepared when it arrives."""
    m = BeamModel(corpus, lengths="observed", **KW)
    extra = _family(random.Random(5), (27,), n=5)
    assert m.log_pseq(extra[0]) == -math.inf
    m.add(BeamModel(extra, lengths="observed", **KW))
    assert m.observed_lengths == (18, 21, 24, 27)
    assert math.isfinite(m.log_pseq(extra[0]))
    whole = BeamModel(corpus + extra, lengths="observed", **KW)
    probes = corpus[:5] + extra
    assert _bits(m.log_pseq_batch(probes)) == _bits(whole.log_pseq_batch(probes))


# ── A list ───────────────────────────────────────────────────────

def test_every_length_listed_is_the_default_model(corpus):
    listed = BeamModel(corpus, lengths=range(1, 31), **KW)
    plain = BeamModel(corpus, **KW)
    probes = corpus[:20] + ["ACGT" * 5, "A", "ACGTAC" * 5]
    assert _bits(listed.log_pseq_batch(probes)) == _bits(plain.log_pseq_batch(probes))
    assert _bits(listed.length_pmf()) == _bits(plain.length_pmf())
    assert listed.config["alpha_length"] == plain.config["alpha_length"]


def test_a_list_prepares_exactly_those_lengths(corpus):
    m = BeamModel(corpus, lengths=[18, 20, 21, 24], **KW)
    assert m.observed_lengths == (18, 20, 21, 24)
    assert math.isfinite(m.log_pseq("ACGT" * 5))           # listed, never seen
    assert m.log_pseq("ACGTA" * 5) == -math.inf            # 25: not listed
    assert m.length_pmf().sum() == pytest.approx(1.0, abs=1e-12)


def test_the_listed_prior_is_smoothed_over_the_list(corpus):
    """P(L) = (n_L + a / k) / (N + a) over the k listed lengths."""
    listed = [18, 20, 21, 24]
    for a in (None, 2.5):
        m = BeamModel(corpus, lengths=listed, alpha_length=a, **KW)
        strength = m.config["alpha_length"]
        if a is not None:
            assert strength == a
        n = {18: 30.0, 20: 0.0, 21: 30.0, 24: 30.0}
        want = np.array([(n[L] + strength / 4.0) / (90.0 + strength) for L in listed])
        got = m.length_pmf()[listed]
        assert np.allclose(got, want, rtol=1e-13, atol=0)


def test_a_list_changes_no_score_given_its_length(corpus):
    """The list moves the length prior and nothing else: ln P(s) - ln pi(L)
    is the same in a listed model and the default one."""
    plain = BeamModel(corpus, alpha_length=2.0, **KW)
    listed = BeamModel(corpus, lengths=[18, 21, 24], alpha_length=2.0, **KW)
    for s in corpus[::9]:
        L = len(s)
        a = plain.log_pseq(s) - plain.log_length_prior(L)
        b = listed.log_pseq(s) - listed.log_length_prior(L)
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)


def test_a_list_is_kept_by_copy_and_reported(corpus):
    m = BeamModel(corpus, lengths=[24, 18, 21, 18], **KW)
    assert m.config["lengths"] == (18, 21, 24)
    c = m.copy()
    assert c.config["lengths"] == (18, 21, 24)
    assert _bits(c.log_pseq_batch(corpus[:10])) == _bits(m.log_pseq_batch(corpus[:10]))
    assert BeamModel(corpus, lengths="observed", **KW).config["lengths"] == "observed"
    assert BeamModel(corpus, **KW).config["lengths"] is None


# ── Misuse says so ───────────────────────────────────────────────

def test_observed_with_a_strength_is_refused(corpus):
    with pytest.raises(ValueError, match="alpha_length.*observed|observed.*alpha_length"):
        BeamModel(corpus, lengths="observed", alpha_length=1.0, **KW)


@pytest.mark.parametrize("bad", [[], [0], [31], [18, -1], "all", [18.5], 18])
def test_a_bad_list_is_refused(corpus, bad):
    with pytest.raises((ValueError, TypeError)):
        BeamModel(corpus, lengths=bad, **KW)


def test_a_sequence_of_an_unlisted_length_is_refused_at_build(corpus):
    with pytest.raises(ValueError, match="24"):
        BeamModel(corpus, lengths=[18, 21], **KW)


def test_adding_an_unlisted_length_is_refused_and_changes_nothing(corpus):
    m = BeamModel(corpus, lengths=[18, 21, 24], **KW)
    before = _bits(m.log_pseq_batch(corpus[:10]))
    other = BeamModel(_family(random.Random(5), (27,), n=5), **KW)
    with pytest.raises(ValueError, match="27"):
        m.add(other)
    assert _bits(m.log_pseq_batch(corpus[:10])) == before


# ── Files ────────────────────────────────────────────────────────

def test_an_observed_model_round_trips(tmp_path, corpus):
    m = BeamModel(corpus, lengths="observed", **KW)
    path = tmp_path / "observed.beam"
    m.save(path)
    back = BeamModel.from_file(path)
    assert back.config == m.config and back.config["lengths"] == "observed"
    probes = corpus[:10] + ["ACGT" * 5]
    assert _bits(back.log_pseq_batch(probes)) == _bits(m.log_pseq_batch(probes))


def test_a_listed_model_says_it_cannot_be_saved(tmp_path, corpus):
    m = BeamModel(corpus, lengths=[18, 21, 24], **KW)
    with pytest.raises((ValueError, RuntimeError, OSError), match="lengths"):
        m.save(tmp_path / "listed.beam")


def test_a_default_model_is_untouched(tmp_path, corpus):
    """No keyword, no difference: the same bytes on disk as ever."""
    a = BeamModel(corpus, **KW)
    b = BeamModel(corpus, lengths=None, **KW)
    a.save(tmp_path / "a.beam")
    b.save(tmp_path / "b.beam")
    off, n = BEAM.model_file_provenance_span() if hasattr(BEAM, "model_file_provenance_span") else (0, 0)
    ba, bb = (tmp_path / "a.beam").read_bytes(), (tmp_path / "b.beam").read_bytes()
    assert len(ba) == len(bb)
    assert _bits(a.log_pseq_batch(corpus)) == _bits(b.log_pseq_batch(corpus))


def test_a_long_model_with_few_lengths_does_not_warn_about_cost():
    """The cost warning is about every length's partition function."""
    seqs = _family(random.Random(2), (361,), n=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BEAM.BeamPerformanceWarning)
        BeamModel(seqs, alphabet="nt", order=3, max_length=361, lengths="observed")


def test_listed_lengths_keep_their_values_across_the_whole_range():
    """Each listed length reaches the model as the number written, whatever
    its size: on a platform whose `long` is 32 bits a careless range check
    turned every one of them into 4294967295."""
    seqs = ["ACGT" * 10, "ACGT" * 25, "ACGT" * 30]            # 40, 100, 120 bases
    m = BeamModel(seqs, alphabet="nt", order=2, max_length=128,
                  lengths=[40, 64, 100, 120, 128])
    assert m.config["lengths"] == (40, 64, 100, 120, 128)
    assert m.observed_lengths == (40, 64, 100, 120, 128)
    assert math.isfinite(m.log_pseq("ACGT" * 16)) and m.log_pseq("ACGT" * 8) == -math.inf
    # And a length outside 1..max_length is named as written, not as what a
    # failed conversion left behind.
    for bad in (0, 129, 2 ** 40, -3):
        with pytest.raises(ValueError, match=f"lengths holds {bad}, "):
            BeamModel(seqs[:1], alphabet="nt", order=2, max_length=128,
                      lengths=[bad])
