"""Calibration: the SCALE surprisal calibration.
"""
from __future__ import annotations

import math

import numpy as np

from ..model.validation import _is_scalar_arg

from ..math.saddlepoint import _normal_pdf, _normal_cdf

from .._simulation_result import SimulationResult


def _take(values: np.ndarray, index: np.ndarray, below: float,
          above: float) -> np.ndarray:
    """``values[index]``, with what lies off either end of the grid."""
    n = len(values)
    out = values[np.clip(index, 0, n - 1)]
    return np.where(index < 0, below, np.where(index >= n, above, out))


def _check_tail(tail) -> None:
    if tail not in ("upper", "lower"):
        raise ValueError(f"tail must be 'upper' or 'lower', got {tail!r}")


class Calibration:
    """An exact length-conditioned null for the surprisal.

    Built by :meth:`BeamModel.calibrate`. Holds, for each length the model can
    produce, the survival function of ``-ln P`` among sequences of exactly that
    length. Reconstructed by dynamic programming rather than simulated, so
    there is no sampling noise, no minimum-count rule, and nothing to tune.

    ``survival[L][b]`` is ``P(U >= surprisal[b])`` and ``lower[L][b]`` is
    ``P(U < surprisal[b + 1])``, the mass of bins ``0..b``. Each is summed
    from its own end of the grid, so a very small tail on either side is a
    sum of small numbers and not one minus a number near 1.

    From :meth:`BeamModel.calibrate_against` the sequences are drawn from
    another model and scored by this one.
    """

    __slots__ = ("surprisal", "spacing", "survival", "lower", "prior",
                 "max_length", "_pooled", "_stats")

    #: Bins per residue of ``max_length`` at which a grid counts as fine:
    #: the rule :meth:`BeamModel.calibrate_against` sizes its own grid by.
    BINS_PER_RESIDUE = 16

    def __init__(self, *, surprisal, spacing, survival, prior=None,
                 lower=None, max_length=None):
        self.surprisal = np.asarray(surprisal, dtype=np.float64)
        self.spacing = float(spacing)
        self.survival = {int(k): np.asarray(v, dtype=np.float64)
                         for k, v in survival.items()}
        # Uniform if no prior is supplied, which is the only honest default
        # when the length mixture is not known.
        self.prior = ({int(k): float(v) for k, v in prior.items()}
                      if prior is not None
                      else dict.fromkeys(self.survival, 1.0))
        # The lower tail, where the caller did not sum it: from the survival
        # function, which is all there is to take it from.
        self.lower = ({int(k): np.asarray(v, dtype=np.float64)
                       for k, v in lower.items()} if lower is not None
                      else {k: 1.0 - np.append(v[1:], 0.0)
                            for k, v in self.survival.items()})
        # The model's longest sequence, which is what the grid's headroom
        # and its resolution are measured against; the longest length
        # covered, for a calibration made by hand.
        self.max_length = (int(max_length) if max_length is not None
                           else max(self.survival, default=1))
        self._pooled: np.ndarray | None = None
        self._stats: dict[int | None, tuple[float, float]] = {}

    def __repr__(self) -> str:
        return (f"Calibration(lengths={len(self.survival)}, "
                f"resolution_floor={self.resolution_floor:.2e})")

    @property
    def lengths(self) -> tuple[int, ...]:
        """Lengths this calibration covers."""
        return tuple(sorted(self.survival))

    @property
    def bins(self) -> int:
        """Number of bins in the surprisal grid; each is :attr:`spacing` nats
        wide."""
        return int(self.surprisal.size)

    @property
    def bins_per_residue(self) -> float:
        """``bins / max_length``: how fine the grid is for the model's
        longest sequence."""
        return self.bins / self.max_length

    @property
    def is_fine_grained(self) -> bool:
        """Whether the grid has at least 16 bins for every residue of
        ``max_length`` (:attr:`BINS_PER_RESIDUE`).

        The first ``max_length + 9`` bins of a grid are headroom, so a fixed
        number of bins thins out as sequences get longer: 512 bins on a
        model of 361 bases leave 142 bins of 16 nats, and a tail of 1e-190
        reads 1e-35 there. ``False`` means a deep tail read from this
        calibration is set by the grid and not by the model; rebuild it with
        more ``bins``, or read the tail with ``bounds=True``, whose bracket
        is honest at any resolution.
        """
        return self.bins >= self.BINS_PER_RESIDUE * self.max_length

    def resolution(self, length: int) -> float:
        """How far, in nats of surprisal, a sequence's mass can sit from its
        own surprisal at this length: ``(length + 1) * spacing``.

        The transport splits a sequence's mass between two bins once per
        residue and once at the end, so the mass lies within ``length + 1``
        bins of where it belongs. A tail read at ``u`` is the true tail at
        some score within this distance of ``u``; ``pvalue(...,
        bounds=True)`` returns the two ends.
        """
        return (int(length) + 1) * self.spacing

    @property
    def resolution_floor(self) -> float:
        """Smallest tail probability the grid can resolve.

        A p-value at or below this is at the limit of what the reconstruction
        can distinguish from zero, and should be reported as such rather than
        quoted precisely.
        """
        return min(float(v[v > 0].min()) if np.any(v > 0) else 1.0
                   for v in self.survival.values())

    @property
    def pooled_survival(self) -> np.ndarray:
        """The length mixture's survival function, weighted by ``pi(L)``.

        The fallback null for a length the calibration does not cover.
        """
        if self._pooled is None:
            total = sum(self.prior.values())
            acc = np.zeros_like(self.surprisal)
            for L, sf in self.survival.items():
                acc += (self.prior.get(L, 0.0) / total) * sf
            self._pooled = acc
        return self._pooled

    def quantile(self, length: int | None, probability):
        """Surprisal ``u`` with ``P(U <= u) = probability`` at this length.

        ``length=None`` uses the pooled mixture. Linearly interpolated on the
        reconstruction grid, so it is exact to one bin width.
        """
        p = np.atleast_1d(np.asarray(probability, dtype=np.float64))
        if np.any((p < 0) | (p > 1)):
            raise ValueError("probability must be between 0 and 1")
        sf = (self.pooled_survival if length is None
              else self.survival.get(int(length)))
        if sf is None:
            sf = self.pooled_survival
        # MID-DISTRIBUTION cdf. `1 - sf[i]` is P(U < u_i), strictly below the
        # atom, and inverting that puts every quantile half an atom too high —
        # a systematic bias of half a bin width on the median and so on every
        # SCALE score. Splitting the atom's own mass across the step removes it.
        below = np.clip(1.0 - sf, 0.0, 1.0)
        atom = np.empty_like(sf)
        atom[:-1] = sf[:-1] - sf[1:]
        atom[-1] = sf[-1]
        cdf = np.clip(below + 0.5 * atom, 0.0, 1.0)
        # np.interp needs an increasing x; a survival function is monotone, so
        # the CDF is already sorted up to floating-point flat spots.
        out = np.interp(p, cdf, self.surprisal)
        return float(out[0]) if _is_scalar_arg(probability) else out

    def _median_iqr(self, length: int | None) -> tuple[float, float]:
        """Median and interquartile range of the surprisal at one length."""
        key = None if length is None or int(length) not in self.survival \
            else int(length)
        if key not in self._stats:
            q25, q50, q75 = self.quantile(key, [0.25, 0.5, 0.75])
            iqr = float(q75 - q25)
            # A length whose whole mass falls in one bin has a zero IQR; the
            # grid spacing is the smallest difference that grid can express,
            # and dividing by it is better than dividing by zero.
            self._stats[key] = (float(q50), iqr if iqr > 0 else self.spacing)
        return self._stats[key]

    def median(self, length: int | None = None) -> float:
        """Median surprisal at this length; ``None`` pools over lengths."""
        return self._median_iqr(length)[0]

    def iqr(self, length: int | None = None) -> float:
        """Interquartile range of the surprisal at this length."""
        return self._median_iqr(length)[1]

    def scale(self, length: int, surprisal, *, method: str = "pvalue",
              tail: str = "upper", bounds: bool = False):
        """The SCALE anomaly score: higher means more surprising.

        ``method="pvalue"`` (the default) returns ``-log10 P(U >= surprisal)``
        under the model's own exact per-length null. A threshold of 2 is a 1%
        false-positive rate AT EVERY LENGTH, by construction.

        ``method="robust"`` returns the historical ``(u - median_L) / IQR_L``.
        That form matches two moments of a null whose SHAPE changes with
        length, so a single cutoff is a different false-positive rate at every
        length: on the 927M foundation, the cutoff giving 1% pooled flags 5.5%
        of length-4 sequences and 0.02% of length-25 ones, and is not even
        monotone in length. It is kept because published thresholds are quoted
        on it, not because it is the better score.

        Within one length the two rank IDENTICALLY -- median_L and IQR_L are
        constants there, so the robust form is affine in ``u`` and the p-value
        is monotone in it. The whole difference is cross-length comparability,
        which is the one job this normalisation exists to do.

        An uncovered length falls back to the pooled mixture.

        ``tail="lower"`` returns ``-log10 P(U <= surprisal)`` instead: higher
        means a score this GOOD is rarer. It is the reading for a null made
        with :meth:`BeamModel.calibrate_against`. A score below every sequence
        the null can produce has probability exactly zero and scores ``inf``.

        ``bounds=True`` returns ``(low, high)`` instead of one score: the
        scores of the two ends of :meth:`pvalue`'s bracket, ``low`` from the
        largest the tail probability could be. ``low`` is the safe one to
        act on: the true score is at least that.
        """
        _check_tail(tail)
        if bounds:
            if method != "pvalue":
                raise ValueError(
                    "bounds=True brackets a tail probability; method='robust' "
                    "has no tail to bracket")
            p_low, p_high = self.pvalue(length, surprisal, tail=tail, bounds=True)
            p_low, p_high = np.atleast_1d(p_low), np.atleast_1d(p_high)
            if tail == "upper":
                # The upper tail saturates where the grid runs out, as the
                # single score does.
                p_low = np.maximum(p_low, self.resolution_floor)
                p_high = np.maximum(p_high, self.resolution_floor)
            with np.errstate(divide="ignore"):
                low, high = -np.log10(p_high), -np.log10(p_low)
            if tail == "upper":
                u = np.atleast_1d(np.asarray(surprisal, dtype=np.float64))
                high = np.where(np.isposinf(u), np.inf, high)
            if _is_scalar_arg(surprisal):
                return float(low[0]), float(high[0])
            return low, high
        if tail == "lower":
            if method != "pvalue":
                raise ValueError(
                    "tail='lower' is a tail probability; method='robust' has "
                    "no tail to choose")
            p = np.atleast_1d(np.asarray(
                self.pvalue(length, surprisal, tail="lower"), dtype=np.float64))
            with np.errstate(divide="ignore"):
                out = -np.log10(p)
            return float(out[0]) if _is_scalar_arg(surprisal) else out
        if method == "robust":
            m, sd = self._median_iqr(length)
            u = np.atleast_1d(np.asarray(surprisal, dtype=np.float64))
            out = (u - m) / sd
            return float(out[0]) if _is_scalar_arg(surprisal) else out
        if method != "pvalue":
            raise ValueError(
                f"method must be 'pvalue' or 'robust', got {method!r}")
        p = np.atleast_1d(np.asarray(
            self.pvalue(length, surprisal), dtype=np.float64))
        # A p-value of zero is the grid running out of resolution, not
        # certainty. Floor it at what the grid can actually resolve, so the
        # score saturates at a finite, reportable value instead of +inf.
        out = -np.log10(np.maximum(p, self.resolution_floor))
        # An unspellable sequence has infinite surprisal and EXACTLY zero
        # probability, which is a different statement from "too small for this
        # grid". It keeps the infinite score; only finite tails saturate.
        u = np.atleast_1d(np.asarray(surprisal, dtype=np.float64))
        out = np.where(np.isposinf(u), np.inf, out)
        return float(out[0]) if _is_scalar_arg(surprisal) else out

    def _bracket(self, length: int, surprisal, tail: str):
        """(low, high) around a tail probability; see :meth:`pvalue`.

        In bins: a sequence whose surprisal is at ``x`` bins has its mass in
        the bins from ``k`` to ``k + length + 1``, where ``k <= x < k +
        length + 1`` is the sum of the whole parts of its ``length + 1``
        steps. So the sequences at or below ``x`` have all their mass at or
        below bin ``floor(x) + length + 1``, and everything at or below bin
        ``floor(x) - length - 1`` belongs to them: the grid's lower tail at
        those two bins is an upper and a lower bound. The upper tail the
        same, mirrored.
        """
        u = np.atleast_1d(np.asarray(surprisal, dtype=np.float64))
        sf = self.survival.get(length)
        if sf is None:
            low, high = np.zeros_like(u), np.ones_like(u)
        else:
            half = length + 1
            floor = np.searchsorted(self.surprisal, u, side="right") - 1
            ceil = np.searchsorted(self.surprisal, u, side="left")
            if tail == "lower":
                cum = self.lower[length]
                top = float(cum[-1])
                low = _take(cum, floor - half, 0.0, top)
                high = _take(cum, floor + half, 0.0, top)
                # Everything spellable scores below infinity.
                low = np.where(np.isposinf(u), 1.0, low)
                high = np.where(np.isposinf(u), 1.0, high)
            else:
                # Off the top of the grid only what cannot be spelt remains:
                # at most the last bin's tail, and at least nothing.
                last = float(sf[-1])
                high = _take(sf, floor - half + 1, float(sf[0]), last)
                low = _take(sf, ceil + half, float(sf[0]), 0.0)
            low, high = np.clip(low, 0.0, 1.0), np.clip(high, 0.0, 1.0)
        if _is_scalar_arg(surprisal):
            return float(low[0]), float(high[0])
        return low, high

    def pvalue(self, length: int, surprisal, *,
               tail: str = "upper", bounds: bool = False):
        """``P(U >= surprisal)`` for a sequence of this length, or with
        ``tail="lower"`` ``P(U <= surprisal)``.

        Returns 1.0 for a length the calibration does not cover, which is the
        conservative answer: an uncovered length is not evidence of anomaly.

        Both are read at the grid's resolution. The upper tail is the mass
        of the bins that start at or above ``surprisal``; the lower tail is
        the mass of the bins up to and including the one holding it.

        ``bounds=True`` returns ``(low, high)`` instead: the true tail
        probability is never below ``low`` or above ``high``, whatever the
        grid. A sequence's mass lies within ``length + 1`` bins of its own
        surprisal, so the grid's tail ``length + 1`` bins to either side of
        ``surprisal`` brackets the true one; more ``bins`` close the bracket,
        and on a coarse grid it is wide rather than wrong.

        Which end to act on: to decide that a score is too GOOD to be a draw
        from the null (``tail="lower"``) or too surprising to be one
        (``tail="upper"``), the claim is that the probability is small, so
        compare ``high`` with your threshold. ``high`` is the largest the
        probability could be, and a decision made on it holds at any
        resolution. An uncovered length returns ``(0.0, 1.0)``.
        """
        _check_tail(tail)
        if bounds:
            return self._bracket(int(length), surprisal, tail)
        sf = self.survival.get(int(length))
        u = np.atleast_1d(np.asarray(surprisal, dtype=np.float64))
        if sf is None:
            out = np.ones_like(u)
        elif tail == "lower":
            low = self.lower[int(length)]
            idx = np.searchsorted(self.surprisal, u, side="right") - 1
            out = np.where(idx < 0, 0.0,
                           np.clip(low[np.clip(idx, 0, len(low) - 1)], 0.0, 1.0))
            # A sequence the scoring model cannot spell is no better than
            # anything: everything scores at least as well.
            out = np.where(np.isposinf(u), 1.0, out)
        else:
            idx = np.clip(np.searchsorted(self.surprisal, u, side="left"),
                          0, len(sf) - 1)
            # The survival function is a normalised cumulative sum, so its
            # first entry can land a few ulps above 1. A p-value may not.
            out = np.clip(sf[idx], 0.0, 1.0)
        if _is_scalar_arg(surprisal):
            return float(out[0])
        return out


