"""Handing a model a value it would otherwise compute.

Most code never needs this module. It is for a pipeline that builds models
faster than it can afford their sweeps and already knows a model's value --
because it built that same model a moment ago, in another pass or another
process -- and wants to hand it over rather than pay for it again::

    from BEAM import advanced

    advanced.provide(model, accumulator_max=31.2)
    advanced.known(model)
    # {'accumulator_max': Known(value=31.2, source='supplied')}

**BEAM cannot check a supplied value** without doing the work the value is
there to spare. A wrong one is used as given, and every grid laid out from it
is wrong with it. So a supplied value is always marked as supplied in
:func:`known`, and :func:`verify` recomputes it, which is what a test of the
pipeline should do.

A supplied value lives exactly as long as what BEAM remembers for itself: it
goes when the model changes (more sequences, new strengths, `add`,
`subtract`, `posterior`) and when `drop_caches()` is called, and a copy of a
model is handed nothing.

The module's other half is **how a model searches for its prior strengths**.
A model built with ``fit="fast"`` finds them with about a third of the
evaluations the standard search makes::

    m = advanced.build(sequences, abundances=counts, fit="fast", order=3)
    advanced.fit(m)                  # 'fast'

It reaches the same optimum, not the same double: a strength agrees with the
standard fit's to about 1e-4 in the log and a score to within 1e-4 nats. The
choice is made model by model and stays with the model; a model made any
other way is fitted by the standard search, as always.

None of this is on :class:`~BEAM.BeamModel`, deliberately: the ordinary
interface has no value in it that BEAM did not compute, and one search.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import _cbeam as _c
from .model.facade import BeamModel, _cost_warning, _new_fit

__all__ = ["provide", "known", "verify", "Known", "Mismatch", "QUANTITIES",
           "build", "set_fit", "fit", "FITS"]

#: The values a model can be handed, by the name of the method that computes
#: them. `accumulator_max` is what sizes every automatically spaced grid: a
#: spectrum, a histogram, a calibration, a cross-model tail.
QUANTITIES = ("accumulator_max",)


#: The ways a model can search for its strengths. ``"standard"`` is the one
#: every model uses unless told otherwise.
FITS = ("standard", "fast")


class Known(NamedTuple):
    """One value a model holds: the number, and ``"computed"`` if BEAM swept
    for it or ``"supplied"`` if :func:`provide` handed it over."""
    value: float
    source: str


class Mismatch(NamedTuple):
    """A supplied value that is not the one BEAM computes."""
    supplied: float
    computed: float


def _handle(model):
    if not isinstance(model, BeamModel):
        raise TypeError(f"model must be a BeamModel, got {type(model).__name__}")
    # `_g`, not the pending handle: a model that owes a finalize is finalized
    # here, so that what is supplied is supplied to the tables it will have.
    return model._g


def _held(handle):
    got = _c.accumulator_max_held(handle)
    if got is None:
        return None
    return Known(float(got[0]), "supplied" if got[1] else "computed")


def provide(model: BeamModel, **values: float) -> None:
    """Hand ``model`` values it would otherwise sweep for.

    Args:
        model: A :class:`~BEAM.BeamModel`.
        **values: One or more of :data:`QUANTITIES` by name. Today that is
            ``accumulator_max``, a finite positive number of nats: what
            ``model.accumulator_max()`` returns.

    The value is used as given, unchecked -- see the module's note. The one
    case BEAM can check costs nothing, so it does: if the model has already
    computed the value itself, the same number is accepted (and stays
    BEAM's own) and a different one raises ``ValueError`` naming both.

    A value supplied again replaces the one supplied before.

    Raises:
        TypeError: ``model`` is not a ``BeamModel``, no value was given, a
            name is not one of :data:`QUANTITIES`, or a value is not a number.
        ValueError: a value is not finite and positive, or contradicts what
            the model has computed.
    """
    handle = _handle(model)
    if not values:
        raise TypeError(f"provide() needs a value to hand over: one of "
                        f"{', '.join(QUANTITIES)}")
    unknown = sorted(set(values) - set(QUANTITIES))
    if unknown:
        raise TypeError(f"provide() takes {', '.join(QUANTITIES)}; "
                        f"got {', '.join(unknown)}")
    # Every value is checked before any is handed over.
    checked = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name} must be a number, got "
                            f"{type(value).__name__}")
        value = float(value)
        if not math.isfinite(value) or not value > 0.0:
            raise ValueError(f"{name} must be a finite positive number of "
                             f"nats, got {value!r}")
        checked[name] = value

    hi = checked["accumulator_max"]
    held = _held(handle)
    if held is not None and held.source == "computed":
        if held.value != hi:
            raise ValueError(
                f"accumulator_max: this model has already computed "
                f"{held.value!r}, and {hi!r} was supplied")
        return
    _c.accumulator_max_supply(handle, hi)


def known(model: BeamModel) -> dict[str, Known]:
    """What ``model`` holds of :data:`QUANTITIES`, and where each came from.

    Returns:
        ``{name: Known(value, source)}`` for the values the model holds;
        ``source`` is ``"computed"`` or ``"supplied"``. Empty for a model
        that has not been asked and has been handed nothing. Computes
        nothing.
    """
    held = _held(_handle(model))
    return {} if held is None else {"accumulator_max": held}


def verify(model: BeamModel) -> dict[str, Mismatch]:
    """Recompute every value ``model`` was supplied, and report the wrong ones.

    Costs the sweeps :func:`provide` spared, so it belongs in a test of the
    pipeline rather than in the pipeline.

    Returns:
        ``{name: Mismatch(supplied, computed)}`` for each supplied value that
        is not, to the bit, the one BEAM computes; empty when every one is
        right, and for a model that was supplied nothing.

    Afterwards the model holds what BEAM computed, right or wrong as the
    supplied value was, and :func:`known` reports it as ``"computed"``.
    """
    handle = _handle(model)
    held = _held(handle)
    if held is None or held.source != "supplied":
        return {}
    _c.accumulator_max_forget(handle)
    try:
        computed = float(_c.accumulator_max(handle))
    except BaseException:
        # The sweep could not run (a budget it does not fit, say): the model
        # goes back to holding what it was handed.
        _c.accumulator_max_supply(handle, held.value)
        raise
    if computed == held.value:
        return {}
    return {"accumulator_max": Mismatch(held.value, computed)}


# ── How a model searches for its strengths ──────────────────────────────────

def _fit_code(fit) -> int:
    if not isinstance(fit, str):
        raise TypeError(f"fit must be one of {', '.join(map(repr, FITS))}, "
                        f"got {type(fit).__name__}")
    if fit not in FITS:
        raise ValueError(f"fit must be one of {', '.join(map(repr, FITS))}, "
                         f"got {fit!r}")
    return FITS.index(fit)


def build(sequences, *, fit: str, abundances=None, **config) -> BeamModel:
    """A model whose strengths are searched for the way ``fit`` says.

    ``BeamModel(sequences, abundances=..., **config)`` with one more choice,
    which has no default here because making it is the reason to call this.

    Args:
        sequences: As for :class:`~BEAM.BeamModel`.
        fit: ``"fast"`` or ``"standard"``. ``"standard"`` gives the model
            ``BeamModel`` gives, to the bit.
        abundances: As for ``BeamModel``.
        **config: ``BeamModel``'s other keyword arguments (``alphabet``,
            ``order``, ``max_length``, ``lengths``, ``alpha``, ...).

    **The fast search** maximises the same evidence as the standard one, with
    about a third of the evaluations: a grid a decade apart instead of a
    quarter of a decade, then Brent's method in the best cell, to the same
    tolerance. Where that coarse grid shows more than one peak the level is
    given to the standard search, whose answer it then is. On clonal families
    the two agree to about 1e-4 in the log of a strength -- as closely as the
    evidence, nearly flat at its maximum, defines one -- and to within 1e-4
    nats in a score.

    The choice stays with the model: every later fit of it (after
    ``add_sequences``, ``add``, ``subtract``, ``posterior``, ``set_alpha()``)
    is searched the same way, and a ``copy()`` is fitted the way its original
    is. A fast-fitted model is a function of its counts, like any other: the
    same counts give the same model however it was grown. The choice is not
    written to a file; a saved model loads with the strengths it was saved
    with, as a standard model.
    """
    code = _fit_code(fit)
    # The constructor itself, told for this one construction how its model
    # searches: the search has to be chosen before the first fit, and the
    # constructor fits. One library frame more than a direct call, which the
    # cost warning is told so that it still points at the caller's line.
    token = _new_fit.set(code)
    try:
        with _cost_warning(frames=1):
            return BeamModel(sequences, abundances=abundances, **config)
    finally:
        _new_fit.reset(token)


def set_fit(model: BeamModel, fit: str) -> None:
    """Choose how ``model`` searches for its strengths from its next fit on.

    Changes nothing by itself: the model keeps its tables until something
    re-fits it. See :func:`build` for what ``"fast"`` is.
    """
    if not isinstance(model, BeamModel):
        raise TypeError(f"model must be a BeamModel, got {type(model).__name__}")
    _c.set_fit(model._handle(), _fit_code(fit))


def fit(model: BeamModel) -> str:
    """The way ``model`` searches for its strengths: ``"standard"`` or
    ``"fast"``."""
    if not isinstance(model, BeamModel):
        raise TypeError(f"model must be a BeamModel, got {type(model).__name__}")
    return FITS[int(_c.fit(model._handle()))]
