"""Scoring across models."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .. import _cbeam as _c
from .facade import BeamModel


def log_pseq_matrix(models: Iterable[BeamModel],
                    sequences: Iterable[str]) -> np.ndarray:
    """:meth:`BeamModel.log_pseq` of every sequence under every model.

    Returns a ``(len(models), len(sequences))`` float64 array whose row ``i``
    is ``models[i].log_pseq_batch(sequences)``, to the bit, from one call:
    the sequences are read once and every (model, sequence) pair is scored
    in one parallel loop. The models need not share an alphabet, an order or
    a length; a sequence a model cannot read scores ``-inf`` under it.

    Example:
        >>> scores = BEAM.log_pseq_matrix(families, new_sequences)
        >>> best_family = scores.argmax(axis=0)
    """
    if isinstance(models, BeamModel):
        raise TypeError("log_pseq_matrix() takes a list of models; for one "
                        "model use its log_pseq_batch()")
    models = list(models)
    for m in models:
        if not isinstance(m, BeamModel):
            raise TypeError(f"log_pseq_matrix() takes BeamModel objects, got "
                            f"{type(m).__name__}")
    if isinstance(sequences, (str, bytes)):
        raise TypeError("log_pseq_matrix() takes a list of sequences, not "
                        "one string")
    seqs = list(sequences)
    # `_g` finalizes a model that owes it.
    raw = _c.log_pseq_matrix([m._g for m in models], seqs)
    return np.frombuffer(raw, dtype=np.float64).reshape(
        len(models), len(seqs)).copy()


def log_pseq_by_position_matrix(models: Iterable[BeamModel],
                                sequences: Iterable[str]) -> np.ndarray:
    """:meth:`BeamModel.log_pseq_by_position` of every sequence under every
    model.

    Returns a ``(len(models), len(sequences), longest)`` float64 array whose
    slab ``k`` is ``models[k].log_pseq_by_position_batch(sequences)``, to the
    bit: per-position scores, ``nan`` past each sequence's end. Every model
    must be able to read every sequence.

    Example:
        >>> scores = BEAM.log_pseq_by_position_matrix(models, sequences)
        >>> scores[2, 0]                 # sequence 0 under model 2, by position
    """
    if isinstance(models, BeamModel):
        raise TypeError("log_pseq_by_position_matrix() takes a list of "
                        "models; for one model use its "
                        "log_pseq_by_position_batch()")
    models = list(models)
    for m in models:
        if not isinstance(m, BeamModel):
            raise TypeError(f"log_pseq_by_position_matrix() takes BeamModel "
                            f"objects, got {type(m).__name__}")
    if isinstance(sequences, (str, bytes)):
        raise TypeError("log_pseq_by_position_matrix() takes a list of "
                        "sequences, not one string")
    seqs = list(sequences)
    width = max((len(s) for s in seqs if isinstance(s, str)), default=0)
    out = np.empty((len(models), len(seqs), width), dtype=np.float64)
    for k, m in enumerate(models):
        out[k] = m.log_pseq_by_position_batch(seqs)
    return out
