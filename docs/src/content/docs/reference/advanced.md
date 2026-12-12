---
title: Supplying known values
description: Hand a model a value it would otherwise compute, see what a model holds and where it came from, and recompute what was supplied.
sidebar:
  order: 24
---

`BEAM.advanced` is for pipelines that build very many models and already know a model's
value, because they built the same model before. Most code never needs it, and none of it is on
`BeamModel`.

```python
from BEAM import advanced

advanced.provide(model, accumulator_max=31.2)   # hand over a value you already know
advanced.known(model)                           # what the model holds, and its source
# {'accumulator_max': Known(value=31.2, source='supplied')}
advanced.verify(model)                          # recompute what was supplied
# {}
```

## What can be supplied

| Name | What it is | Saves |
|---|---|---|
| `accumulator_max` | What `model.accumulator_max()` returns: the number every automatically spaced grid is laid out from (`spectrum`, `histogram`, `calibrate`, `calibrate_against`, `lower_tail_against`) | One sweep of every length |

BEAM computes this itself the first time it is needed and remembers it, so supplying it only
helps when the model is new and the value is already in hand.

## `provide(model, **values)`

The value is used as given. BEAM cannot check it without doing the work the value is there to
save, so a wrong value gives a wrong grid and wrong results from it. Two things keep that
visible:

- `known` always reports a supplied value as `"supplied"`.
- If the model has already computed the value itself, `provide` compares: the same number is
  accepted, a different one raises `ValueError` naming both.

A value must be a finite, positive number. Supplying again replaces what was supplied.

## `known(model)`

Returns `{name: Known(value, source)}` for the values the model holds, with `source` either
`"computed"` or `"supplied"`. Empty for a model that has not been asked. Computes nothing.

## `verify(model)`

Recomputes every supplied value and returns `{name: Mismatch(supplied, computed)}` for each one
that differs, to the last bit, from what BEAM computes; `{}` when all are right. Afterwards the
model holds BEAM's own value. It costs the sweep `provide` saved, so use it in a test of your
pipeline rather than in the pipeline.

## How long a supplied value lasts

Exactly as long as what BEAM remembers for itself. It is dropped when the model changes
(`add_sequences`, `remove_sequences`, `add`, `subtract`, `posterior`, `set_alpha`) and by
`drop_caches()`, and a `copy()` of a model starts with nothing.
