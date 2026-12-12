---
title: Supplying known values
description: Hand a model a value it would otherwise compute, see what a model holds and where it came from, and recompute what was supplied.
sidebar:
  order: 24
---

`BEAM.advanced` is for pipelines that build very many models. It offers two things: handing a
model a value it would otherwise compute, and choosing a faster search for a model's prior
strengths. Most code never needs either, and none of it is on `BeamModel`.

## Supplying a value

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

## A faster search for the strengths

When you do not pass `alpha`, BEAM finds each level's strength by maximising the evidence,
with about ninety evaluations per level. A model built with `fit="fast"` maximises the same
quantity with about a third of them.

```python
m = advanced.build(sequences, abundances=counts, fit="fast", alphabet="nt", order=3)
advanced.fit(m)                  # 'fast'
advanced.set_fit(other, "fast")  # for a model that exists: from its next fit on
```

`advanced.build` takes everything `BeamModel` takes, plus `fit`, which is `"fast"` or
`"standard"` and has no default. With `"standard"` it returns exactly the model `BeamModel`
returns.

| | Standard | Fast |
|---|---|---|
| Evaluations of the evidence per level | about 90 | about 30 |
| Strength, against the standard fit | the reference | within about 1e-4 in the log |
| Score, against the standard fit | the reference | within 1e-4 nats |
| Same counts give the same model | yes | yes |

The fast search looks on a grid one decade apart, then refines inside the best cell to the
standard search's tolerance. If that grid shows more than one peak, the level is given to the
standard search, so its strength is then the standard one exactly.

The choice belongs to the model:

- Every later fit of it (after `add_sequences`, `add`, `subtract`, `posterior`, `set_alpha()`)
  is searched the same way.
- A `copy()` is fitted the way its original is.
- It is not written to a file. A saved model loads with the strengths it was saved with, and
  as a standard model.
- A model made any other way than through `BEAM.advanced` uses the standard search.
