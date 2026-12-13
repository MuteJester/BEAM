---
title: Diversity at equal depth
description: Hill-number profiles of several repertoires, each resampled to a common sequencing depth first.
sidebar:
  order: 7
---

```python
from BEAM import depth_matched_hill_profiles

r = depth_matched_hill_profiles(
    [seqs_a, seqs_b],                # distinct sequences of each repertoire
    [counts_a, counts_b],            # integer template (or cell) counts
    n_bootstraps=20, seed=1,
)
r.depth                     # the common depth: the smallest total count
r.profiles                  # repertoire x resample x Hill order
r.resampling_band(5, 95)    # the spread over resamples
```

A diversity profile depends on how deeply a repertoire was sequenced, so comparing two
repertoires of different depths compares their depths as much as their diversity. This function
draws the smallest total count from each repertoire, with replacement and in proportion to its
counts, builds a model from each draw, and returns the Hill numbers of each model. See
[How diverse is my sample, really?](/BEAM/guides/diversity/).

```python
depth_matched_hill_profiles(repertoires, abundances=None, *, n_bootstraps=20, orders=None,
                            seed=None, weighting="abundance", n_workers=None, **config)
```

| Parameter | Meaning |
|---|---|
| `abundances` | Positive integer counts, one per sequence; `None` counts each sequence once. |
| `orders` | Hill orders to compute; default 0 to 3 in steps of 0.1. |
| `weighting` | `"abundance"` builds each resample's model from its counts; `"presence"` counts each distinct sequence drawn once. |
| `seed` | The same seed gives the same draws; `None` draws a fresh seed and records it in `r.seed`. |
| `n_workers` | How many resamples are fitted at once; the result does not depend on it. |
| `**config` | Passed to `BeamModel` (`order=`, `alphabet=`, …). |

List each sequence once and give counts, not frequencies; sequences the model cannot take
(outside its alphabet or longer than `max_length`) must be filtered out first. The common depth
depends on every repertoire passed, so compare profiles from one call.

`resampling_band(lo=5, hi=95)` returns the `lower`, `median` and `upper` profile of each
repertoire over its resamples. It describes how much the result moves between resamples; it is
not a confidence interval for the repertoire's true diversity.

## What the call returns

A `DepthMatchedProfiles`:

| Field | Meaning |
|---|---|
| `profiles` | An array of (repertoires × resamples × orders): the Hill number of each resample's model at each order. |
| `orders`, `n_orders` | The Hill orders, and how many there are. |
| `depth` | The common depth every resample draws: the smallest total count among the repertoires. |
| `n_repertoires`, `n_bootstraps` | How many repertoires were compared, and the resamples drawn from each. |
| `weighting`, `seed`, `config` | The weighting used, the seed the draws came from, and the model configuration of every resample. |
| `n_templates`, `n_distinct` | Each repertoire's total count and its number of distinct sequences. |
| `n_distinct_drawn` | The number of distinct sequences each resample reached, per repertoire and resample. |

`resampling_band` returns a `ResamplingBand`: `lower`, `median` and `upper`, each an array of
(repertoires × orders); the percentiles `lo` and `hi` they span; and the `orders`, `depth` and
`n_bootstraps` of the result they came from.
