---
title: Mixture
description: Probability mixtures of several models, the object diversity across a group of repertoires is defined on.
sidebar:
  order: 5
---

```python
from BEAM import Mixture

group = Mixture([donor_a, donor_b, donor_c])          # equal weights
group = Mixture([donor_a, donor_b], weights=[0.7, 0.3])
```

The distribution $\bar P(s) = \sum_i w_i P_i(s)$: pick member $i$ with probability $w_i$, then a
sequence from that member. This is different from pooling counts with `merged`, which can join
stretches of sequence from different members into sequences no member writes; see
[Merging counts or mixing models](/BEAM/explanations/which-model/#merging-counts-or-mixing-models).

All members must share alphabet, order and maximum length (otherwise `IncompatibleMembers`).
Weights must be non-negative and sum to 1; they are refused, not rescaled, when they do not.

## Diversity

| Method | Returns | How it is computed |
|---|---|---|
| `hill_number(q)`, `hill_numbers(orders)` | Effective number of sequences of the mixture at order `q`. | Directly, over every sequence, for `q = 0` and every integer `q ≥ 2`. Other orders raise `UnsupportedOrder`; at `q = 1` use `entropy_bounds()`. |
| `alpha_diversity(q)` | The diversity of a typical member: the members' Hill numbers averaged by the power mean of order $1 - q$ (harmonic at $q = 2$). | Directly. |
| `beta_diversity(q)` | `.beta`, `.gamma`, `.alpha`: how many effectively distinct members the group has, from 1 to the number of members. | Directly, at the same orders. At `q = 1`, `.lower` and `.upper` give guaranteed bounds and `.beta` is `None`; `samples=` adds a sampled `.estimate`. |
| `entropy_bounds()` | Guaranteed lower and upper bounds on the Shannon entropy ($q = 1$), in nats: the weighted mean of the members' entropies, and that plus the entropy of the weights. | Directly. |
| `entropy_estimate(n=10000, seed=None)` | A sampled estimate of the Shannon entropy, with its standard error. | By sampling, and labelled as such. |
| `support_size()` | `.value`: the number of distinct sequences at least one member can produce. `support_size(exact=False)` returns only its bounds `.lower` and `.upper`, at no cost. | Directly, for up to 64 members. |

Why $q = 1$ is treated differently: see
[Computed, not simulated](/BEAM/explanations/computed-not-simulated/#bounds-instead-of-an-approximation).

The cost grows with the number of members $M$: every quantity at an integer order $q \ge 2$ takes
one sweep over the sequences for every combination of $q$ members, $M(M+1)/2$ at $q = 2$. Time
one `log_inner_product(0, 1)` on your own models before computing a large `gram_matrix()`; with
many large members, holding the models in memory runs out before the sweeps do.

## Scoring and drawing

| Method | Returns |
|---|---|
| `pseq(seq_or_list, log=False)`, `log_pseq(seq)` | Probability of a sequence (or of each in a list) under the mixture. |
| `sample(n, *, seed=None)` | `n` sequences drawn from the mixture. |
| `member_weights(length)` | The members' weights among sequences of one length, $w_i \pi_i(L) / \bar\pi(L)$. |

## Overlap between members

| Method | Returns |
|---|---|
| `gram_matrix()`, `log_gram_matrix()` | $G_{ij} = \sum_s P_i(s) P_j(s)$: the chance that one draw from member $i$ and one from member $j$ are the same sequence. |
| `bhattacharyya_coefficient(i, j)`, `bhattacharyya_matrix()` | $\sum_s \sqrt{P_i(s) P_j(s)}$, from 0 (no shared sequence) to 1 (identical members). |
| `hellinger_distance(i, j)` | $\sqrt{1 - \text{BC}_{ij}}$, a distance between two members. |
| `log_bhattacharyya(i, j)`, `log_bhattacharyya_matrix()` | The Bhattacharyya coefficient on the log scale, for one pair or for all pairs: 0 for identical members, `-inf` for members that share no sequence. |
| `log_bhattacharyya_pairs(pairs)` | The same for a list of `(i, j)` pairs, one value per pair; cheaper than the matrix when only some pairs are needed. |
| `log_inner_product(*members)`, `inner_product(*members)` | $\ln \sum_s \prod_f P_f(s)$ over the members named, and the sum itself. For two members it is an entry of the Gram matrix. |
| `log_power_product(*members, exponents=None)` | $\ln \sum_s \prod_f P_f(s)^{a_f}$, with one exponent per member named. `exponents=(0.5, 0.5)` is the Bhattacharyya coefficient; an exponent of 0 leaves that member out. |
| `log_power_product_by_length(*members, exponents=None)` | The same split by sequence length: entry `L` covers the sequences of length `L`, and the entries add up, as logs, to the total. It shows how much of an overlap comes from the length distributions agreeing. |
| `log_power_product_by_position(*members, length, exponents=None)` | The same at one length, split by position: `(by_position, sink, const, total)`, where `total == const + by_position.sum() + sink`. |
| `log_power_sum(q)` | $\ln \sum_s \bar P(s)^q$ of the mixture, for an integer `q ≥ 2`. |
| `n_members`, `members`, `weights` | The number of members, the member models, and the mixing weights. |

## What the calls return

`beta_diversity` returns a `BetaDiversity`:

| Field | Meaning |
|---|---|
| `order` | The Hill order $q$. |
| `gamma`, `alpha`, `beta` | The diversity of the mixture, the diversity of a typical member, and their ratio. `gamma` and `beta` are `None` at an order with no direct formula ($q = 1$). |
| `lower`, `upper`, `exact` | Guaranteed bounds on beta; they equal `beta` when `exact` is `True`. |
| `estimate`, `stderr` | A sampled beta and its standard error, filled in only when `samples=` was given. |

`entropy_bounds` returns an `EntropyBounds`, and `entropy_estimate` an `EntropyEstimate`:

| Field | Meaning |
|---|---|
| `EntropyBounds.lower`, `.upper` | The two bounds, in nats. |
| `EntropyBounds.weight_entropy`, `.width` | The entropy of the mixing weights, which is the distance between the bounds. |
| `EntropyBounds.brackets(value)` | Whether a value lies between the bounds. |
| `EntropyBounds.exact` | `True`: both bounds are computed directly. |
| `EntropyEstimate.value`, `.stderr` | The sampled entropy and its standard error, in nats. |
| `EntropyEstimate.n_samples`, `.seed` | How many sequences were drawn, and the seed, so the draw can be repeated. |
| `EntropyEstimate.bounds` | The `EntropyBounds` of the same mixture, which the estimate lies between. |
| `EntropyEstimate.diversity` | `exp(value)`, the estimated $D_1$ of the mixture. |
| `EntropyEstimate.exact` | `False`: the value is sampled. |

`support_size` returns a `SupportSize`:

| Field | Meaning |
|---|---|
| `value` | The number of distinct sequences, or `None` when only bounds were asked for. |
| `lower`, `upper` | The largest member's count, and the sum of the members' counts. |
| `exact` | Whether `value` is filled in. |
| `peak_states` | The most working states any position needed, which is what limits how many members a direct count can take. |
