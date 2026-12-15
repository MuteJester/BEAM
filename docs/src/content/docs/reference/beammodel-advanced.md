---
title: "BeamModel: advanced methods"
description: The distribution of surprisal, power sums at any order, summaries per length and per position, the model's internal layout, and the objects these calls return.
sidebar:
  order: 1.5
---

The methods on this page are the building blocks behind the summaries on the
[BeamModel](/BEAM/reference/beammodel/) page. Each is computed over every sequence the model can
produce, without simulation, unless its row says otherwise.

Throughout, the **surprisal** of a sequence is $-\ln P(s)$, in nats: larger means rarer.

## The distribution of surprisal

| Method | Returns |
|---|---|
| `surprisal_moments(*, q=1.0, order=4)` | Raw moments of the surprisal: `order + 1` values, of which `[0]` is 1 and `[1]` is the mean. At `q = 1` the mean is the entropy. Another `q` weights each sequence by $P(s)^q$ instead of $P(s)$. |
| `surprisal_cumulants(*, q=1.0, order=4)` | Cumulants 1 to `order`: the mean, the variance, and the higher ones. |
| `surprisal_by_depth(*, q=1.0)` | Where along the sequence the surprisal arises. `by_depth` is the expected contribution of each position (listed in `depth`), `length_constant` is the part that belongs to the choice of length, $E[\ln Z(L) - \ln \pi(L)]$, and `total` is their sum, which is the mean surprisal. |
| `surprisal_distribution()` | The surprisal as a mixture over lengths: for each `length`, its `weight` $\pi(L)$ and the `mean`, `variance` and `std` of the surprisal among sequences of that length. |
| `surprisal_pdf(x)`, `surprisal_cdf(x)` | Density and distribution function of the surprisal read from that mixture, taking each length's part as a normal curve with the mean and variance above. A float for one `x`, an array for several. |
| `saddlepoint(x, *, tol=1e-9, max_iter=80)` | A saddlepoint approximation at each surprisal `x`: `pdf`, `cdf`, `sf` (the upper tail), the solved tilt `t`, and `converged`. Closer than `surprisal_pdf` and slower, since each point takes several passes over the model. Zero outside `surprisal_range()`. |
| `spectrum(*, measure="generated", length=None, bins=1024, spacing=None)` | The surprisal axis cut into `bins`: `surprisal` (left edge of each bin), `weights`, `spacing` and `total`. With `measure="generated"` each sequence counts by its probability and the weights sum to 1; with `"counting"` each counts once and they sum to the number of sequences. `length` restricts to one length. |
| `spectrum_pair(*, length=None, bins=1024, spacing=None)` | Both measures on one grid: `surprisal`, `counting`, `generated`, `spacing`. The same values as two `spectrum` calls, holding one working array instead of two. `generated / counting` in a bin is the mean probability of the sequences in it. |
| `spectra_by_length(*, measure="generated", max_length=None, bins=1024, spacing=None)` | Every length's spectrum on one shared grid: `surprisal`, `weights` (one row per length, zero for a length the model does not produce), `spacing` and `measure`. The rows add up to the pooled spectrum. |
| `accumulator_max()` | The range, in nats, that an automatically spaced grid has to span; every `spacing=None` above is sized from it. |

A spectrum places each sequence's weight on a grid, so its total and its mean surprisal are the
model's own, while a single bin holds weight from sequences up to `length + 1` bins away. More
`bins` narrows that. Working memory grows with `bins` and is checked against the
[memory budget](/BEAM/reference/runtime/) before anything is allocated.

## Power sums at any order

The sum $M(q) = \sum_s P(s)^q$ is what diversity is built from: the Hill number of order $q$ is
$D_q = M(q)^{1/(1-q)}$.

| Method | Returns |
|---|---|
| `log_mellin(q)` | $\ln M(q)$. `q = 0` gives the log of the number of sequences and `q = 1` gives 0. |
| `log_mellin_many(orders)` | `log_mellin` at every order in one call: the same values as separate calls, to the last bit. |
| `log_mellin_complex(orders)` | $\ln M(q)$ at complex orders. The real part is $\ln \lvert M(q) \rvert$ and the imaginary part its argument, so `np.exp(result)` is $M(q)$. |
| `log_mellin_line(re, im_start, im_step, n)` | The same at the `n` equally spaced orders `re + 1j * (im_start + k * im_step)`, faster than the general call, and equal to it to rounding. |
| `power_sum(q)` | $M(q)$ itself. It overflows to `inf` for `q` well below 1; use `log_mellin` there. |
| `cgf(t)` | $\ln E[e^{t \ln P}]$, the cumulant generating function of $\ln P$: equal to `log_mellin(1 + t)`. |
| `cgf_jet(t)` | For the surprisal $Y = -\ln P$: `K` $= \ln E[e^{tY}]$, equal to `log_mellin(1 - t)`, with its first and second derivatives `K1` and `K2`, from one pass. |
| `hill_curve(orders=None)` | `orders` and `hill`: Hill numbers along a curve for plotting. By default the orders run from 0 to 1 in steps of 0.1 and from 1 to 4 in steps of 0.25. |
| `effective_diversity()` | $D_1$, the same number as `hill_number(1)`. |

## Lengths and positions

| Method | Returns |
|---|---|
| `length_marginals()` | For each `length`: `counting` (the number of sequences, summing to the total), `generated` (their probability, summing to 1), and the `mean_surprisal` and `variance` of the surprisal at that length. |
| `length_moments(*, q=1.0, order=4)` | `length`, `share` and `moments`: each length's share of the distribution (at `q = 1`, the length probabilities) and the raw moments of the surprisal within it, `moments[L, k]`. `(share * moments[:, k]).sum()` is `surprisal_moments(q=q, order=k)[k]`. |
| `positional_banded(length, edges, *, counting=False, bins=512, spacing=0.0)` | The residue distribution at each position, separately for each band of surprisal: what sequences of this length look like at each level of rarity. `edges` are the band edges in nats, ascending; `n` edges make `n - 1` bands. Returns a `BandedMarginals`. |

A `BandedMarginals` holds:

| Member | Meaning |
|---|---|
| `marginals` | An array of (bands × positions × residues). Each row sums to 1, or is all zero where a band is empty. |
| `band_mass`, `fraction` | How much each band holds, and each band's share of what landed in any band. |
| `n_bands`, `edges`, `length`, `counting` | The number of bands, the edges as given, the length, and which measure was used. |
| `spacing` | The grid spacing used, in nats. |
| `position_mass`, `resolution_error` | Each band's mass measured again at every position, and how far those measurements disagree, as a fraction. A large `resolution_error` means the grid is too coarse for the bands: raise `bins`. |

With all sequences in one band, `positional_banded` returns what `positional_marginals` returns.

## The probability spectrum

`model.pseq_analysis()` returns a `PseqAnalysis`. It keeps every spectrum it builds, so asking
for the same one again costs nothing.

| Method | Returns |
|---|---|
| `histogram(bins=2048, *, measure="generated", length=None)` | One spectrum as a `Histogram`. |
| `histogram_pair(bins=2048)` | `{"counting": Histogram, "generated": Histogram}` on one grid. |
| `histograms_by_length(bins=2048, *, measure="generated", max_length=None)` | `{length: Histogram}`, all on the same grid. |
| `atoms(bins=2048, *, length=None)` | An `Atoms`: (probability, number of sequences) for each occupied bin. |
| `grid_spacing(bins)` | The bin width, in nats, used for that many bins. |
| `expected_richness(n, *, bins=2048)`, `novelty(n, *, bins=2048)` | The expected number of distinct sequences among `n` draws, and the chance that draw `n` is a sequence not drawn before. |
| `discovery_curve(draw_counts, *, bins=2048)` | `n`, `expected_richness`, `novelty` and `coverage` at many depths from one spectrum. |
| `log_mellin(q)`, `mellin(q)`, `cgf(t)` | $\ln M(q)$, $M(q)$ and $\ln M(1 - t)$. |
| `derivatives(q, order=4)` | `out[r]` $= \sum_s P(s)^q \, (\ln P(s))^r$ for `r` up to `order`. |
| `moments(order=4)` | `mass`, `mean`, `variance`, `std`, `skewness` and `kurtosis` of the surprisal. |
| `length_marginals()`, `length_profile()` | Per length: `counting`, `generated`, `mean_surprisal` and `variance`; or `mass`, `mean`, `variance` and `std`. |
| `length_derivatives(q, order=0)` | `{length: array}`: the sums of `derivatives`, restricted to each length. |
| `true_min_surprisal`, `true_max_surprisal` | The smallest and largest surprisal of any sequence. |
| `diversity_under_edge_thresholds(thresholds)` | Not available for a `BeamModel`, which has no edges to remove: raises `NotImplementedError`. |

A `Histogram` holds one spectrum:

| Member | Meaning |
|---|---|
| `surprisal`, `weights` | Left edge of each bin, and the weight in it. |
| `measure`, `length` | `"generated"` or `"counting"`, and the length it is restricted to (`None` for all). |
| `q` | The power of $P(s)$ each sequence is weighted by: 1 for the generated measure, 0 for counting. |
| `grid_spacing`, `max_rounding_error` | The bin width in nats, and the furthest a sequence's weight can sit from its own surprisal. |
| `true_max_surprisal` | The largest surprisal of any sequence, which the grid may not reach exactly. |
| `total_mass`, `normalized_weights` | The sum of `weights`, and `weights` divided by it. |
| `mean`, `variance`, `std` | Mean, variance and standard deviation of the surprisal on this grid. The mean is the model's own; the variance is slightly larger than `surprisal_moments` gives, by the width of the bins. |
| `cdf(x)`, `pdf(x)`, `quantile(probability)` | Distribution function, density and quantiles read from the grid. |

An `Atoms` describes the model as (probability, number of sequences) pairs, the input to
[publicness spectra](/BEAM/guides/publicness/) and to
[`repertoire_likelihood`](/BEAM/reference/likelihood/):

| Member | Meaning |
|---|---|
| `probabilities`, `multiplicities` | For each occupied bin, the probability of a sequence in it and how many sequences it holds. `as_arrays()` returns the pair. |
| `surprisal`, `grid_spacing`, `length` | The bins' surprisal, the bin width, and the length restriction if any. |
| `support_size`, `mass` | The total number of sequences, and their total probability: 1 without a length restriction. |
| `expected_richness(n)`, `novelty(n)`, `coverage(n)` | Among `n` draws: the expected number of distinct sequences, the chance that draw `n` is new, and the probability carried by the sequences seen. |
| `expected_frequency(n, r)` | The expected number of distinct sequences drawn exactly `r` times in `n` draws. |
| `discovery_curve(draw_counts)` | `n`, `expected_richness`, `novelty` and `coverage` at many depths at once. |

For these quantities without a grid, use [`ExactOccupancy`](/BEAM/reference/exact-occupancy/).

## Calibration

`calibrate` and `calibrate_against` return a `Calibration`: for each length, the distribution of
the surprisal among sequences of exactly that length.

| Member | Meaning |
|---|---|
| `surprisal`, `spacing`, `bins` | The grid: left edge of each bin, the bin width in nats, and the number of bins. |
| `survival`, `lower` | Per length, the upper tail $P(U \ge u)$ at each bin and the lower tail up to and including each bin. Each is summed from its own end, so a very small tail on either side keeps its digits. |
| `prior`, `max_length`, `lengths` | The length probabilities, the model's maximum length, and the lengths covered. |
| `pvalue(length, surprisal, *, tail="upper", bounds=False)` | The share of sequences of that length at least as surprising (`tail="lower"`: at most as surprising). `bounds=True` returns the bracket the grid guarantees around it. A length that is not covered returns 1.0. |
| `scale(length, surprisal, *, method="pvalue", tail="upper", bounds=False)` | $-\log_{10}$ of that share: 2 means the rarest 1% at that length. `method="robust"` returns (surprisal − median) / interquartile range instead. |
| `quantile(length, probability)`, `median(length=None)`, `iqr(length=None)` | Quantiles of the surprisal at a length; `None` pools over lengths. |
| `pooled_survival` | The upper tail pooled over lengths, weighted by the length probabilities. |
| `resolution(length)`, `resolution_floor` | How far, in nats, the grid can place a sequence's weight from its own surprisal at that length, `(length + 1) * spacing`; and the smallest tail probability the grid can tell from zero. |
| `bins_per_residue`, `is_fine_grained` | `bins / max_length`, and whether that is at least 16. Where it is not, read deep tails with `bounds=True` or build the calibration with more `bins`. |

## Finding the unusual residue

```python
from BEAM import attribute, ScaleIndex

where = attribute(model, "CASSLGQGNTEAFF")
index = ScaleIndex.build(model)
index.score(model, ["CASSLGQGNTEAFF", "CASSLGQGWWEAFF"])
```

`attribute(model, sequence)` returns an `Attribution`, which says where in a sequence the
surprisal is concentrated:

| Field | Meaning |
|---|---|
| `sequence`, `spellable` | The sequence, and whether the model gives it a non-zero probability. |
| `residue` | The surprisal of each residue. |
| `gap` | The running disagreement between the two experts at each of the `length + 1` gaps between residues. |
| `site`, `gap_site` | The residue most likely to be the odd one, and the gap a residue is most likely missing from. |
| `bracket` | `(lo, hi)`, an inclusive window of residues shown to contain a single change, or `None`. |

A `ScaleIndex` combines three views of a sequence (its total surprisal, the disagreement
between the two experts along it, and how it compares with its one-change neighbours) into one
score per sequence.

| Member | Meaning |
|---|---|
| `ScaleIndex.build(model, *, calibration=None, n_sim=20000, seed=0, lengths=None)` | Builds the index for a model. Two of the three views are calibrated on `n_sim` sequences drawn from the model at each length, so this part is simulated and `seed` fixes it. |
| `score(model, sequences)` | $-\log_{10}$ of the combined p-value: 2 marks the 1% most unusual at every covered length, the same reading as `scale_score`. |
| `channels(model, sequences)` | The three p-values before combining, as arrays keyed `"U"`, `"X"` and `"L"`. |
| `lengths`, `calibration`, `n_sim`, `seed` | The lengths covered, and what the index was built from. |

## Prior strengths from held-out data

By default a model chooses its prior strengths from its own counts. `fit_alpha` chooses them
instead by how well the model predicts reads it was not built on.

```python
from BEAM import fit_alpha, BeamModel

fit = fit_alpha(sequences, counts)
model = BeamModel(sequences, abundances=counts, alpha=fit.alpha, alpha_length=fit.alpha_length)
```

```python
fit_alpha(sequences, abundances=None, *, held_out=None, fraction=0.5, seed=0,
          bounds=(1e-3, 1e12), sweeps=2, tol=0.05, **config)
```

| Parameter | Meaning |
|---|---|
| `sequences`, `abundances` | The repertoire, as for `BeamModel`. Counts must be integers when the repertoire's own reads are split. |
| `held_out` | `(sequences, counts)` of another repertoire to predict. `None` splits this repertoire's reads instead: `fraction` of each sequence's reads build the model and the rest are predicted, with `seed` fixing the split. |
| `bounds`, `sweeps`, `tol` | The search range of every strength, the number of passes over the strengths, and the stopping width in $\ln \alpha$. |
| `**config` | Passed to `BeamModel` (`order=`, `max_length=`, …). |

It returns an `AlphaFit`:

| Field | Meaning |
|---|---|
| `alpha`, `alpha_length` | The fitted strengths, to pass to `BeamModel`. |
| `held_out_log_lik`, `default_log_lik` | Mean log probability per held-out read at the fitted strengths, and at the strengths the model would have chosen itself. |
| `split`, `fraction`, `seed` | `"thinning"` (the repertoire's own reads) or `"external"` (another repertoire), with the share built on and the seed of the split. |
| `n_evaluations` | How many times the model was rebuilt during the search. |

## Layout and checks

| Member | Meaning |
|---|---|
| `n_states` | States per position of the model's graph: the number of possible contexts, `(n_residues + 1) ** order`. |
| `n_cells`, `n_nonzero_cells` | Cells in the two experts' tables, and how many hold a count. `n_nonzero_cells` is not available after `compact()`. |
| `topology(length)` | The graph a sequence of one length passes through: `n_nodes`, `n_edges`, `nodes_by_layer`, `max_layer_nodes`, `mean_layer_nodes` and `density`. |
| `transition_rows(length, position, *, log=False)` | For each context that can precede `position`, the distribution of the residue there in sequences of `length`: an array of (contexts × residues). Contexts are listed in the alphabet's order, oldest residue first. |
| `log_partition_by_layer(length)` | $\ln Z(L)$ accumulated position by position: `length` running values whose differences are each position's share, the last being `log_partition(length)`. |
| `is_dag` | Always `True`: positions are ordered, so the model's graph has no cycles. |
| `pgen_diagnostics()` | A check that the model is a probability distribution: `total_mass` ($\sum_s P(s)$) and `length_prior_mass` ($\sum_L \pi(L)$), both 1, with `max_abs_deviation` and `is_proper`. |
| `variant` | `"beam"`: the kind of model, for tables that list several. |
