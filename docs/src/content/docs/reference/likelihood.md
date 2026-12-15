---
title: Repertoire likelihood
description: The probability of a whole repertoire under a model, its factorisation into interpretable pieces, and the observed clone-size spectrum against the model's expectation.
sidebar:
  order: 8
---

```python
from BEAM import repertoire_likelihood, pair_likelihood, abundance_spectrum

r = repertoire_likelihood(model, sequences, counts)
r.log_likelihood                      # ln P(repertoire | model)
for piece in r.pieces:
    print(piece.name, piece.log_prob, piece.exact)
```

A repertoire of $N$ cells is $N$ independent draws from the model, so

$$
\ln P(R \mid M) = \ln N! - \sum_s \ln c_s! + \sum_s c_s \ln P(s)
$$

where $c_s$ counts the cells carrying sequence $s$. The first two terms do not depend on the
model, so they cancel when two models score the same repertoire. Build the model with
`abundances=` and pass the same kind of counts, so that $P(s)$ is the chance that one cell
carries $s$; counts must be positive integers, and repeated sequences are merged.

## Pieces

The total factors, given $N$, into a chain of pieces, each answering one question, available as
`r.pieces` or by name with `r.piece(name)`:

| Piece | Asks |
|---|---|
| `richness` | how many distinct sequences there are; also gives `observed` against `expected`. |
| `identity` | which sequences they are. |
| `profile` | how the counts are distributed (how many sequences are seen once, twice, …); also gives `observed` against `expected`. |
| `assignment` | which sequence has which count. |

Each piece's `exact` flag says whether it is computed directly (`True`) or by a saddlepoint
approximation (`False`), with `error` its size in nats. The pieces add up to `log_likelihood`.
A piece that cannot be computed, for example where the model makes an observed abundance pattern
nearly impossible, raises `LikelihoodPieceError`; the total likelihood is unaffected.

```python
repertoire_likelihood(model, sequences, counts, *, bins=8192, profile_edges="auto",
                      atoms=None, atoms_coarse=None)
```

On a model of order 4 over amino acids the default `bins=8192` needs more than the default
memory budget and raises `BudgetExceeded`, which names the amount: raise the budget with
`BEAM.set_memory_budget`, or pass a smaller `bins`. See
[Threads and memory](/BEAM/reference/runtime/).

When scoring many repertoires against one model, compute the model's probability spectrum once
and pass it: `atoms=model.pseq_analysis().atoms(8192)` and
`atoms_coarse=model.pseq_analysis().atoms(4096)`.

## Two repertoires

`pair_likelihood(model, sequences_1, counts_1, sequences_2, counts_2)` scores two repertoires
under one model; `log_likelihood` is the sum of the two totals. Its pieces (`richness`,
`sharing`, `identity`, `profile`, `assignment`) add up to `poissonized_log_likelihood`, with
each repertoire's total left free, and `sharing` compares the number of sequences the two share
(`n_shared`) with the model's expectation.

## The clone-size spectrum

`abundance_spectrum(model, sequences, counts)` gives, for each clone size $k$, the observed
number of sequences seen $k$ times against the model's expected number and its standard
deviation, computed directly from the model, and their $z$-score (`nan` where fewer than 10
sequences are expected).

The likelihood is `-inf` only if the model cannot represent one of the sequences at all: a
character outside its alphabet, or a length beyond its maximum.

## What the calls return

`repertoire_likelihood` returns a `RepertoireLikelihood`, and `pair_likelihood` a
`PairLikelihood` with the same fields, of which `n_reads`, `n_unique` and `n_unspellable` then
hold one entry per repertoire:

| Field | Meaning |
|---|---|
| `log_likelihood` | $\ln P$ of the counts when the $N$ cells are independent draws from the model. |
| `poissonized_log_likelihood` | The same when the total is left free, each sequence's count being Poisson with mean $N P(s)$. This is what the pieces add up to. |
| `log_prob_total_reads` | The difference between the two: the log probability that the free total equals $N$. |
| `pieces`, `piece(name)` | The pieces in order, as `Piece` objects, and one of them by name. |
| `n_reads`, `n_unique` | $N$ and the number of distinct sequences, after repeated sequences were merged. |
| `n_unspellable` | Sequences the model gives probability zero. |
| `model_mass` | The total probability of the model's spectrum: 1 for a model over all its sequences. |
| `bins`, `profile_edges` | The spectrum bins behind the approximated pieces (`None` when `atoms=` was passed), and the lower edges of the abundance bins. |
| `n_shared` | `PairLikelihood` only: distinct sequences present in both repertoires. |
| `shared_counts_log_prob`, `private_counts_log_prob` | `PairLikelihood` only: the log probability of the counts given which sequences were seen, for the sequences in both repertoires and for the rest. |

A `Piece` has:

| Field | Meaning |
|---|---|
| `name`, `question` | The piece's name, and the conditional probability it is, in words. |
| `log_prob` | Its natural log. |
| `exact`, `method`, `error` | Whether it is computed directly, how it was obtained, and the size of the approximation in nats. |
| `observed`, `expected` | What the piece is about, where it has a summary (the number of distinct sequences, the number shared, the number of sequences in each abundance bin), and the model's expectation of it. |

`abundance_spectrum(model, sequences, counts, *, counts_wanted=None, max_count=None)` returns an
`AbundanceSpectrum`:

| Field | Meaning |
|---|---|
| `counts` | The clone sizes $k$, ascending. |
| `observed`, `expected`, `sd` | The number of sequences seen exactly $k$ times, the model's expected number, and its standard deviation. |
| `z` | `(observed - expected) / sd`, or `nan` where too few sequences are expected for it to mean anything. |
| `n_sequences`, `n_reads` | The repertoire's distinct sequences and total count. |
| `expected_reads` | The total count the model expects from these sequences, to read beside `n_reads`. |

With `profile_edges="auto"`, the abundance bins are chosen by
`auto_profile_edges(lam, max_count, min_expected=5.0)`: clone sizes are merged upward from 1
until the model expects at least `min_expected` sequences in each bin, the last bin being open
ended. `lam` holds each sequence's expected count, $N P(s)$.
