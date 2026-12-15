# Changelog

All notable changes to BEAM are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and BEAM uses
[Semantic Versioning](https://semver.org/): see [`RELEASING.md`](RELEASING.md)
for what counts as a breaking change, including changes to the model file
format.

## [Unreleased]

Nucleotide models now hold reads of up to 512 bases, and building a model is
several times faster. Format-9 model files still load. Scores and every
quantity derived from the partition functions agree with 0.9.0 to about
thirteen significant digits rather than to the last bit; that and the other
exceptions are listed under Changed.

### Added
- Changing a model in place: `add_sequences` and `remove_sequences` take raw
  sequences, and they, `add` and `subtract` accept `finalize=False` to
  postpone the rebuild to `finalize()` or to the next call that needs the
  model. The result is the model built from scratch, to the bit.
- `lengths=` on the constructor: `"observed"` prepares only the lengths in
  the data, with exactly their observed frequencies, and a list prepares
  exactly the lengths listed. A length that was not prepared scores `-inf`.
- Nucleotide models at order 1 and order 0. At order 0 each expert is one
  residue distribution per position. `coarsened(order)` derives a
  lower-order model from a model's counts.
- Scoring helpers: `BEAM.log_pseq_matrix` and
  `BEAM.log_pseq_by_position_matrix` (many models at once),
  `log_pseq_by_position_batch`, `log_pseq_ratio_by_position`,
  `log_pseq_region` (a stretch of a sequence, and one stretch given
  another), `log_pseq_substitutions` (every single-residue change),
  `log_pseq_leave_one_out` and `consensus`.
- `calibrate_against(source)`: the exact distribution of one model's score
  among another model's sequences, with `tail="lower"` on `pvalue`, `scale`
  and `scale_score` for the share that scores at least as well.
- `calibrate_against` takes a source of lower order than the model (an
  order-0 or order-1 background for an order-3 model), read as the same
  distribution with conditionals that ignore the extra context. Same-order
  results are unchanged to the bit, and the calculation is about twice as
  fast.
- `bounds=True` on `pvalue`, `scale` and `scale_score`: the two values the
  true tail probability lies between, at any grid resolution. A
  `Calibration` reports its grid through `bins`, `spacing`,
  `bins_per_residue`, `is_fine_grained` (at least 16 bins per residue of
  `max_length`) and `resolution(length)`.
- Reading only the lower tail of a cross-model null: `max_surprisal=` on
  `calibrate_against` keeps the grid up to a cap, with every read at or
  below it equal to the full calibration's, and `bound="upper"` rounds each
  step down so the tail it returns is an upper bound on the true one.
  `lower_tail_against(source, length, scores)` is both in one call. Cost
  grows with the cap instead of with the whole grid.
- `log_evidence()`: the log evidence the prior strengths are fitted to, at
  the model's own strengths or at given ones.
- Nucleotide models of up to 512 bases, which covers the ~400-base reads
  this was built for with room to spare. Amino-acid models keep their
  limit of 255 residues.
- `BEAM.BeamPerformanceWarning`, raised before a build that costs far more
  than it looks. Finalizing runs one partition-function computation for every
  length from 1 to `max_length`, not only the observed ones, so the cost grows
  with the square of `max_length`: about 24 times the nucleotide default at
  400. The cost is unchanged and only announced.
- `BEAM.pretrained.MODEL_FORMATS_READ`, the set of model-file formats this
  build reads.
- `BEAM.advanced`, a module for pipelines that build very many models:
  `provide(model, accumulator_max=...)` hands a model a value it would
  otherwise sweep for, `known(model)` says what a model holds and whether
  BEAM computed it or it was supplied, and `verify(model)` recomputes what
  was supplied. A supplied value is used as given and lasts as long as what
  the model remembers for itself. Nothing is added to `BeamModel`.
- `BEAM.advanced.build(..., fit="fast")`: a model whose prior strengths are
  found with about a third of the evaluations of the evidence. It maximises
  the same quantity to the same tolerance, and agrees with the standard fit
  to about 1e-4 in the log of a strength and within 1e-4 nats in a score; a
  level whose coarse grid shows more than one peak is fitted by the standard
  search. The choice stays with the model through later changes and
  `copy()`, is reported by `advanced.fit` and changed by `advanced.set_fit`,
  and is not saved. Every model made any other way is fitted as before, to
  the bit.
- Documentation for AI assistants. `BEAM.llms_txt()` returns an index of every
  public class, method and function with its signature and one line on what
  it does, from the installed package and without a network. The site serves
  the same index as `llms-api.txt`, and every page again as plain Markdown at
  its address plus `index.html.md`, linked from `llms.txt`.

### Changed
- **Numbers move in the last digits.** The partition functions are now summed
  as products of exponentiated table rows instead of one exponential per
  edge. The two are the same quantity rounded in different places, so a
  log-probability, an entropy or a Hill number can differ from 0.9.0's in
  about the fourteenth significant digit: over 22,386 values on nine models
  the largest change in a score or a log partition function was 2.8e-14,
  78% of the values did not change at all, and seeded samples were identical.
  Measured against the same recurrence in extended precision the old and new
  sums are equally accurate. Code that compares results from two releases for
  exact equality will see a difference; code that compares to a tolerance
  will not.
- **Building, loading and tempering a model are faster**, because all three
  finalize it. One 100-base sequence at order 6 and `max_length=100` builds in
  1.4 s where it took 29 s (0.23 s against 3.6 s on sixteen threads), and a
  5,000-sequence amino-acid model at order 4 in 4.8 s where it took 17 s.
  Results do not depend on the thread count or on the memory budget, as
  before.
- **Entropy, Hill numbers, path counts, the surprisal range and sampling are
  faster on nucleotide models**, and a little faster on amino-acid ones, with
  results identical to the bit. Each sweeps every length over the same table
  rows, and they now find those rows through an index built by the first of
  them and kept in the model's cache. On one 100-base sequence at order 6 and
  `max_length=100`: `entropy()` in 16 s where it took 42 s (2.6 s against
  4.4 s on sixteen threads) and `sample(1000)` in 24 s where it took 66 s
  (3.8 s against 7.4 s). On a 5,000-sequence amino-acid model at order 4,
  about 1.2 times faster on one thread. `live_cache_bytes` now includes the
  index, 37 MB on that nucleotide model, and `drop_caches()` releases it.
- **The first analytic asked of a model is faster**, with results identical
  to the bit. It is the one that finds which states each length can reach,
  and it now does so without reading a table: the model's tables are checked
  once for a cell of probability zero, which no built model has, and the
  list is written in order rather than sorted. On a freshly built model
  `path_count()` takes between a quarter and two fifths of the time it did,
  `surprisal_range()` about three fifths and `entropy()` about three
  quarters. Later calls reuse the list and are unchanged.
- **Small models build two to three times faster**, with results identical
  to the bit. Fitting the prior's strengths computed the same term once per
  cell and took its working memory once per evaluation, and packing a table
  took scratch for the largest table possible; a family of a few sequences
  paid for all of it. On a nucleotide model at order 3 and one length of 48,
  one thread: 1.80 ms to 0.61 ms for one sequence, 11.6 ms to 6.0 ms for a
  hundred, and 2.1 ms to 0.95 ms for a hundred with the strengths given.
- **`accumulator_max()` and `surprisal_range()` are computed once per
  model** and remembered until the model changes, with the values they had.
  Every automatically spaced `spectrum`, `histogram`, `calibrate`,
  `calibrate_against` and `lower_tail_against` used to sweep every length for
  the first of them again: a second `lower_tail_against` on an amino-acid
  model at order 4 takes 2.8 s where it took 9.4 s. `drop_caches()` forgets
  them.
- **`calibrate_against` and `lower_tail_against` are faster**, identical to
  the bit: about a quarter less time on nucleotide models and on small ones,
  a few percent on amino-acid ones.
- **`spectrum` and `spectrum_pair` now refuse a grid whose working memory
  exceeds the memory budget**, as `spectra_by_length` already did, instead of
  allocating it: on the reference model at 16,384 bins that was 19 GiB under
  a 4 GB budget. Raise the budget with `BEAM.set_memory_budget` to run such
  a call. Calls built on these grids are checked the same way: `atoms`, the
  publicness spectrum, and `repertoire_likelihood`, whose default `bins=8192`
  is refused under the default budget on an amino-acid model of order 4.
- **Development only:** the test that needs the reference model reads its
  path from `BEAM_FOUNDATION_MODEL` and skips without it; the profiling
  scripts in `tools/runtime_profile` read their data folder from
  `BEAM_PROFILE_DATA`; and `verification/distance_manuscript.py` requires
  `--studies`.
- **Development only:** the C core's invariants can be checked. A statement
  the code makes about itself -- a row is addressed inside its table, a
  frontier's states ascend -- is written as `BEAM_INVARIANT` and, in a build
  made with `make checked` or `BEAM_CHECKED=1`, aborts with the statement and
  the place when it does not hold. A normal build, and every wheel, compiles
  the checks to nothing: the machine code of every existing source file is
  byte-identical to the previous build's.
- **Development only:** the `dev` extra now requires `pytest>=9`. The test
  suite's configuration lives in `tests/pytest.ini` and relies on
  `strict_markers` and `strict_config` being ini options, which earlier
  versions accept only as command-line flags; the suite refuses to run rather
  than run with those guards silently absent. Nothing about installing or
  using BEAM itself changed.
- **Development only:** the math domain moved out of the `BeamModel` class
  body into `BEAM.math`, as six modules — `mellin`, `saddlepoint`,
  `spectrum`, `diversity`, `surprisal` and `moments`. All twenty-seven
  methods remain on `BeamModel` with their signatures and documentation
  unchanged, and now delegate. **No public API change and no numeric
  change:** the recorded signature list is identical line for line, and a
  new gate baseline records every one of those methods' exact output so that
  a one-ULP drift fails the build.
- **`max_length='data'` on a nucleotide corpus now stops at 512 instead of
  255.** A build that used to skip sequences longer than 255 silently now keeps
  them, sizes the model larger and emits a `BeamPerformanceWarning`, so the
  same call on a corpus with 400-base reads returns a different model.
  An amino-acid corpus returns the same model it did, though a corpus with
  sequences over 255 now warns as well.
- **C API break.** `BeamModelConfig.max_length` is now `uint32_t`. The size of
  the struct and the offset of every field after it moved: `sizeof` went from
  128 to 136 bytes, `max_length` from offset 5 to 8, and `alpha` from offset 24
  to 32. A C caller built against 0.9.0's header and linked against this
  release finds `alpha` eight bytes from where it looks and reads its prior
  strength out of padding. Rebuild C code against the headers it links; see
  "The C API" in [`RELEASING.md`](RELEASING.md).
- `BEAM.pretrained.MODEL_FORMAT` now means the format this build *writes*
  for a model of 255 or fewer residues, where it used to mean the only format
  this build reads. Code that refused anything but `MODEL_FORMAT` will wrongly
  refuse a sound format-10 file; test against `MODEL_FORMATS_READ` instead.
- Models longer than 255 are written as format 10. Builds before this release
  refuse them with a "written by a newer version of BEAM, upgrade" message
  rather than a corruption error. Models of 255 or fewer are still written as
  format 9, byte for byte as before, and this release reads both.
- `max_length` is validated per alphabet and per order, because the real limit
  is `max_length` times the alphabet size to the power of the order against a
  32-bit row index. Both configuration errors now name the alphabet whose
  limit they quote, for `order` as well as `max_length`; the order limits are
  further apart (4 for amino acids, 9 for nucleotides) than the length limits.
- **Documentation describes BEAM in its own terms.** Docstrings and header
  comments no longer explain a name or a default by another project, and none
  points at a file outside the repository. Every public method and property
  now has a docstring; eleven had none.
- **The reference pages cover the whole public API.** A new page,
  "BeamModel: advanced methods", documents the surprisal distribution, power
  sums at any order, the probability spectrum, calibration objects,
  `attribute`, `ScaleIndex`, `fit_alpha` and the model's layout; the Mixture,
  likelihood, distance, diversity, insights, query, publicness, runtime and
  published-models pages gained the methods and result types they lacked.
- **Three new guides, with recorded examples:** "How often does a pattern
  occur?" (`BeamQuery`), "Which residue makes a sequence unusual?"
  (`attribute`, `ScaleIndex`) and "How likely is a whole repertoire?"
  (`repertoire_likelihood`, `pair_likelihood`, `abundance_spectrum`). The
  guides on changing and checking a model gain `with_prior`, `tempered` and
  `fit_alpha`.

### Fixed
- A model tempered very hard could lose lengths: `tempered(1000)` of a
  three-sequence nucleotide model reported 8 of its 12 lengths as having no
  sequences at all, because the sum was rescaled by a weight no reachable
  sequence carries and every real term underflowed against it. Those layers
  are now rescaled by the largest weight the sum actually uses.
- The lifecycle guards now run in an order in which each refusal can be acted
  on: a row count no budget can fix is no longer answered with an offer to
  raise the budget. The row bound was also one rank block too loose.
- The lower bound on `max_length` in `config.py` was 2 where the C library
  accepts 1, so Python refused a length that C allowed.
- `BEAM_MAX_LENGTH_CEILING` in `constants.py` was 255 while the C header said
  512. It had no live reader.

## [0.9.0] - 2026-10-19

The first public release, made while the manuscript *A computable probability
landscape for T cell receptor repertoire sampling and comparison* is under
review; version 1.0.0 will accompany its publication.

### Added
- `BeamModel`: a probability model of amino-acid or nucleotide sequences, such
  as T cell receptor CDR3s, combining a start-anchored and an end-anchored
  expert, normalised over every sequence of each length, with a hierarchical
  Dirichlet prior whose strengths are chosen from the data.
- Scoring (`pseq`, `log_pseq`, batched, streaming and Arrow input),
  `explain` for each residue's contribution, sampling, saving and loading.
- Sampling quantities computed without simulation, each with a guaranteed
  error bound (`ExactOccupancy`): expected distinct sequences at any
  sequencing depth and their standard deviation (`richness_sd`,
  `richness_variance`), overlap between samples, and sequences private to one
  repertoire of a cohort.
- `PublicnessModel`: the distribution of how many repertoires in a cohort
  contain a sequence.
- The local-window repertoire distance (`BEAM.analytics.distance.compare`),
  split into length and local-pattern terms that add up to it.
- Probability mixtures of repertoires (`Mixture`), depth-matched diversity
  profiles, repertoire likelihoods, sequence logos and a query engine for
  conditional probabilities over all sequences of a length.
- `BEAM.load_pretrained`: published models, downloaded once and verified by
  SHA-256. The reference model of human TCRβ CDR3s is published with the
  paper.
- Wheels for Linux (x86-64, ARM), macOS (Apple Silicon) and Windows
  (x86-64), Python 3.11 to 3.15.
- Documentation: https://mutejester.github.io/BEAM/
