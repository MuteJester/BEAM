# Why the API and test-inventory baselines were re-recorded

Recorded at Phase 0, re-recorded 2026-08-27 after the review. The Phase 0
files are kept beside them as `*.phase0.txt` so the change is auditable
rather than erased, which is the whole risk of re-recording a baseline.

Exactly three differences, all intended, all traceable to a commit:

1. `BeamModel.__init__`: `strict: bool = False` -> `True`
2. `Builder.__init__`: the same
   Both from "Make closed-world support the default" (fe9b77c), which is your
   decision and has its own commit. `Builder` had to move with `BeamModel` or
   the streamed and one-shot paths build different models from identical
   arguments.
3. Two tests added, neither replacing anything:
   - `test_pickle_path_survives_the_module_split` (Phase 9), which pins
     PublicnessModel.__module__ so old pickles keep loading.
   - `test_c_and_python_defaults_describe_the_same_model` (post-review), which
     pins the C and Python defaults together after they were found to
     disagree.

Nothing was removed from either file. `diff python_api.phase0.txt
python_api.txt` and the same for the case lists shows only the above.

# Why the saved-model bytes were re-recorded

Re-recorded 2026-08-31, for the format-3 header that records a model's
alphabet.

    fixture_bytes   11762888 -> 11762896   (+8)
    fixture_sha256  02f8347e... -> c772a1c7...

Eight bytes, and they are the two words appended to the header: the alphabet
and a reserved one. The change was not taken on trust. The same fixture was
saved by the commit before and the commit after, and compared byte for byte:

  - bytes 0..135 identical except the format word, 2 -> 3;
  - the appended tail reads 0000000000000000 -- alphabet 0, which is amino
    acid, and reserved 0;
  - the PAYLOAD is byte-identical;
  - the trailing CRC differs, as it must, being computed over the above.

So no count, no probability and no table moved. `numeric` and `thread
independence` were green across the same change, which is the other half of
the argument: had anything about the model shifted, those would have caught it
and this file would not be the only baseline to move.

The four surface checks -- `_cbeam callables`, `C public symbols`, `Python
public API`, `pytest inventory` -- are still failing and are still NOT
re-recorded here. They carry the in-progress PRISM work as well as the
nucleotide work, and re-recording them now would fuse two changes into one
unauditable diff. They are re-recorded once, deliberately, when the branch is
finished.

# Why the four surface baselines were re-recorded

Re-recorded 2026-09-01, once, at the end of the nucleotide-alphabet branch.
They were deliberately left failing through every step of it: they carry the
in-progress PRISM work as well, and re-recording them per commit would have
fused two unrelated changes into one diff that nobody could audit. The
previous files are kept beside them as `*.prealphabet.txt`.

Every line that moved was attributed by rebuilding the surfaces at four
commits and diffing pairwise, rather than by reading names and guessing:

| baseline | pre-branch | nt: descriptor | PRISM | nt: the rest |
|---|---|---|---|---|
| `cbeam_methods.txt` | 52 | — | +2 | +2 |
| `c_symbols.txt` | 103 | +2 | +3 | +4 |
| `python_api.txt` | 351 | — | +12 −1 | +6 −4 |
| `pytest_cases.txt` | 295 | — | +15 | +24 |
| `c_cases.txt` | 66 | +15 | — | +23 −3 |

`c_symbols.txt` also grows from 90 recorded entries to 112. The old file was a
subset: file splits since it was written gave internal helpers external
linkage, which `check.py` reported as a standing note rather than a failure.
Recording the full symbol table restores the file's original meaning, and the
note is now empty — so any future note means a genuinely new internal symbol
escaped, which is what it was for.

## The removals, which are what to scrutinise

Additions are self-evidently the new work. Three things were REMOVED, and none
of them is a loss of coverage:

1. `test_dense_v1_file_still_loads` → `test_legacy_format_files_still_load`.
   A rename with more in it: the old test synthesised a format-1 file, the new
   one synthesises both format 1 and format 2 and checks each loads as amino
   acid. Coverage strictly increased.
2. `test_the_descriptor_table_matches_the_legacy_pair` and
   `test_the_descriptor_decode_matches_the_legacy_decode`. Added and removed
   within this branch, so they appear in neither file. They existed to pin the
   new decode table against the one it replaced, on all 256 bytes, until the
   switch-over happened. The legacy tables are gone; what they checked is now
   covered by `test_every_byte_maps_exactly_as_specified`, which hardcodes its
   expectations independently.
3. `test_scale_score_is_centred_on_the_model_s_own_output`. **Not from this
   branch.** Removed on main by 54c3569, "Redefine SCALE as a p-value", which
   made a centred score meaningless and replaced it with seven tests including
   `test_scale_score_is_a_false_positive_rate`. The baseline had been stale
   against main since that commit.

Two more disappeared without ever reaching a baseline, and are recorded here
because both had a stated lifetime:
`test_construction_refuses_an_alphabet_the_kernels_cannot_read` guarded the
refusal that kept nucleotide models unbuildable until the kernels could read
the alphabet, and went when the refusal did;
`test_saving_a_nucleotide_model_is_refused_for_now` did the same for the file
format.

## A ghost the re-record nearly baked in

`c_symbols.txt` was about to gain `beam_repair_factor` and
`beam_repair_factor_batch`, which no source in the tree defines. `ar rcs` ADDS
to an existing archive rather than replacing it, so `build/libbeam.a` had been
carrying a `repair.o` from some earlier state of the tree across every
incremental rebuild, exporting symbols from a file that no longer exists. It
was invisible to everything except the archive's symbol table — which is
exactly what this baseline is.

The Makefile now removes the archive before creating it, and the surfaces were
re-dumped from a clean build. The lesson is narrow but worth keeping: a
baseline taken from build output has to be taken from a build that cannot
carry anything the sources do not.

## Addendum, same day: two inventories re-recorded again

An independent review of the finished branch found a segfault, and the tests
written to pin it moved these two files a second time. Six cases added, none
removed:

    c_cases.txt      test_every_nucleotide_order_finalizes_with_backoff
                     test_the_partition_normalises_with_backoff_above_order_four
    pytest_cases.txt test_the_open_world_builds_at_the_default_order
                     test_every_order_survives_backoff[4,5,6,7]
                     test_a_smoothed_nucleotide_model_is_still_a_distribution

and one more from the same review, closing its remaining findings:

    c_cases.txt      test_the_widest_table_still_fits_a_uint32_row_index

and two more from a second review round, which checked the fix rather than
the branch and found the coverage behind it still thin:

    pytest_cases.txt test_every_order_survives_backoff[8]
                     test_every_order_survives_backoff[9]

The C loop over orders was widened from 2..6 to 2..9 at the same time. The
point of both: the original defect hid behind a test that asserted order 9 was
VALID without ever building one, and the tests written to close it stopped at
6 and 7 — the same shape of gap, one layer down.

The defect: the wide expert's backoff base was indexed at `order - 1` into
arrays holding the mid hierarchy's orders 0..3. Amino acids cap at order 4, so
that index was always in range; a nucleotide model at its default order 6 read
two slots past the end of a stack array. `BeamModel(seqs, alphabet="nt",
strict=False)` — the documented open world at the documented default — crashed
the process.

Nothing in the suite had built a nucleotide model with backoff switched on:
every one was order 3, or the closed-world default where all five strengths
are zero and the branch is skipped. The gap was in the tests, not in the gate,
which is why every baseline was green over a segfaulting configuration.

## Addendum: two backoff cases replaced by one ceiling case

`test_every_order_survives_backoff[8]` and `[9]` were removed and
`test_the_ceiling_order_builds` added. Not a reduction in coverage — a
correction of how it was bought.

Backoff forces dense storage, and a dense nucleotide wide table is
`(depth_cap + 1) * 6**order * 5` doubles per direction. Those two cases were
allocating 1.9 GB and 11.3 GB inside the test suite. Orders 5, 6 and 7 take
the clamped backoff branch through identical code, so what 8 and 9 added was
coverage of the CONFIGURATION rather than of the arithmetic. The replacement
builds order 9 — the alphabet's ceiling — in the closed world, where storage
is sparse and the same model costs 0.3 GB, and it still builds rather than
merely asserting the config is legal, which was the point.

# Why the surface baselines moved again: the positional-marginal API

Re-recorded 2026-09-02, for `positional_marginals`, `log_clamp_probability`
and `expected_counts`. Purely additive, and that is checkable rather than
asserted: `diff` against the previous files shows **no removed line in any of
the four**.

| baseline | added | removed |
|---|---|---|
| `cbeam_methods.txt` | `expected_counts`, `positional_marginals` | none |
| `c_symbols.txt` | `beam_model_expected_counts`, `beam_model_expected_counts_free`, `beam_model_positional_marginals` | none |
| `python_api.txt` | the three `BeamModel` methods | none |
| `pytest_cases.txt` | 37 cases, all in `tests/python/analytics/test_positional_marginals.py` | none |

The four checks that would have caught a change to existing behaviour were
green THROUGHOUT, and were never re-recorded: `numeric` (78 quantities as
exact hex floats over order 2/3/4 x open/strict), `saved-model bytes`,
`thread independence`, and `C test inventory`. That is the evidence that this
is an addition rather than an edit. It was checked independently as well, by
hashing `log_pseq` over 4,500 amino-acid and 1,000 nucleotide sequences across
four models before and after the change: the dumps are byte-identical, and
`pgen_diagnostics()` still reports `is_proper: True`, `total_mass: 1.0`,
`max_abs_deviation: 0.0` on every strict model.

`pytest_cases.txt` is written as the previous file's lines in their recorded
order with the new ones appended, rather than as a fresh collection dump.
Pytest's collection order is not stable between runs, so a fresh dump reorders
~200 unchanged lines and buries the 36 that are actually new. `check.py`
compares this file as a SET, so ordering carries no meaning and the only thing
at stake is whether the diff can be read.

# Why five baselines were re-recorded for the query engine

Re-recorded 2026-09-06, at the end of the `probabilistic-queries` branch. The
superseded files are kept beside them as `*.prequery.txt`, so
`diff c_symbols.prequery.txt c_symbols.txt` and its siblings show exactly what
moved.

Re-recorded ONCE, at the end, and not per commit. The branch left all five
failing through thirteen commits deliberately: re-recording as it went would
have fused unrelated changes into diffs nobody could audit.

    cbeam_methods.txt    58 ->  67   (+9,  -0)
    c_symbols.txt       115 -> 162   (+47, -0)
    c_cases.txt         104 -> 198   (+94, -0)
    pytest_cases.txt    380 -> 412   (+32, -0)
    python_api.txt      409 -> 486   (+34, -1)

**Nothing was removed from any of them.** The single line the Python API lost
is `__all__:` itself, replaced by the same line with two names added.

## The additions, by source

1. **47 C symbols**, all `beam_query_*`, from the query engine under
   `src/native/query/`. 24 are declared in `include/beam/query.h` and are
   public API; the rest are cross-file helpers declared only in
   `beam/query_internal.h`, which the check reports as a note rather than a
   failure, exactly as it does for the existing `beam_layer_weights` and
   `beam_betas`.

2. **9 `_cbeam` callables**, `query_*`, one per public entry point of that
   engine.

3. **34 Python API lines**: the `BeamQuery` and `Condition` classes, plus their
   two names in `__all__`. `BEAM.query` is exported at top level as
   `PrismScorer` is.

4. **94 C test cases** across five new files -- `test_query.c`,
   `test_query_automaton.c`, `test_query_moments.c`,
   `test_query_information.c`, `test_query_indel.c` -- and one added to
   `test_model.c`.

5. **32 pytest cases**: 19 in `tests/python/query/test_query.py`, and 13 in
   `tests/python/analytics/test_rules.py`, which is a separate module
   committed on this branch.

## What did NOT move, which is the point

`numeric` (78 hex-float quantities, order 2/3/4 x open/strict), the
saved-model bytes, and thread independence were green at every commit,
including the two that changed shipped numerics:

  - the query engine's forward sweep moving to log space, and
  - `beam_model_positional_marginals` and `beam_model_expected_counts` moving
    with it, which fixed a real defect in shipped code -- at
    `beam_model_config_default()`, a length-60 nucleotide sweep returned six of
    sixty rows summing to 5.9e-264 instead of 1, three of them PINNED
    positions whose row must be one-hot.

That a correctness fix to shipped numerics moved no recorded quantity is worth
stating plainly. It is not luck: the recorded models do not span enough
dynamic range to underflow, and where the linear sweep did not underflow the
log-space one reproduces it bit for bit. Had anything else shifted, `numeric`
would have caught it, and it is the check that must never be re-recorded
casually.

## One symbol was removed before recording rather than recorded

The first pass of this re-record listed `beam_query_layer_max_product` among
the additions. Its declaration had been deleted with its two siblings when the
per-layer rescale was removed, but the definition was left behind -- dead code
with external linkage, reachable by nobody. It was deleted rather than
recorded. The symbol check found it, which is the check doing its job on the
day it was updated.

## Amended 2026-09-06, same branch, for the third review's fixes

Three of the five moved again, all additive, all in the same session as the
re-record above; the `*.prequery.txt` copies still record the pre-branch state,
which is the comparison that matters.

    python_api.txt      486 -> 487   (+1)   BeamQuery.total_correlation
    c_cases.txt         198 -> 199   (+1)   multiplicity partitions the edits
    pytest_cases.txt    412 -> 417   (+5)   multiplicity, the length-prior
                                            flag, total correlation, the
                                            cheap conditional entropy, and
                                            the non-finite functional refusal

`numeric`, the saved-model bytes, thread independence, `_cbeam` callables and
the C public symbols were all green across these, which is the expected
signature of a change that adds capability and fixes documentation without
moving an existing number.

Two moved once more, in the same session, for the position-versus-property
information the same review recommended:

    python_api.txt      487 -> 489   (+2)   BeamQuery.position_information
                                            and .position_divergence
    pytest_cases.txt    417 -> 421   (+4)   enumeration, the bounds, the
                                            pinned-position case, and the
                                            constant condition

Both are derived quantities -- two marginal sweeps and arithmetic -- so no C
symbol, no `_cbeam` entry and no C test case moved with them.

## Amended again 2026-09-06, for two defects found in SHIPPED code

    c_cases.txt         199 -> 201   (+2)

Two regression tests, both for defects a review found in code that predates
this branch and that all eight checks passed over:

  - `test_a_negative_tilt_does_not_overflow_the_sweeps` -- the tilted forward
    sweeps rescaled by `q * wmax` with `wmax` the largest UNTILTED weight, so
    a negative `q` overflowed every layer. `log_mellin(-5)` returned `-inf`
    and `hill_number(-5)` returned `0.0`, both with BEAM_OK, and `q = -1.5`
    returned a finite WRONG number.
  - `test_a_zero_forward_weight_leaves_no_nan_edge_weights` -- `0 * -inf` in
    the forward mix, which the backward half already guarded against.
    Measured before the fix: 608,573 NaN edge weights of 1,666,980.

`numeric` did not move for either, and could not have: the tilted fix returns
`q * wmax` unchanged for every `q >= 0`, which is every quantity the baseline
records, and the weight guard changes nothing for a finite mix. That is the
point worth keeping -- both defects lived in quantities the baseline pins, and
the baseline pins them against a recording of themselves.

## Amended 2026-09-06, for the memory-budget guards

    pytest_cases.txt    421 -> 440   (+20, -1)

Superseded file kept as `pytest_cases.prebudget.txt`.

Fifteen of eighteen files in `dp/`, `math/` and `algorithms/` allocated
per-length scratch with no memory-budget check at all, and every one of them
is parallel over lengths, so the real peak was threads x per-sweep. `calloc`
grants an absurd request lazily on Linux and fails on first write, so an
unguarded sweep does not fail -- it takes the machine down.

The one removed case is a rename, not a deletion:

  - `test_spectra_by_length_does_not_depend_on_the_memory_budget` became
    `test_a_reduced_budget_changes_the_schedule_and_not_the_answer` plus
    `test_a_budget_below_one_sweep_is_refused`. It asserted that a budget of
    one byte still returned success, pinning the old promise that the budget
    was "a cap on CONCURRENCY, never on what a single length is allowed to
    allocate". That promise was never kept -- `positional.c` and the whole
    query layer refused above the budget from the same setter -- so the two
    halves of the codebase disagreed about what the number meant. The
    refusing half was kept, and the header, `runtime.c` and `runtime.py` now
    say so.

The twenty added cases are `tests/python/analytics/test_memory_budget.py`
(fourteen entry points refusing, one that must NOT be budgeted, the reported
figure checked against an independent calculation, and answers pinned
identical under a reduced budget) plus the spectrum pair above.

`numeric` did not move, and that is the load-bearing observation: the guards
refuse before allocating and the concurrency bounds only change how many
lengths run at once, so no recorded quantity could shift. `exact` also held
at 280 quantities. Two defects were found on the way and are fixed here
rather than recorded: `path_count` and `path_count_total` returned 0.0 to
Python on refusal, which is a legitimate answer and made a refusal look like
"this model generates nothing"; and `spectrum` reported a refused accumulator
sweep as "the accumulator bound is zero, so the model generates nothing to
bin", sending the reader to their corpus for a problem in their settings.

## Amended 2026-09-06, for the error-reporting defects

    pytest_cases.txt    440 -> 448   (+8, -0)

Superseded file kept as `pytest_cases.prediag.txt`. Purely additive: eight
cases in the new `tests/python/model/test_error_reporting.py`, nothing renamed
and nothing removed.

Two audits of the error surface found failures being reported in forms a
caller could not distinguish from a real answer, or carrying a diagnosis that
belonged to an unrelated earlier call. The two worst were verified by
reproduction:

  - saving to a full disk raised "beam_model_path_count: length 0 is not one
    this model generates". `beam_model_save` ended in a bare
    `return ... BEAM_ERR_IO_WRITE`, and the binding read the thread-local
    message buffer, which nothing had cleared. The diagnosis was specific,
    actionable and about a different call.
  - a sound model file that merely exceeded the memory budget was reported as
    "not a model file, truncated, or corrupt". All nine of `beam_model_load`'s
    failure returns set no error, so the binding hard-coded one sentence --
    and `beam_model_new` / `beam_model_finalize`, which DO set precise ones,
    had theirs discarded. The remedy was `set_memory_budget`; the reader was
    told to rebuild the file.

Also fixed: `path_count_total` returned a silent 0.0 on an unfinalized model
while `path_count` twelve lines above set an error on the identical condition
(this defeated the binding guard added in the previous commit -- its premise,
that the per-length calls clear the error, is false on a branch that makes
none); worker failures dropped inside OpenMP loops in the path-count and
accumulator drivers, which summed zeros into a silently short total; a
`malloc` failure in the accumulator sweep that set no error at all;
`order=258` truncating to a LEGAL order 2 and building a working model that
scored wrongly; two bindings sizing an allocation from an unvalidated length,
so a nonsense length raised an empty MemoryError from the allocator instead of
the C layer's precise refusal; the three budget messages that still read
"0.0 GB"; and seven bare-code returns in `occupancy/` and `io/`.

One behaviour change beyond the defects, and it was NOT intended: making
`BEAM_ERR_IO_CORRUPT` and `BEAM_ERR_IO_VERSION` reachable exposed that they
mapped to ValueError, while every `beam_model_load` failure had always been a
hard-coded OSError. Three tests caught it. The mapping was changed to OSError
rather than the contract, since the codes were previously unreachable and the
OSError contract is what users and tests depend on.

`numeric` did not move and `exact` held at 280 quantities: every change here
is to how a failure is REPORTED, not to any computed value.

## Amended 2026-09-06, for the error-contract pin test

    pytest_cases.txt    448 -> 470   (+22, -0)

Superseded file kept as `pytest_cases.precontract.txt`. Purely additive:
`tests/python/test_error_contract.py`.

The error system is being restructured to give failures a real Python
exception hierarchy, and the danger is a failure silently changing class --
every `except ValueError` in a user's pipeline stops catching and nothing says
so. That already happened once: making BEAM_ERR_IO_CORRUPT and
BEAM_ERR_IO_VERSION reachable converted three `beam_model_load` failures from
OSError to ValueError, because the switch mapping them had never run.

This file generalises the three tests that caught it. It pins
(ENTRY POINT -> class), deliberately not (code -> class): one code does not
imply one class, and assuming it does is how that regression happened.
BEAM_ERR_NO_LIVE_PATHS reaches Python as a ValueError from
`positional_marginals`, as an `ImpossibleCondition` from `BeamQuery`, and as a
plain -inf return from `log_clamp_probability` -- all three deliberate, all
three pinned.

Verified to bite: re-introducing the IO_CORRUPT regression fails exactly the
three rows that describe it.

Two uncomfortable facts are pinned as facts rather than left as claims: a
`beam_model_load` failure is NOT always an OSError (a budget refusal is a
MemoryError, so the invariant asserted in an earlier commit message was
already false), and several `PyErr_NoMemory()` sites raise with an empty
message and no error code at all, so a future `except BeamMemoryError` will
not catch them.

Also in this commit: the two remaining refusal messages that still hardcoded
gigabytes, in `query/engine.c` and `math/positional.c`. The previous commit
fixed three such sites by name without grepping for the shape, so these two
survived reading "0.0 GB".

## Amended 2026-09-06, for the Python exception hierarchy

    python_api.txt      489 -> 879   (+390)

Superseded file kept as `python_api.prehierarchy.txt`. Purely additive: 15
exception classes, each contributing exactly 26 lines (a `class` header plus
the 25 inherited BaseException members the snapshot records). 15 x 26 = 390,
which is the whole delta -- it matched the figure predicted before the change
was made, which is the cross-check that nothing unintended was exported.

Before this, `BEAM.__all__` exported no exception at all. The query package
had the library's only hierarchy and it was not reachable from the root: a
caller had to know to write `from BEAM.query.errors import QueryTooLarge`.
Everything else raised bare built-ins, so the only way to tell a memory-budget
refusal from a genuine out-of-memory was to match on the text of the message --
which is exactly what `tests/python/analytics/test_memory_budget.py` had to do.

Every class keeps the built-in it replaces as a second base, so this is
additive rather than breaking: `except ValueError` catches everything it caught
before. That is verified rather than asserted -- the full suite passes
unchanged at 470, and `tests/python/test_error_contract.py` pins the observed
class per entry point and is untouched by this commit.

The built-in is chosen PER CLASS, not uniformly. Collapsing everything onto
`BeamValueError` would have been tidier and would have broken the eight
`pytest.raises(TypeError)` sites that guard entry points where the argument's
type is wrong rather than its value.

`python_api.txt` is the only baseline that moved. `numeric`, `exact`,
`pytest_cases`, `c_symbols` and the rest are untouched: no computed value
changed and no test was added or renamed.

## Amended 2026-09-07, for the budget-refusal leaks

    pytest_cases.txt    470 -> 475   (+5, -0)

Superseded file kept as `pytest_cases.preleak.txt`. Purely additive: five
parametrised cases of `test_a_refusal_can_be_repeated_without_growing`.

A warning-and-defensive audit found SEVEN memory leaks on the memory-budget
refusal path, all introduced by the commit that added the up-front driver
refusals, all reachable from Python, and all proven under ASan+LSan rather than
inferred. The pattern is worth recording because it is a process failure, not
a typo:

  - the three sites written BY HAND (surprisal.c, extrema.c, path_count.c)
    free their per-length arrays before returning;
  - the five generated with a UNIFORM SCRIPT (mellin.c, tilt.c, marginals.c,
    moments.c x2, diversity.c x2) do not.

The script inserted an identical refusal at each site. The cleanup obligation
differs at every one of them -- mellin.c holds two arrays, tilt.c holds five,
marginals.c holds one -- and a template cannot see that. The sites were chosen
for scripting precisely BECAUSE they looked alike, which is the trap: they were
alike at the point of insertion and different everywhere around them.
`topology.c:28` already carried a comment warning about this exact hazard.

Why nothing caught it: a full ASan+UBSan+LSan run over all 201 C tests is
completely clean, because no test lowers the budget far enough to execute a
refusal RETURN. `budget.h` predicted the blind spot in so many words --
"removing a sweep's own guard does not fail the suite where a driver refuses
first". The five new cases are the missing shape: they call each refusing
driver fifty times under a starved budget, which makes those returns execute.
Under a plain run they pin that the refusal is deterministic; under LSan they
are the leak test.

Also in this commit, and the reason no baseline but this one moved: the
`const char **edge_borrow_strings` prototype (5 warnings, and a hard error on
GCC 14 / Clang 16) and a one-line read clamp in `indexing.h` (18 warnings, one
line inlined 18 times). Both builds now compile with ZERO warnings, down from
23. `numeric` and `exact` are unchanged, which is the evidence that the clamp
never fires: if it did, a context index would move and every recorded quantity
with it.

## Amended 2026-09-07, after review, before merge

    pytest_cases.txt    475 -> 477   (+3, -1)

Superseded file kept as `pytest_cases.prereview.txt`. A pre-merge review found
four defects, three of them in claims rather than in code. The one removal is
deliberate, not a deletion:

  - REMOVED `[surprisal_cumulants]`. It was redundant. At a 2 kB budget it
    refuses inside `beam_mellin_terms`, which `[log_mellin]` already covers,
    so it exercised no return of its own.
  - ADDED `[cgf_jet]`, which reaches `tilt.c`; `[length_marginals]`, which
    reaches `marginals.c`; and `[length_derivatives]`, which reaches
    `moments.c`. None of those three returns was executed by any test before.

The finding behind it: the list's own comment claimed to cover "the returns
that leaked", and that was never measured. At 2 kB BOTH moment drivers refuse
inside `beam_mellin_terms` -- they call it first -- so three of the seven
fixed returns were exercised and four were not. The list is now a table of
(entry point, budget, expected refusal), and the test asserts WHICH refusal
fired. The 1.8 MB tier is what separates them: a Mellin jet fits there and a
moment jet does not.

Three more corrections from the same review, none affecting a recorded value:

  - `make test` was NOT at zero warnings, though the previous commit said so:
    `beam_model_crc32c` was declared in the error-macro header this branch
    renamed, `test_alphabet.c` did not follow, and the call fell back to an
    implicit int -- a hard error on GCC 14, which is the exact argument that
    commit used to justify the `const char **` fix. The declaration now has
    its own home in `beam/io_internal.h`; a checksum in an errors header is
    what let it go missing.
  - `BeamTypeError` was exported and documented while nothing could raise it.
    It is now raised by the shared Python validator, which is the only place
    that can: the C layer has no code for a type error because a value is
    converted before it reaches C.
  - `include/beam/errors.h` claimed BEAM_ERR_NULL_ARG was "unreachable under
    its own name". There are 56 BEAM_ENULL sites and 13 direct ones. The true
    statement is "unreachable FROM PYTHON", verified by instrumentation.

`numeric` and `exact` unchanged.

# Why the API and inventory baselines were re-recorded for the mixture package

Re-recorded 2026-09-07, adding `BEAM.mixture`. The previous files are kept
beside them as `*.premixture.txt`.

Five of the nine checks moved. **Four did not, and that is the load-bearing
half of this note**: `numeric` (78 keys), the saved-model bytes, `thread
independence` and `exact against enumeration` (280 quantities) all passed
unchanged. Nothing this change touches alters a number the library already
produced, and if any of those four had moved it would have been a defect in
the change rather than something to re-record.

What moved, and why each is additive only:

1. `cbeam_methods.txt`: +3, -0
   `mixture_check_shape`, `mixture_inner_product`, `mixture_support_union`.

2. `c_symbols.txt`: +5, -0
   The five entry points `include/beam/mixture.h` declares. `check.py` flagged
   them as "newly external", which is its heuristic for a symbol that gained
   external linkage without being public API. Here they ARE public API: they
   are declared in an installed header, which is the test that heuristic
   applies, so the note is expected rather than a warning.

3. `python_api.txt`: +247, -1
   The one removal is the `__all__` line itself, which is a single line listing
   every export and therefore always "changes" rather than "grows". The 247
   additions are `Mixture` and the four frozen result types; the dataclasses
   contribute the bulk, each bringing `__eq__`, `__init__`, `__repr__` and the
   rest of the generated surface. No pre-existing signature moved.

4. `pytest_cases.txt`: 477 -> 589, -0
   Every one of the 112 added cases is under `tests/python/mixture/`. Checked
   rather than assumed:

       diff <(sort pytest_cases.premixture.txt) <(sort pytest_cases.txt) \
         | grep '^>' | grep -v 'mixture/'

   returns nothing.

5. `c_cases.txt`: +15, -0
   Fourteen from the new `tests/native/test_mixture.c`, plus
   `test_accumulator_max_ignores_an_earlier_threads_error` in `test_model.c`.
   That last one is not part of the mixture package: it pins a defect the
   mixture work uncovered in `math/extrema.c`, where
   `beam_model_accumulator_max` read `beam_last_error()` back from an OpenMP
   worker that had never cleared it, and so reported "a per-length sweep
   failed" for a sweep that succeeded. It was intermittent -- it surfaced as
   eight unrelated spectrum tests failing in a full-suite run and passing when
   the same command was re-run. `accumulator_max_at` now clears on entry, the
   way its sibling `beam_model_path_count` always did. The fix changes no
   computed value, which is why `numeric` and `exact` did not move.

# Why the C baselines were re-recorded for the rescale invariant

Re-recorded 2026-09-07, adding the per-layer rescale guard. Previous files kept
as `*.prerescale.txt`.

Two of the nine checks moved, and only two:

  c_cases.txt    +5  -0   the new tests/native/test_rescale.c
  c_symbols.txt  +3  -0   beam_rescale_flushes, _flush_reset, _note_flush

Those three are INTERNAL, declared in src/native/internal/beam/dp.h and in no
installed header, so `check.py` reports them under its "newly external" note
rather than as public API -- which is correct, and is why "C public symbols"
still passes.

`numeric`, `exact against enumeration`, the saved-model bytes and thread
independence are ALL UNMOVED, which is the point of the change rather than an
incidental fact about it. The guard replaces `v / nmax` with a function whose
body is `v / nmax`, so every sweep in the library had to come back bit for bit
identical; had `numeric` moved by a single bit, the guard would have been
computing the quotient some other way and would itself have been the
regression. `test_the_guard_divides_exactly_as_the_operator_does` pins that
directly, by `memcmp` rather than by comparison.

# Why the C symbol baseline was re-recorded for the dead-code deletion

Re-recorded 2026-09-07, removing the logging subsystem. Previous file kept as
`c_symbols.predeletion.txt`.

ONE check moved, and it is the one that is supposed to be hard to move:

  c_symbols.txt   -3   beam_log_set, beam_log_level, beam_log_emit

`check.py` fails outright on a symbol going missing, rather than noting it the
way it notes a new one, and that asymmetry is right: adding public surface is
additive, removing it breaks callers. This removal is deliberate. The whole
subsystem -- 35 lines of implementation and 76 of declarations -- had ZERO call
sites in the library. Nothing ever called `BEAM_INFO`, `BEAM_WARN` or any of
the other macros, so no message could ever be emitted and installing a callback
did nothing. The one apparent user, `BEAM_LOGZ_FREE` in `dp/partition.c`, only
shares the prefix; it frees the log-partition scratch.

Eight error codes went with it, and they moved NO baseline at all. Nothing in
the library raised BEAM_ERR_INVALID_VARIANT, LENGTH_MISMATCH, HAS_CYCLES,
NO_GENE_DATA, GENE_NOT_FOUND, MISSING_EDGE, CONVERGENCE or OVERFLOW; their only
references anywhere were the two tables in `bindings/python/common.c`. That
`tests/python/test_error_contract.py` still passes unchanged, pinning the class
raised by each of 22 entry points, is the evidence that no reachable path lost
its error: a code that had been produced would have taken a row with it.

`numeric`, `exact against enumeration`, the saved-model bytes and thread
independence are unmoved, as they must be -- nothing here touches a
computation.

The retired NUMBERS are not reused; see the note in `include/beam/errors.h` for
why, and for the fact that the next free value is 24 rather than 5.

# Why the baselines moved for the mixture scale work

Re-recorded 2026-09-07, splitting the 64-member ceiling and adding a Gram
driver that parallelises over pairs. Previous files kept as `*.prescale.txt`.

  cbeam_methods.txt   +1   -0   mixture_gram
  c_symbols.txt       +1   -0   beam_mixture_gram
  python_api.txt      +1   -0   Mixture.log_gram_matrix
  pytest_cases.txt   +12   -0   589 -> 601, all under tests/python/mixture/
  c_cases.txt         +2   -1

The one REMOVAL is `test_too_many_members_are_refused`, and it is a removal
because what it asserted stopped being true on purpose. It required
`beam_mixture_check_shape` to refuse 65 members. That gate runs for every entry
point, so enforcing the union sweep's `uint64` bitmask there refused a
cohort-scale mixture AT CONSTRUCTION and took q >= 2, the alpha diversity and
the q = 1 bounds with it -- none of which involve a bitmask. Two tests replace
it: `test_the_union_ceiling_binds_only_the_union`, which requires the gate to
pass at 65 while the union alone refuses, and
`test_the_gram_matrix_matches_the_pairs_one_at_a_time`.

`numeric`, `exact against enumeration`, the saved-model bytes and thread
independence are unmoved. The Gram driver runs the same sweep as
`beam_mixture_log_inner_product`, one pair per thread instead of one at a time,
and a C test compares every entry against that sweep run alone by `memcmp`
rather than by tolerance.

A collection error caught here is worth recording: the new tests were first
`tests/python/mixture/test_scale.py`, which collides with
`tests/python/analytics/test_scale.py` because the suite has no `__init__.py`
and pytest imports by basename. The mixture group alone passed; the full suite
would not collect. Renamed to `test_many_members.py`. Test basenames must stay
unique across the whole tree.

---

## 2026-09-07, the occupancy-selected row directory

Re-recorded `c_symbols.txt` and `c_cases.txt` on branch `memory-optimization`.
The previous files are kept beside them as `c_symbols.prerank.txt` and
`c_cases.prerank.txt`.

**Nothing numeric moved.** `numeric` (78 hex-float keys over order 2/3/4 x
open/strict), `saved-model bytes`, `thread independence` and `exact against
enumeration` (280 quantities) all matched without being touched, which is the
point: this work changes how a row is FOUND, never what it contains.

Two differences, both intended:

1. `beam_sparse_rows` removed, `beam_sparse_seal_rank` added.

   `beam_sparse_rows` listed a table's occupied rows. Exactly one caller ever
   used it -- `beam_layer_max`, on one of the six finalized tables -- and it
   now reads the directory slice for the depth bucket it wants instead, which
   reaches the same rows in the same order. With its last reader gone the
   accessor was deleted and finalized tables stopped carrying the slot -> row
   map it returned (16.32 MiB on the foundation).

   `beam_sparse_seal_rank` replaces a finalized table's uint32-per-dense-row
   directory with a bitmap-and-rank one when at most one row in eight is
   occupied. Both are declared only under `src/native/internal/`; neither is
   public API.

2. Fifteen tests added, none replacing anything, in three new files:

   - `test_layer_max.c` (5) pins `beam_layer_max` against its DEFINITION --
     every state, no shortcut -- rather than against whichever row source it
     happens to use, so the source can change again without the test moving.
   - `test_live_alias.c` (4) covers `live[i]` now aliasing `reached[i]` where
     the two lists are equal: that the alias is taken exactly then, that the
     byte accounting stops charging for it, and that dropping the cache frees
     each list once. Checked under ASan/UBSan via `verification/bounded-rss`.
   - `test_rank_directory.c` (6) requires a sealed directory to return the
     same NULL or the same row pointer as the direct one for EVERY dense row
     of every table, that finalize applies the threshold per table, and that a
     table numbered out of order is refused rather than silently mis-sealed.

---

## 2026-09-07, finalized row interning

Re-recorded `c_symbols.txt` and `c_cases.txt` again on `memory-optimization`;
the previous pair is kept as `*.preintern.txt`.

**Nothing numeric moved**, on the same four gates as the entry above.
Interning shares storage between rows that were ALREADY equal to the byte, so
every caller receives the same doubles it received before.

- `beam_sparse_intern_rows` added; internal, declared only under
  `src/native/internal/`.
- Five tests added in `tests/native/test_interning.c`. The load-bearing one is
  `test_a_pooled_row_is_still_log_of_its_counts`: it recomputes every
  finalized row from the counts it came from and compares bit patterns,
  through the rank directory and the shared pool both. The before/after form
  used elsewhere loses its force here, because finalize now interns on its own
  and there is no un-interned "before" left to compare against.

---

## 2026-09-07, the frozen count representation

Re-recorded again; previous pair kept as `*.prefrozen.txt`. Five
`beam_frozen_*` symbols and four tests added, all internal.

This commit adds the representation and its tests but does not yet route the
model through it, so no numeric gate could move: nothing in a model's
lifecycle calls it. It is committed separately because the exactness argument
is worth reviewing on its own, before the lifecycle changes that will use it.

---

## 2026-09-07, routing the model through frozen counts

Re-recorded once more; previous pair kept as `*.prewire.txt`. Five model-level
`beam_model_*frozen*`/`*_counts` symbols and two tests added, all internal.

**`saved-model bytes` is the gate that matters here** and it did not move.
`write_count_table` now reads the frozen counts directly instead of thawing
them, so it produces those bytes through a different path; the baseline says
it produces the same ones. `test_saving_a_frozen_model_writes_the_same_bytes`
says so a second way, by comparing a frozen model's file against an
identically built model whose counts were thawed by hand.

The other new test is the one that guards the integration rather than the
encoding. A consumer that forgets to thaw does not crash -- `beam_count_row`
returns NULL for every row and the caller's `if (!values) continue;` skips it,
so a save would write an empty model and an add would add nothing, silently.
`test_every_lifecycle_operation_survives_frozen_counts` runs observe,
re-finalize, add, subtract and posterior on a frozen model and on a control
that was thawed by hand, and requires identical scores and identical nonzero
cell counts.

---

## 2026-09-07, format 4

`saved-model bytes` was re-recorded, and this is the one entry in this file
where that is the POINT rather than a side effect. The check's own docstring
says a new format is an intentional saved-byte change needing an explicit
compatibility fixture rather than a silent overwrite, so:

- the fixture that must keep loading is `tests/fixtures/format3_{sparse,dense}.beam`,
  committed in 3233ef8, written by the last build that emitted format 3 and
  never regenerated since;
- `tests/python/model/test_format_compatibility.py` loads both and compares
  scores as hex floats, plus total weight and nonzero cell count, and asserts
  each fixture's own byte size so a regenerating script fails rather than
  quietly re-records;
- the previous `numeric.json` is kept as `numeric.preformat4.json`.

The baseline fixture went from 11,762,896 bytes to 813,854 -- 14.5x -- for a
model whose every reported value is unchanged. `numeric`, `thread
independence` and `exact against enumeration` did not move, which is what
says the file got smaller rather than the model getting different.

`pytest_cases.txt` gains the four compatibility tests; the previous list is
kept as `pytest_cases.preformat4.txt`.

---

## 2026-09-08, dictionary-indexed log cells

`beam_sparse_pack_cells` added, `beam_sparse_row_final` removed -- the kernels
take a `BeamLogRow` now, because a packed table has no array of contiguous
rows to hand back a pointer into. Five tests added. Previous pair kept as
`*.prepack.txt`.

`numeric`, `saved-model bytes`, `thread independence` and the 280 enumeration
quantities did not move. They could not: a dictionary holds the same bit
patterns, and what changed is which of them a lookup walks through.

This one carries a real runtime cost and the commit message records it rather
than burying it here.

---

## 2026-09-08, streaming parquet reads

`pytest_cases.txt` gains six tests in `tests/python/io/test_parquet_streaming.py`;
the previous list is kept as `pytest_cases.preparquet.txt`. Nothing else moved,
and nothing else could: the change is which buffers pyarrow keeps while
handing BEAM the same rows in the same order. The two foundation artifacts
built either side of it are byte-identical.

---

## 2026-09-08, exact-capacity reserve at finalize

`beam_sparse_reserve` added, four tests with it; previous pair kept as
`*.prereserve.txt`. Nothing numeric moved and nothing could: the rows, the
slots and the bytes are the same, and the only difference is that the payload
holding them was allocated once at its final size instead of being doubled
into twenty-one times.

`test_a_reserved_table_holds_what_a_grown_one_holds` is the one that says so,
by filling the same rows both ways and comparing every dense row's presence,
every cell's bits, and every directory slot -- slots included because the
finalized directory hands out slot k to the k-th row added, and sealing later
depends on exactly that.

---

## 2026-09-08, finalize divides the memory budget

Three tests added in `tests/native/test_finalize_budget.c`; the previous case
list is kept as `c_cases.prebudget2.txt`. No symbol changed --
`beam_logz_sweep_bytes` is a static inline in an internal header.

Nothing numeric moved, and `test_a_narrow_budget_finalizes_to_the_same_bits`
is the statement of why it could not: how many lengths run at once is a
performance choice, so a model finalized under a budget admitting two
concurrent sweeps and one admitting sixteen must produce the same log_z and
the same scores, bit for bit. That is the property that makes lowering the
budget safe rather than merely possible.

---

## 2026-09-08, format-4 fixtures recorded

`pytest_cases.txt` gains the format-4 compatibility cases and loses the
format-3-specific test names, which are now parametrised over both formats;
the previous list is kept as `pytest_cases.prefmt5.txt`. No library code
changed in that commit -- it records bytes, before the encoding they were
written by is replaced.

---

## 2026-09-08, format 5: the frozen counts re-encoded

`saved-model bytes` re-recorded, and again that is the point rather than a
side effect. The compatibility fixtures that had to exist first are
`tests/fixtures/format4_*.beam` from 6781dda, alongside the format-3 pair, and
`test_format_compatibility.py` is parametrised over both.

The baseline fixture went 813,854 -> 519,329 bytes for a model whose every
reported value is unchanged. `numeric`, `thread independence` and the 280
enumeration quantities did not move.

Worth recording because it nearly went the other way: the first version
identified rows with a presence bitmap only, which costs one bit per DENSE row
however few are occupied. That is 18x smaller than a list of ids on the
foundation and several times LARGER on a small model -- this fixture grew 40%,
to 1,142,777 bytes, and that growth is the only thing that said so. The form
is now chosen per table from its own occupancy and the file records which it
holds.

---

## 2026-09-08, backward tables laid out by residue

`beam_sparse_plane_transpose` added, five tests with it; previous pair kept as
`*.preplanes.txt`.

Nothing numeric moved and nothing could: the same doubles are at different
addresses. `test_a_transposed_table_reads_back_identically` says so on a
hand-built table -- hand-built because a per-repertoire model's backward
tables are packed and never reach this path, so a test that waited for
finalize to produce one would have been silently vacuous. It was: the first
version asserted "nothing was transposed" and failed, which is how the
vacuity was found rather than shipped.

## Amended 2026-09-09, for the memory-management reorganisation

Four baselines moved, all additive, none removed anything.

`c_symbols.txt`, `cbeam_methods.txt`, `python_api.txt`
    `beam_model_live_cache_bytes` and `beam_model_drop_caches`, and their
    Python members. The per-length live cache was real memory no caller could
    see or release: a model reporting 13.8 MB of tables was holding 29.2 MB,
    and on the foundation 806.7 MB of tables carried 382.1 MB of cache.
    `beam_model_memory_bytes` deliberately still reports the tables only --
    folding a droppable memoisation into it would make the number mean two
    things and change with when it was asked -- so the cache is reported
    beside it instead.

`pytest_cases.txt`
    Six tests for the above, and nothing replaced.

The check that matters did NOT move. `numeric`, `saved-model bytes`, `thread
independence` and the 280 enumeration quantities were all unchanged across a
reorganisation that moved four files' worth of code out of core/runtime.c,
model/introspection.c and dp/liveness.c into src/native/memory/. That is the
evidence the move was mechanical.

## Added 2026-09-09: c_public_symbols.txt

A new baseline, not a re-recording: the 112 symbols that a public header
declares, out of the 187 in `c_symbols.txt`.

It exists because the symbol check could not tell public from internal at
RECORD time, only at check time, and that made two opposite mistakes at once.
It failed when any of the 75 internal symbols stopped being exported -- which
is encapsulation, and 13 of them are used in a single .c file and could be
`static` today. And when the public set was instead recomputed from the
current headers, deleting a declaration became self-approving: the symbol left
both sides of the comparison and the removal vanished with it.

Both were demonstrated before and after. Making `beam_free_counts` static now
passes with a note; deleting `beam_model_radix` from include/beam/ still fails
on two checks.

`public_text_names` also compared by substring, so `beam_mix` matched inside
`beam_mixture_support_union` and `jet_sweep` matched a prose comment. Two names
were counted as public API that no header declares; the recorded set has 112
rather than 114.


# Why six baselines were re-recorded for the banded marginals

Re-recorded 2026-09-11, adding `beam_model_positional_banded` and its Python
method. The previous files are kept beside them as `*.preband.txt`, so the
change is auditable rather than erased.

Compared as SETS -- which is how `check.py` compares them, and how they must
be diffed, because GNU sort and Python order underscores differently and a
line diff of the same content reports hundreds of spurious moves.

Every difference is an ADDITION except one, listed below.

- `cbeam_methods.txt`  +1: `positional_banded`
- `c_public_symbols.txt` +1: `beam_model_positional_banded`
- `python_api.txt`     +1: `BeamModel.positional_banded`
- `pytest_cases.txt`  +16: `tests/python/analytics/test_positional_banded.py`
- `c_cases.txt`       +11: `tests/native/test_positional_banded.c`
- `c_symbols.txt`     +22, -1

`c_symbols.txt` is the one that needs explaining, because only two of its
twenty-two additions belong to this change:

  - `beam_model_positional_banded`, the new entry point;
  - `beam_spectrum_spacing`, which was `static` in `math/spectrum.c` and is
    now shared, so the banded sweep lands on the same grid the spectrum does.
    Its own docstring already argued for that -- the paired and per-length
    spectra are only comparable because they share it -- and a second copy of
    the arithmetic would agree today and drift later.

The other twenty, and the single removal, are PRE-EXISTING drift from the
memory-optimisation campaign that preceded this: the `account.c`,
`fb_sweep.c` and `compaction.c` splits gave internal helpers external
linkage, and `beam_model_crc32c` went away when `core/crc32c.c` was rewritten.
The gate had been reporting all of them as notes rather than failures --
correctly, since none is declared in `include/beam/` -- and they entered the
recorded set the moment it was re-recorded for any reason. Nothing public was
removed; `c_public_symbols.txt` lost nothing.


# Why six baselines were re-recorded for the insights module

Re-recorded 2026-09-11 for `beam_insights_logos` and the `insights`
subpackage. Previous copies kept as `*.preinsights.txt`.

Compared as SETS, which is how `check.py` compares them. **Nothing was
removed from any of the six.**

- `cbeam_methods.txt`   +2: `insights_logos`, `insights_logo_cost`
- `c_public_symbols.txt` +4: the two entry points, `beam_logo_request_default`
  and `beam_insights_logo_set_free`
- `python_api.txt`      +1: `BeamModel.insights`. Its signature was recorded
  twice in the same session: `surprisal_above` / `surprisal_below` were added
  after the first recording, so that both axes have named keywords.
- `pytest_cases.txt`   +30: `tests/python/insights/test_logo.py`
- `c_cases.txt`        +12: `tests/native/test_insights_logo.c`
- `c_symbols.txt`       +6: the four public ones above, plus two internals

The two internal symbols are worth naming, because both are `static`
functions that became shared and neither is public API:

  - `beam_surprisal_range_at`, previously `range_at` in `math/extrema.c`.
    The logo layer refuses a band outside the surprisal a length can attain,
    and must do so BEFORE allocating -- two sweeps over the state space
    against a pool measured in gigabytes.
  - `beam_positional_banded_bytes`, previously `banded_bytes` in
    `math/positional_banded.c`, so `beam_insights_logo_cost` reports the same
    figure the sweep is guarded on. `budget.h` requires a guard and its
    allocation to come from one expression; an estimator that disagreed with
    the guard would be that defect wearing a different hat.

`exact.py` grew from 280 quantities to 336: the logo's probability, entropy,
information and heights are now checked against entropy computed by hand from
the enumerated support. That is deliberate placement. `numeric.json` pins a
quantity against a recording of itself, so a logo wrong from the day it was
written would pass it forever; `exact.py` is the only check with an
independent reference.


# Why six baselines were re-recorded for depth-matched Hill profiles

Re-recorded 2026-09-15 for `beam_model_log_mellin_many`,
`BeamModel.log_mellin_many` and `BeamModel.hill_profile`, and the `diversity`
subpackage. Previous copies kept as `*.predepth.txt`.

Compared as SETS, which is how `check.py` compares them, except
`python_api.txt`, which it compares line for line. **Nothing was removed from
any of the six** -- the one line that left `python_api.txt` is the old
`__all__`, replaced by one naming three more.

- `cbeam_methods.txt`    +1: `log_mellin_many`
- `c_public_symbols.txt` +1: `beam_model_log_mellin_many`
- `c_symbols.txt`        +2: the public one above, and `jet_sweep_fan`, which
  is internal: declared only in `src/native/internal/beam/dp.h`, beside the
  `jet_sweep` whose bits it is held to.
- `python_api.txt`      +53 lines: the two `BeamModel` methods,
  `DepthMatchedProfiles`, `ResamplingBand`, `depth_matched_hill_profiles`,
  and three names in `__all__`.
- `pytest_cases.txt`    +47: `tests/python/math/test_hill_profile.py` (24) and
  `tests/python/diversity/test_depth_matched.py` (23)
- `c_cases.txt`          +5: `tests/native/test_mellin_many.c`

`numeric`, `saved-model bytes` and `thread independence` stayed green across
the change, which is the half of the argument a re-record cannot supply: the
change adds entry points and alters no existing one. Separately, `hill_number`,
`log_mellin`, `entropy` and `path_count` were compared hex for hex before and
after on nine further models, both alphabets and both worlds included -- 684
values, none moved.

`exact.py` grew from 336 quantities to 406: `log_mellin_many` at five orders,
two of them negative, and `hill_profile` at five orders including both
corners, on each of the seven amino-acid configurations. Against the
enumeration rather than against the single-order forms, which the C and Python
suites already pin them to with `==`: a fused sweep wrong the same way at every
order would pass that comparison and cannot pass this one.

# Why the C test inventory was re-recorded (log-Z combined kernel)

Re-recorded 2026-09-16. One test added, nothing removed; the prior file is
kept beside it as `c_cases.prelogz.txt` so the change is auditable.

    + test_sparse_combined_max_and_marked_rows

It pins the contract of the combined thin-frontier path in
`beam_compute_log_z`, which now asks one traversal for two things: the exact
maximum over every occupied state, and complete rows for a marked subset. The
test checks both halves against the old state-at-a-time definition -- the
maximum against `reference_layer_max`, and every marked row byte-for-byte
against `beam_state_weights`, including marked states whose forward-wide row
is absent and whose defined output is therefore an all--inf row.

The addition was not taken on trust. Across the same change `numeric` (78
pinned hex floats), `exact against enumeration` (406 quantities), `thread
independence` and `saved-model bytes` were all green, the Python suite held at
735 passed, and every one of 18 foundation-model quantities -- including
`n_nonzero_cells` 63,136,647, `path_count`, `entropy`, the 16384-bin counting
spectrum and the positional marginals -- was bit-identical to the pre-change
binary.
---

# The single-expert model, 2026-09-21

Branch `feature/single-expert-model`. Six baselines move and one does not,
and this section is written BEFORE the re-record so that what is expected to
move is on the record independently of what did.

This is a model change, not a refactor. Nothing will be bit-identical and
nothing should be. The gate below therefore cannot certify the change; it can
only certify that the change is the ONLY change, which is what re-recording
in a commit that touches nothing else is for.

## What was verified first

Re-recording to make a failure go away is the hazard this file exists to
prevent, so the preconditions were checked and are recorded here.

- **C suite: 315 passed, 0 failed.** No tolerance was loosened without the
  bound that justifies it written beside it.
- **Python suite: 675 passed, 4 skipped, 0 failed.**
- **`exact.py`: 336 quantities against brute-force enumeration, worst
  deviation 8.8% of its tolerance.** This is the check that compares against
  arithmetic rather than against a recording, so it is the one that can fail
  when a baseline cannot, and it passes.
- **The independent reference was PORTED, not deleted.**
  `tests/reference/beam_model.py` is rewritten from the specification rather
  than from the new C, because deriving it from the implementation would make
  the agreement test a tautology. Measured: the two agree to 8.9e-16 and
  agree exactly on which sequences are in the support.
- **Thread independence checked directly**, not through the baseline:
  bit-identical at 1, 4 and 16 threads. The baseline entry fails only because
  it records the old model's values.

## What moves, and why

`python_api.txt`. `BeamModel.__init__` and `Builder.__init__` lose
`depth_cap`, `coefficients`, `kappa`, `kappa_wide` and `kappa_len`. The model
has three free parameters now: the context order and the two anchor weights.

`c_symbols.txt`, `c_public_symbols.txt`. `beam_mix` loses three parameters;
`beam_depth_part`, the per-expert row accessors and the table-kind enum are
gone.

`pytest_cases.txt`. **Eighteen removed, fourteen added**, and every one is
accounted for below. The gate prints only the first six of each, so an
earlier draft of this section said "six and six" from reading its output --
which is the imprecision this file exists to prevent, and is corrected here
by diffing the recorded files rather than the report.

Ten of the eighteen are the on-disk compatibility fixtures, five under
`test_an_older_file_still_loads_with_the_same_values` and five under
`test_an_older_file_survives_a_round_trip_through_the_current_format`. They
become ten others, `test_an_older_file_is_refused_and_says_why` and
`test_the_refusal_is_not_a_checksum_complaint`, because formats 1 to 5 are
now refused: their depth index was clamped, so which depth an observation
came from was discarded at training time and no transformation recovers it.
The five fixture FILES are kept, unmodified. What they are evidence of has
changed from "this build reads them" to "this build declines to misread
them", and regenerating them would turn evidence about the past into a
recording of the present. The second of the two new tests exists because the
dangerous failure was never refusal: before the format bump an old file
carried the same magic, header size and format number as a new one, so
nothing would have rejected it, the payload extents would simply have been
wrong, and it would have surfaced as a checksum complaint -- blaming an
intact file for the reader's mistake.

Three more are `test_sparse_strict_is_bit_identical_to_dense_strict`, which
loses its `depth_cap` axis: `[2-5-None]` becomes `[2-None]`. Reparametrised,
not deleted.

The remaining five are deletions whose subject is gone:
`test_coefficients_must_sum_to_one` (replaced by
`test_single_anchor_weights_are_accepted`, the fourteenth addition),
`test_strict_defaults_kappa_to_zero_but_explicit_wins`, the two
`test_out_of_range_configuration_is_refused[...-depth_cap]` parametrisations,
and `test_incompatible_members_are_refused_at_construction[differs3]`, which
was the mixture shape-mismatch case built on `depth_cap`.

`c_cases.txt`. Six removed, four added.

  - `test_depth_cap_is_clamped`, `test_layers_beyond_the_depth_cap` --
    subject deleted.
  - `test_state_covers_the_mid_expert` becomes
    `test_the_state_is_exactly_one_context_wide`, and its assertion INVERTS:
    an order-2 model carries a 2-residue state where it used to carry 3.
  - `test_rejects_uncalibrated_coefficients` becomes
    `test_single_anchor_weights_are_accepted`. The weights should sum to 1 and
    are deliberately not refused when they do not, because scoring one anchor
    alone is the only way to separate a partition function below 1 into its
    two causes.
  - `test_sparse_requires_strict_zero_backoff` becomes
    `test_sparse_requires_strict`.
  - `test_legacy_format_files_still_load` becomes
    `test_legacy_format_files_are_refused_by_name`.

`numeric.json`. 60 of 78 keys move. **18 do not, and each is principled** --
this was checked with `BEAM_NUMERIC_ALL=1`, which lists them, because a key
that should have moved and did not is a code path that was missed:

  - `lenpmf` (6 keys): the empirical length distribution. Same corpus.
  - `D0` at orders 3 and 4 (4 keys) and `topology` at orders 3 and 4 (4 keys):
    the closed-world support is set by the BINDING expert. At order 4 that was
    the order-4 wide table both before and after; at order 3 the old wide and
    mid were both order 3. `o2/strict/D0` and `o2/*/topology` DID move,
    because the old order-3 mid expert was WIDER than an order-2 wide one and
    was the binding constraint there, and because `state_order` went 3 to 2.
  - `unseen` in strict mode (3 keys): still exactly `-inf`.
  - `o2/open/D0` (1 key): the open world's support is the full grammar.

  All six blocks have moved keys, which is the check that no code path was
  missed.

`fixture_sha256`. Different tables, and the file format is now 6.

`threads.json`. Same values at 1, 4 and 16 threads; different values.

## What does not move

`cbeam_methods.txt`. No entry point was added or removed. The wire format
between `_cbeam` and `config.py` narrowed from `OOiii(ddd)(ddd)dd(dd)pps` to
`OOii(dd)pps`, which is a change of arity and not of membership.

`header_file_refs_historical.txt`. Eight historical mentions, unchanged.

## `c_symbols.txt`, same branch, one symbol

`beam_build_hierarchy` removed. It built the backoff parent levels, and the
single-expert change deleted all five backoff strengths, so it had no caller
left. `smoothing.c` goes from 190 lines to 62: four of its five functions
were the hierarchy and its helpers, and what survives is
`beam_to_log_inplace`.

Recorded separately from the re-record above, and after it, because it is a
different act. The first was "this model produces different numbers"; this is
"this function no longer exists". Folding them together would have hidden a
deletion inside a diff nobody would read line by line, which is the failure
this file exists to prevent.

Nothing else moved: the C suite stays at 315 passing and the Python suite at
675, both run against a clean rebuild.

One comment in `finalize.c` went stale with it. It justified a sparse-storage
condition by saying that if the rule ever relaxed, `beam_build_hierarchy`
reads counts across tables and would find them gone. There are no longer
several tables to read across, and no hierarchy to read them. The condition
is still written out rather than assumed, for the reason that survives: the
config check guards construction, and a file could carry a header this code
would otherwise trust.

## The storage constants, re-measured

The implementation plan flagged three storage constants as tuned against the
old three-table geometry and therefore possibly stale. Measured on the new
model, with a 200,000-sequence corpus drawn from the pooled release table at
order 4, `max_length` 22, closed world:

```
table        dense rows     occupied      occ%   sealed      pool      dict   repeat
forward         4,278,582      254,357    5.945%     yes    56,775    26,356    12.2x
backward        4,278,582      268,909    6.285%     yes    56,022    28,012    11.2x
```

**All three gates fire exactly as their own comments say they should**, and
none needs changing:

  - The rank-seal gate fires below 12.5% occupancy. Measured 5.9% and 6.3%,
    so a per-repertoire model still seals, which is what the comment says the
    threshold is for.
  - The interning gate fires when at least a quarter of rows repeat. Measured
    77.7%, against the 73.1 to 79.1% the comment records for a donor.
  - `BEAM_PACK_MAX_DICT` is not a tuned constant at all: 65,536 is what a
    two-byte index can name. Measured dictionaries are 26,356 and 28,012, well
    inside it. Packing cuts the payload by 66%, from 2,518,504 bytes to
    853,722.

**One earlier note in this branch was wrong and is corrected.** I recorded in
`test_packed_cells.c` that the packing repetition factor had fallen to 1.46
against a gate assuming 2, and called it the constant being stale. It is the
FIXTURE. That test builds from residues drawn uniformly at random with
weights 1 to 60, so contexts almost never recur and `log(count/total)` takes a
different value nearly every time; uniform noise is the worst case for a
dictionary. Real repertoire data has shared motifs and packs 11 times over.

The test now asserts the break-even rather than a margin -- packing pays when
`dict * 4 < cells * 3`, since a cell costs two bytes and a distinct value
eight -- which holds on the noise fixture and has enormous room on data.

The rank-seal timing trade (scoring faster, Hill sweep slower) has NOT been
re-measured. The constant still selects the right representation, which is
what the occupancy figures above establish; whether the crossover point moved
is a benchmark, and it would change only how much memory is returned, not
which answers come out.

# Why six baselines were re-recorded for model metadata

Re-recorded 2026-09-21, tag `premeta`, for `BeamModel.metadata()` and the
format-7 provenance it reads. The previous files are kept as `*.premeta.*`.

## What moved, from a diff of the files rather than from the gate's output

    python_api.txt       1 line changed, 2 added, 0 gone
    pytest_cases.txt     11 added, 0 gone
    c_cases.txt          2 added, 0 gone
    cbeam_methods.txt    3 added, 0 gone
    c_symbols.txt        3 added, 0 gone
    c_public_symbols.txt 3 added, 0 gone
    numeric.json         1 key changed: fixture_sha256
    threads.json         byte-identical

The gate prints six added pytest cases and the file gained eleven. Both are
right and the file is the one to quote: the gate compares deduplicated test
NAMES, and five of the eleven are names that already existed elsewhere in the
suite. This section is written from `diff`, which is why it disagrees.

Added, and none of them replaces anything:

  - `metadata(self, *, lengths=True, support=False)` on BeamModel, and the
    module-level `file_provenance_span()`.
  - Eleven cases in `tests/python/model/test_metadata.py`.
  - Two C cases: `test_provenance_is_recorded_and_aggregated` and
    `test_depth_occupancy_sums_to_the_nonzero_cells`.
  - Three public C symbols, and the three `_cbeam` callables over them:
    `beam_model_provenance`, `beam_model_depth_occupancy`,
    `beam_model_file_provenance_span`.

`c_symbols.txt`, `c_public_symbols.txt` and `cbeam_methods.txt` are not
written by `--record`, by design: adding a public symbol should be a
deliberate edit rather than a side effect of a recording run. They were edited
by hand to add exactly the three names above.

## The digest moved, the file did not

    fixture_bytes   233050 -> 233050   (unchanged)
    fixture_sha256  9661451a... -> cba4c711...

The saved file is the same SIZE because provenance was written into bytes the
header already had: three `int64` fields in the space formats 1 to 5 spent on
the expert mixing coefficients, which the single-expert model left dead. The
static assertion that the header is 144 bytes is unchanged and still fires.

The digest moved because what is hashed moved, not because the bytes did. A
`.beam` file used to be a pure function of the corpus, and `fixture_sha256`
hashed the whole of it. Three of those bytes now read a clock, so hashing the
whole file would compare a timestamp against a recording of itself and fail
every run from here on. That is a genuine loss and it is stated rather than
absorbed: the check now hashes everything EXCEPT the provenance window and the
trailing CRC that covers it.

Two things keep that from being a quiet weakening:

  - The window is not hardcoded anywhere. `beam_model_file_provenance_span`
    derives it with `offsetof` from the first and last provenance field, with
    static assertions that the three stay contiguous, and both callers --
    `check.py` and `test_saving_a_frozen_model_writes_the_same_bytes` -- ask
    for it. A field added between them moves the window instead of leaving a
    stale offset aimed at payload.
  - The C test asserts the arithmetic of its own skip list: the window is 24
    bytes, and the number of bytes it compared is exactly the file size minus
    that window minus the four-byte CRC. A skip list that grew to swallow
    payload fails there rather than passing quietly.
    `test_provenance_is_the_only_thing_two_identical_builds_disagree_on`
    checks the same property from Python and decodes the window to confirm it
    is aimed at the timestamps and not at dead bytes.

So the reach that was lost is 28 bytes of a 233,050-byte file, all three
fields of it unreadable as anything but a clock.

## What did NOT move, which is the argument that nothing broke

`numeric.json` holds 80 lines. The 78 the gate compares -- every count,
probability, entropy, Hill number and partition function in it -- are
bit-identical across this change, and `fixture_bytes` is unchanged too, so
`fixture_sha256` is the only line that moved;
`threads.json` is byte-identical; `exact` still passes 336 quantities against
brute-force enumeration at 8.8% of its worst tolerance. Metadata only reads
the model -- it computes occupancy from the tables and returns stored
timestamps -- so no count, no probability and no table could move, and these
three are what say so rather than the claim.

## Addendum, same day, tag `prova`: two defects the suite did not catch

Both were found by probing `metadata()` on a loaded and on a compacted model
rather than by the tests, which is worth recording as plainly as the fixes.

    pytest_cases.txt   2 added, 0 gone
    everything else    unchanged

`python_api.txt`, `c_cases.txt`, `numeric.json` and `threads.json` came back
byte-identical, so their `*.prova.*` snapshots were deleted rather than
committed: a snapshot that records no change records nothing.
`c_cases.txt` is unchanged because the new C assertions went INSIDE
`test_provenance_is_recorded_and_aggregated` rather than adding a case, and
`python_api.txt` because `metadata()`'s signature did not move -- only what
its `size` dictionary contains.

### The build timer rose every time the model was opened

A `.beam` file stores counts rather than finalized tables, which is what keeps
a loaded model expandable, so every load rebuilds the tables. That finalize
was being charged to the model. The reported build time therefore grew on
each load, and grew PERMANENTLY if the model was then saved: the foundation
model would accrue a load's finalize per session for ever.

It also contradicted the requirement, which is that the timer aggregate each
time sequences are ADDED. A load adds none.

The load's own finalize is now excluded and a caller's re-finalize still
counts. The round-trip test previously asserted `finalize_seconds >= before`
with a comment explaining why growth was acceptable -- the comment
rationalised the behaviour instead of checking it -- and now asserts equality.
`test_a_caller_s_own_refinalize_still_counts` is the counterweight: without
it, the cheapest way to make the round trip exact would be to stop timing
finalizes at all. The C test gained the same round trip next to the code.

### metadata() raised on a compacted model

`compact()` releases the raw counts, `n_nonzero_cells` inspects them, so
`metadata()` raised on exactly the models most worth asking about: a large
model is deployed compacted. It now reports those two as `None` with
`compacted: True` beside them, rather than raising or substituting a figure
that would read as a real occupancy. The per-length breakdown is unaffected
and asserted equal across `compact()`, since it comes from the finalized
tables that compaction keeps.

`numeric`, `saved-model bytes`, `thread independence` and `exact` are all
unchanged across both fixes, which is what says neither touched the model.

## Addendum, tag `presweep`: what a three-way audit of the branch found

Three agents swept the tree for leftovers of the single-expert change, for
gaps in the metadata work, and for documentation that no longer matches the
code. Every claim quoted below was re-verified here before it was acted on;
several of their other claims were right about the defect and wrong about its
size, which is why the numbers in this section come from `diff` and from the
gate rather than from the reports.

    pytest_cases.txt   4 added, 0 gone
    everything else    unchanged

`c_cases.txt` did not move even though two C test functions were deleted --
neither was ever registered with `RUN_TEST`, so neither was ever in the
baseline. That is the evidence they were dead rather than merely unused.

### Two defects in the metadata feature

**`add` and `subtract` did not carry the build time.** The three corpus
counters moved and the clock did not, so a model assembled from shards
reported `n_observed` rising while `observe_seconds` stayed put, and
`Builder.snapshot()` -- which goes through `add` -- reported 0.0 for a corpus
it had genuinely spent time counting. That is the requirement this feature
exists to meet: aggregate each time sequences are added. `add` now adds the
other model's `observe_nanos` and `subtract` removes it, floored, exactly as
the comment beside the counters already argued for them. `created_unix`
deliberately does not move: absorbing counts is not a re-creation.

**A format-6 file was refused with a false diagnosis.** The metadata commit
widened the "three experts per direction and a capped depth index ... retrain
the model" refusal from formats 1-5 to 1-6. Format 6 is not an older model --
it is this one, written before provenance existed -- so every clause was
false, and for a foundation-sized corpus an expensive thing to be told.

### The fix for that second one was itself wrong, and a fixture caught it

Accepting format 6 looked safe: diffing `3806d4c..46e3468` shows the header
layout byte-identical, provenance occupying the 24 bytes format 6 wrote as
explicit zeros. That diff was the wrong thing to check. The reader gates the
frozen-counts payload on `h.format >= BEAM_FORMAT`, and bumping that constant
to 7 silently stopped it matching format 6, so a format-6 file -- whose counts
ARE frozen -- was read as plain sparse records and reported as truncated. The
gate is now against `BEAM_FORMAT_V6`, which is the version the payload
actually changed at.

`tests/fixtures/format6_sparse.beam` is what found it. It was written by a
worktree at `3806d4c`, the last commit that emitted format 6 -- NOT by
patching a format-7 file with this build, which is the one thing
`test_format_compatibility.py` says a fixture here must never be, and which
would have reproduced the bug rather than exposing it. `format6.json` records
what that build read back, and the test asserts this build reproduces every
`log_pseq`, the path count and the entropy bit for bit.

### Dead code the sweep turned up

- `test_depth_cap_is_clamped` and `test_layers_beyond_the_depth_cap`: defined,
  never registered, both emitting `-Wunused-function`. There is no depth cap.
- Three `uint32_t kind_unused` declarations, left from when `count_table` took
  an expert-kind out-parameter.
- `tests/native/test_alphabet.c`: a refusal case stood without its `++n`, so
  the loop never reached it. That was load-bearing by accident -- sparse AND
  strict is now a VALID config, so had it ever run it would have failed.
- The build is now warning-free.

### The gate lost 45 quantities, and they were duplicates

    exact against enumeration   336 -> 291

`exact.py` built a seventh configuration tagged "no-backoff" to put a badly
conditioned model in the grid. The keyword that switched backoff off no longer
exists, so `kw = {} if kap is None else dict()` had both branches empty and
the seventh config had become a bit-for-bit copy of the sixth -- measuring its
quantities twice under a name for a regime nothing was testing. Removing it
costs nothing: 336 = 7 x 45 + 21 and 291 = 6 x 45 + 21, so exactly one
configuration's worth left and the six that remain are unchanged, which the
unmoved `numeric` and `saved-model bytes` confirm.

## Addendum, tag `prehill`: the bootstrap Hill profile ported onto one expert

`feature/bootstrap-hill-profile` (94799e6) was written against the THREE-EXPERT
model and never merged, so two live figure scripts --
`donor_hill_separability/_remote/pair_separability.py` and
`structure_profiles.py` -- called `BEAM.depth_matched_hill_profiles` and
`BeamModel.hill_profile`, neither of which existed on this branch. They would
have failed on the cluster node after the foundation rebuild.

    python_api.txt    53 signatures added, __all__ modified
    c_cases.txt       1 added        pytest_cases.txt   2 added
    numeric.json      byte-identical        threads.json  byte-identical

`numeric` and `threads` not moving is the claim worth making: the port added
an API and changed no answer.

### What was taken, and what was deliberately left

The branch had three strands. The API came across whole -- `BEAM.diversity`,
`DepthMatchedProfiles`, `ResamplingBand`, `hill_profile`, `log_mellin_many` --
and so did `jet.c` and `mellin.c`, which carry the `log_mellin_many` fusion
measured at 11.7x on the cluster node. All 47 of the branch's own tests pass unmodified
against the single-expert model.

Two conflicts were real. In `table_access.h` the branch side was the
three-expert `beam_lp_wide_row` / `_mid_` / `_len_`; its contribution was not
those functions but `BEAM_INLINE` over plain `static inline`, because at -O2
GCC declined to inline them and that was measured at 3.75% of cycles inside
the edge-weight kernel. The single accessor now carries it, since the reason
survives the model change.

In `edge_weights_kernels.h` the branch's work was specific to three experts --
hoisting invariant backward mid and length rows out of the per-residue loop --
and there are no such rows now, so HEAD was taken whole. No caller anywhere
still references `_with_fw`, `beam_lp_mid_row` or `n_ctx_mid`; the
optimisation was self-contained in that header.

The `beam_compute_log_z` fusion (69.36s -> 55.97s) was NOT ported. It was
measured against a kernel that no longer exists, and re-deriving it for the
single-expert shape is a separate piece of work with its own measurement.

## Addendum, tag `preceiling`: the coverage denominator was counting the unreachable

    pytest_cases.txt   4 added, 1 gone (a rename plus a parametrisation)
    everything else    unchanged

`metadata()` reported `rows_possible` as `2 * L * radix ** order` -- every
context the alphabet can spell, at every depth. Most of those rows cannot be
addressed by any sequence. At depth `d` only `min(d, order)` context slots are
free; the rest are the sentinel that pads that direction's anchor, so
`R ** min(d, order)` rows exist there and the remainder are structurally
unreachable rather than merely unobserved.

Measured on 60,000 distinct 6-mers, which saturate the shallow depths:

    depth   rows observed   old denominator   reachable
      0           1             194,481            1
      1          20             194,481           20
      2         400             194,481          400
      3       7,994             194,481        8,000

So a model that had found everything reachable at depth 0 was reported at
1/194,481 of it. The denominator is now `2 * sum_d R ** min(d, order)`.

### Checked against brute force, not argued

Enumerate EVERY sequence of a length over the whole alphabet and the cells the
model then holds ARE the reachable set, with nothing sampled and nothing
assumed:

    L   sequences   n_nonzero_cells   cells_possible   coverage
    2         400             840              840       1.0000
    3       8,000          16,840           16,840       1.0000
    4     160,000         336,840          336,840       1.0000

A model built from every sequence of a length now reads as 100%. Under the old
denominator length 4 read as 1.08%, claiming 1,555,848 possible rows where
16,842 exist.

`test_the_possible_cell_count_is_what_brute_force_occupies` is that table, and
it fails if the addressing in `indexing.h` moves.

### Where the check came from

The manuscript's figure work already had this reasoning and its own
brute-force verifier, written when the figure was built.
It was the only place that knew, and it ran only when the figure ran. The
check now lives in the test suite; the figure asserts agreement with
`metadata()` instead of keeping a second, separately-verified opinion.

That figure was also reworked for the single expert. Its ceiling lost the
wide/mid/len split and the `depth_cap` clamp, and its union over lengths
collapsed: a cell is addressed by (direction, depth, context) with no length
in the address, so a shorter length's depth set is a strict subset of a longer
one's and the union is simply the longest length's ceiling. The old
`max(wide) + max(mid) + sum(len)` existed because one of the three tables
carried the length; none does now.

`numeric`, `threads`, `python_api` and `c_cases` are unchanged: this moves a
reported denominator, not an answer, a signature or a test binary.

## Addendum, tag `presum`: one test recorded late

    pytest_cases.txt   1 added, 0 gone
    everything else    unchanged

`test_cells_observed_may_not_be_summed_over_lengths` was committed with the
storage re-measurements and its inventory line was not recorded with it, so
the gate failed on the next run. It pins that per-length `cells_observed` must
not be summed -- a cell carries no length in its address, so a depth-3 cell is
read by every length from 4 up and the sum counts it once per length -- and
that the frozen and mutable count paths agree, which is what the sparse
foundation model will exercise.

`numeric`, `threads`, `python_api` and `c_cases` are all unchanged.

## Addendum, tag `prelayer`: log Z(L) split across its layers

    python_api.txt   2 added      c_cases.txt      1 added
    pytest_cases.txt 10 added     c_symbols/public/cbeam  1 each
    numeric.json     byte-identical    threads.json  byte-identical

`numeric` and `threads` not moving is the claim: this adds a reading of the
trellis and changes no answer.

`log P(s) = log W(s) + log pi(L) - log Z(L)`, and both trailing terms belong to
the sequence's LENGTH rather than to any position in it. Anything reading a
per-position cell -- a K x L matrix over a panel of per-donor models -- has to
place them, and spreading them evenly over L is arithmetically valid and
analytically arbitrary: any weights summing to one give the same row total and
a different matrix.

The two terms are NOT equally placeable, and separating them is the point.

`log Z(L)` has positional structure. It is a forward sum over the trellis, a
forward sum factorises by layer, and `partition.c` was already accumulating
the per-layer factors into a scalar and discarding the breakdown. Writing `M_i`
for the mass once residue i has been emitted, `Z(L) = prod_i (M_i / M_{i-1})`.
`beam_model_log_partition_by_layer` returns `log M_i`, so the caller differences
it and the split is the model's own.

It TELESCOPES, which is the property worth having here: the last entry is
`log Z(L)` bit for bit, so the identity holds by construction rather than to
within a tolerance. Re-summing the differences costs about one ULP over L
terms, which is why the API says to read the end point rather than re-add.

It is also far from even. On the test fixture one layer carries more than half
of `-log Z` while four carry essentially none; the uniform split would have put
the same share on each. `test_the_split_is_not_the_uniform_one` fails if that
ever stops being true, so the construction cannot silently degenerate into the
arbitrary split it replaces.

`log pi(L)` has no positional structure at all -- one number off the observed
length histogram, with no decomposition to find. `log_pseq_by_position` places
it on the FINAL position, for the same reason the sink goes there: the length
is settled once the sequence ends. That is a convention and is documented as
the one arbitrary choice in the vector.

COST is one add inside a loop that already rescales and collects every
surviving state, plus one forward sweep per call where `log_partition` reads a
value cached at finalize.

# Why five inventories were re-recorded for tempering

Re-recorded 2026-09-29, for `BeamModel.tempered` -- the tempered law
`P_t(s) proportional to P(s)^t` materialised as a model rather than carried
inside a sweep.

Five files, and every one of them gained lines without losing any. That is
the whole claim, and it is checkable rather than asserted:

    cbeam_methods.txt        +1  -0     temper
    c_public_symbols.txt     +1  -0     beam_model_temper
    c_symbols.txt            +1  -0     the same, newly external
    python_api.txt           +1  -0     def tempered(self, t: 'float') -> 'BeamModel'
    pytest_cases.txt        +14  -0     tests/python/model/test_tempering.py

`git diff verification/baseline/` shows no `-` line in any of them.

Nothing NUMERIC moved, which is the part worth stating plainly. `numeric`
(78 keys, order 2/3/4 x open/strict), `exact against enumeration` (351
quantities), `saved-model bytes` and `thread independence` all passed
UNCHANGED against the recordings made before this work. Tempering adds an
operation and alters no existing one: `beam_model_temper` is only ever
reached through `tempered`, it is the only caller of the scaling it performs,
and it runs on a COPY, so no model that existed before can observe it.

The new C symbol is public rather than internal because the header declares
it, which is deliberate: it is an operation on a model, of the same standing
as `beam_model_add` and `beam_model_compact` beside it, and the note the gate
prints about a symbol newly external is the honest description of a function
that was written for this purpose rather than exposed by a file split.

The fourteen cases are listed here so a later reader can tell an added test
from a renamed one:

    test_tempering_at_one_is_the_identity
    test_the_defining_identity
    test_the_tempered_mellin_transform_is_the_original_reparametrised
    test_the_tempered_model_is_a_distribution
    test_the_length_prior_is_the_tilted_share
    test_tempering_reweights_the_support_without_widening_it
    test_the_entropy_follows_the_mellin_derivative
    test_raising_the_exponent_lowers_the_entropy
    test_within_one_length_the_ranking_survives
    test_what_tempering_refuses
    test_the_result_has_no_counts_left
    test_the_original_is_untouched
    test_the_identity_holds_for_every_storage_and_world[cfg0]
    test_the_identity_holds_for_every_storage_and_world[cfg1]

None of them replaces anything. Each was also shown to FAIL against a
deliberately broken implementation before being trusted: dropping `Z_t(L)`
from the length prior fails 7, never recomputing `Z_t` fails 8, scaling only
the N-anchored table fails 6, skipping the sparse dictionary branch fails 5,
and leaving the length prior unnormalised fails 7. A test battery that has
never failed pins nothing, and this one was made to.

## What this re-record deliberately did NOT absorb

`pytest_cases.txt` was recorded at 778 cases: the 764 the previous baseline
held, plus the 14 above. The suite as it stands in this working tree collects
**785**, and the seven-case difference is `tests/python/likelihood/
test_lattice.py`.

Those seven were left out on purpose. `tests/python/likelihood/` and
`src/BEAM/likelihood/` are UNTRACKED -- `git ls-files` returns nothing for
either -- so they are uncommitted work in the tree rather than part of the
repository. Recording them would pin, in a tracked baseline, tests that no
fresh clone and no `git clean` can produce, and the gate would then fail for
everyone else with those seven under `missing`.

So the gate's `pytest inventory` row FAILS on this branch, and it failed the
same way before this work: the previous baseline's 764 contains no
`test_lattice` case either, while the files were already present and already
collectable. The row is a statement about the untracked likelihood work, not
about tempering. Committing that work, or removing it, is what resolves the
row; re-recording around it would only hide which of the two happened.

# Why every baseline was re-recorded for the hierarchical prior

Re-recorded 2026-09-29, tag `preprior`: the closed world (`strict=True`) and
the open world (`strict=False`, a Laplace add-one) were REMOVED and replaced by
one model, a hierarchical Bayesian prior. Every row of either table is now the
posterior mean of a Dirichlet centred on its parent, the same depth with one
residue less of context,

    P_k(x) = (n_k(x) + alpha[k] * P_{k-1}(x)) / (n_k + alpha[k]),

down to the depth alone and then the uniform 1/R, and the length prior is the
same rule over lengths 1..max_length. Every string up to `max_length` is
possible; an unobserved context predicts what its shorter context predicts.
This is a change of MODEL, so every number moved, and every file below was
re-recorded from one gate run (`check.py --record preprior`) with the previous
copy kept beside it.

## The independent witness passed before anything was recorded

`exact.py` was moved to the new support first -- every length 1..max_length,
168,420 amino-acid strings per configuration, orders 2/3/4 crossed with the
default prior and an uneven one (strengths five orders of magnitude apart
between levels) -- and passed all 351 quantities, worst 4.4% of its tolerance.
The recorder refuses to write while it fails. Beyond the gate, the finalized
tables match a plain-Python evaluation of the rule to ~1e-14, and
`tests/reference/beam_model.py` (rewritten for the prior, with its own Z(L)
sweep) matches whole-model scores to ~1e-13.

## What moved

    numeric.json      all 78 keys, relabelled o{2,3,4}/{default,uneven}
                      from o{2,3,4}/{open,strict}; D0 is now sum_L 20^L
                      exactly (3.449e19 at max_length 15); fixture sha256
                      cba4c711.. -> 64c3b695.., 233,050 -> 233,082 bytes
                      (format 8: the header carries the prior's strengths)
    threads.json      re-recorded; identical at 1, 4 and 16 threads
    python_api.txt    1135 -> 1234 lines: `strict=` removed from BeamModel
                      and Builder; `alpha=`, `alpha_length=`, `set_alpha`,
                      `fit_alpha`/`AlphaFit` added, and the likelihood
                      package's public API (below)
    pytest_cases.txt  778 -> 817: +142 -103, the migration of every test
                      that asserted a closed-world fact, the new prior and
                      format tests, and tests/python/likelihood
    c_cases.txt       325 -> 331: +32 -26, the same migration in C
    cbeam_methods     +set_prior
    c_public_symbols  +beam_model_set_prior, -beam_model_is_legacy_file
    c_symbols         the same, and -beam_to_log_inplace (the add-one's
                      log conversion, dead with it)

`beam_model_is_legacy_file` is removed on purpose: only the current file
format (8) is read, and a file from an earlier development build is refused
with its format number and "Rebuild the model from its sequences". There are
no readers for formats 1-7 left to test.

## What this re-record absorbs that the previous one declined

The tempering section above left `tests/python/likelihood/` out of
`pytest_cases.txt` because it was untracked. It is recorded now: the
likelihood package is part of this branch's work and is to be committed with
it. If it is not, this row fails for exactly that reason, which is the
honest place for it to fail.

# Why the default-prior baselines were re-recorded for estimated strengths

Re-recorded 2026-09-29, tag `preauto`. A model built without `alpha=` no longer
uses a fixed strength of 10: finalize estimates each level's strength, and the
length prior's, as the maximum of the evidence of the model's own counts (the
Dirichlet-multinomial marginal likelihood, exact) under a weak log-normal
hyperprior centred on 10. So every quantity of a DEFAULT model moved, and
nothing else did.

    numeric.json      33 of 78 keys: exactly the o{2,3,4}/default ones, whose
                      strengths are now estimated. The o{2,3,4}/uneven keys
                      name their strengths and are bit-identical. The fixture
                      grows 233,082 -> 233,090 bytes: format 9, whose header
                      records which strengths were estimated.
    threads.json      re-recorded; identical at 1, 4 and 16 threads, which is
                      the property the estimate was written to keep (its sums
                      run in fixed chunks, whatever the thread count).
    python_api.txt    +1 -1: fit_alpha's search bound, 1e6 -> 1e12, the same
                      range the estimate searches.
    pytest_cases.txt  +6 -1: the evidence, thread-independence, round-trip
                      and "auto" tests; the default-is-ten test is replaced
                      by the one saying the default is estimated.
    c_cases.txt       unchanged.

`exact.py` passed before recording (351 quantities, worst 4.0%). The estimate
itself is checked in `test_hierarchical_prior.py` against the evidence
recomputed in plain Python with `math.lgamma`, level by level.

# Why the baselines moved for complex Mellin orders

Re-recorded 2026-09-30, tag `precomplex`. The power sum M(q) = sum_s P(s)^q is
now computed at COMPLEX q, and a module computes occupancy quantities exactly
from it, so the public surface grew and nothing that existed moved.

    cbeam_methods.txt      +2 -0  log_mellin_complex, log_mellin_line
    c_public_symbols.txt   +2 -0  beam_model_log_mellin_complex,
                                  beam_model_log_mellin_line
    c_symbols.txt          +4 -0  the two above, and the internal sweeps
                                  jet_sweep_cfan and jet_sweep_line
    python_api.txt         +2 -0  BeamModel.log_mellin_complex,
                                  BeamModel.log_mellin_line
    pytest_cases.txt      +58 -0  test_mellin_complex.py (19),
                                  test_mellin_line.py (13),
                                  analytics/test_exact_occupancy.py (26)
    c_cases.txt            +6 -0  tests/native/test_mellin_complex.c
    numeric.json           unchanged (re-written by the recorder, byte-identical)
    threads.json           unchanged (likewise)

`exact.py` passed before recording, now at 411 quantities (+60: complex
orders and the vertical line, each against the enumerated sum as
M / M(Re q)), worst 5.8% of its tolerance. The per-edge `exp` of
`log_mellin_complex` was made shared across orders with an equal real part
and shift, and held bit-identical to the build before it on 44 orders.

# Why the test inventory moved for batched exact occupancy

Re-recorded 2026-09-30, tag `prebatch`. `ExactOccupancy` gained batch
methods, persisted contour lines and a planner that builds one line at a time;
no C changed, so only the test inventory moved.

    pytest_cases.txt      +20 -0  analytics/test_exact_occupancy.py, ten tests
                                  on both alphabets: novelty (and its underflow
                                  and unresolved cases), private_at_depth, the
                                  vectorised richness, the line round trip,
                                  merging saves, the longer of two lines, the
                                  refusal of another model's file, and a batch
                                  building no more lines than one depth at a
                                  time
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities, worst 5.8% of its tolerance. The full suite: 899 passed, 1
skipped.

# Why the test inventory moved for logged contour lines

Re-recorded 2026-09-30, tag `preline4`. `ExactOccupancy` logs one INFO
record per contour line it computes or extends -- its cost and how many of
the values waiting on it it resolved -- so a long batch can be followed.

    pytest_cases.txt       +2 -0  test_every_line_computed_is_logged, both
                                  alphabets
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

Recorded with the four-orders-at-a-time line sweep of the next commit already
built, which moved none of these: `numeric`, `thread independence` and
`exact.py` (411 quantities, worst 5.8% of its tolerance, as before) passed
unchanged. The full suite: 901 passed, 1 skipped; the C suite 337 passed.

# Why the test inventory moved for the sampled Hill numbers

Re-recorded 2026-09-30, tag `predeficit`. `ExactOccupancy` gained
`sampling_deficit_many` -- S(N) = sum_s P D(N P), which makes a Poisson
sample's expected Shannon entropy H - S(N) and so its Hill D1 exact -- and
`poisson_richness_many`, its D0. No C changed.

    pytest_cases.txt      +17 -0  analytics/test_exact_occupancy.py: the
                                  deficit kernel against a 30-digit
                                  reference; S(N) at six depths and deep in
                                  N; Poisson richness; each on both alphabets
                                  (the deep-N case skips the amino-acid model,
                                  whose direct sum is too slow there)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities, worst 5.8% of its tolerance. The full suite: 917 passed, 2
skipped.

# Why the baselines moved for scoring straight from Arrow buffers

Re-recorded 2026-09-30, tag `prepacked`. Scoring a parquet column spent most
of its time making a Python string per sequence and a Python float per score.
`beam_model_log_pseq_packed` scores sequences packed end to end in one buffer
-- a string column's bytes and offsets, as Arrow holds them -- and
`BeamModel.log_pseq_arrow` hands it a pyarrow column directly;
`log_pseq_parquet` now uses it. Every score is bit-identical to
`log_pseq_batch`. Nothing that existed moved.

    cbeam_methods.txt      +1 -0  log_pseq_packed                 (by hand)
    c_public_symbols.txt   +1 -0  beam_model_log_pseq_packed      (by hand)
    c_symbols.txt          +2 -0  the above, and beam_encode_n,
                                  the length-bounded encoder      (by hand)
    python_api.txt         +1 -0  BeamModel.log_pseq_arrow
    pytest_cases.txt       +6 -0  io/test_arrow_scoring.py: bit-identity on
                                  string and large_string columns, a slice
                                  starting mid-buffer, a chunked column,
                                  nulls as NaN, log_pseq_parquet
    c_cases.txt            +1 -0  test_packed_matches_scalar_and_refuses_bad_offsets
    numeric.json           unchanged (re-written by the recorder, byte-identical)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording and on everything after,
`exact.py` at 411 quantities, worst 5.8% of its tolerance. The full suites:
Python 923 passed, 2 skipped; C 338 passed.

# Why the test inventory moved for a planner that knows when to stop

Re-recorded 2026-09-30, tag `prefutile`. On the foundation, U(n) at n ~ 1e70
and beyond is too small for any contour line to resolve to rel_tol, and the
planner kept building finer lines that resolved nothing -- six of 3-4
minutes each before the step was stopped. A parameter whose own new line does
not improve its bound tenfold is now finished, and a batch stops after three
new lines in a row resolve nothing; what is left is returned with the bound
it has. No C changed.

    pytest_cases.txt       +2 -0  test_a_value_no_line_can_resolve_stops_the_planner,
                                  both alphabets
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 925 passed, 2 skipped.

# Why the saved-model bytes moved for loading under the stored prior

Re-recorded 2026-09-30, tag `prestoredprior`. A model whose prior strengths
are estimated from its counts stores the estimates, and every load estimated
them again from the same counts -- the same numbers, 48.5 of a 53 s load on
the foundation. The header word that was written zero, `reserved`, is now
`flags`: bit 0 says the model was finalized when written, so the strengths it
stores fit its counts, and a load finalizes under them. A file without the bit
-- every file written before today -- is re-derived as it always was, and
readers from before today never read the word, so both directions still load.

    numeric.json           fixture_sha256 7e036f72... -> 746ffe58..., and
                           nothing else: the fixture is finalized when saved,
                           so its flags word is now 1. fixture_bytes unchanged
                           (the word was already there). The foundation, saved
                           again, differs from its old file in exactly byte 28
                           (this word) and the trailing CRC, loads in 7.7 s
                           instead of 52.6, and scores 20,000 sequences
                           bit-identically.
    pytest_cases.txt       +2 -0  test_persistence.py: a finalized model loads
                                  under the strength its file stores (one
                                  planted in the header is used, not
                                  re-estimated), and a file without the flag
                                  still re-estimates
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. Full suites: Python 927 passed, 2 skipped; C 338 passed.

# Why the test inventory moved for skipping lines below the rounding floor

Re-recorded 2026-09-30, tag `prefloor`. The foundation's discovery curve
spent 9.5 of its 12 minutes on three lines for U(n) at its 71 deepest depths
that resolved nothing: those values are smaller than the rounding of the
contour sum that forms them, and a finer or longer line repeats that. The
engine now reports each value's rounding floor apart from its bound, and the
planner builds no line for a value whose best floor already exceeds its
tolerance; it keeps the bound it has. No C changed.

    pytest_cases.txt       +4 -0  a value below its rounding floor builds no
                                  new line (with lines present), and a fresh
                                  batch of them at most one; both alphabets
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 931 passed, 2 skipped.

# Why the test inventory moved for one lower-q line at the rounding floor

Re-recorded 2026-09-30, tag `prelowq`. The pipeline showed the previous
commit's skip was too eager: three lines at q ~0.17 resolved none of 17
deficit values, and one at q = 0.12 then resolved 16. A value at its rounding
floor is at the floor OF THAT q; the sum cancels less at a lower q. So a batch
now gets one line at half the q of such a value's best line, its step scaled
to keep the aliasing margin, before those values keep the bounds they have.
One per batch, not per value: each halving doubles a line's cost. No C
changed.

    pytest_cases.txt       4 renamed, 0 added or dropped: "builds no new
                           line" -> "builds at most one new line", "a fresh
                           batch builds at most one line" -> "at most two"
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording. The full suite: 931
passed, 2 skipped.

# Why the C test inventory moved for a faster line sweep

Re-recorded 2026-09-30, tag `prelinespeed`. Profiling a 2,048-order line on
the foundation (887M complex multiply-adds per order) found a quarter of the
time in the multiply-add itself. The rest went to 13 of 40 threads sitting
idle, because stretches were sized for one thread per length; to rotations
built one dependent multiply at a time; to libm's sincos, called edge by edge;
and to a separate rescaling pass per layer. The line now keeps every thread
busy, runs sixteen independent rotation chains fused into the multiply-add
(eight lanes a register, with an AVX-512 copy), takes each target's sines and
cosines four at a time from `beam_sincos_many`, and scales each layer by an
exact power of two as it is written. 207 -> 62 ms per order on the cluster node.

Line values move at the rounding level only: against the direct form on the
foundation, 1e-24 of M(Re q) for t >= 0.1 (as before) and 7e-15 at t = 0,
where the old line shared the direct form's divisions. The AVX-512 copy is
bit-identical to the AVX2 copy on the foundation's 2,048 orders.

    c_cases.txt            7 added, 0 renamed or dropped:
                           test_a_long_line_keeps_every_thread_busy,
                           test_line_plans_cover_the_line_within_the_budget
                           (test_mellin_complex.c); test_random_angles_within_two_ulp,
                           test_near_multiples_of_half_pi, test_zero_is_exact,
                           test_bits_do_not_depend_on_the_call_size,
                           test_beyond_the_reduction_range (test_vtrig.c, new)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    pytest_cases.txt       unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

`beam_line_plan` is newly external (internal header only). The gate passed on
everything else before recording, `exact.py` at 411 quantities. The full
suite: 931 passed, 2 skipped; C 345 passed.

# Why the C test inventory moved for a line swept by all threads at once

Re-recorded 2026-09-30, tag `prelinewide`. After `prelinespeed` a line was
still split into many narrow stretches, one thread each, so every stretch
repeated the per-edge work (the layer's weights, each edge's modulus and
fixed rotations), a short line left threads idle, and each length's live
frontier was built serially on a process's first line (11.7 s of a 20.7 s
128-order line on the foundation). Each stretch of each length is now swept
by all the threads together, sharing out a layer's targets in groups with
the same sources, a tile of 256 orders at a time; a line is one stretch
wherever the budget holds it; the frontiers are built in parallel first; one
workspace serves the whole line. Each edge's sixteen-lane rotation pattern
is taken once per layer and a block's seeds are its anchor times that
pattern; the chains are held in named registers (as an indexed array they
lived on the stack); rows are padded by a cache line (a 2,048-order row was
32 KB, and that width ran 30% slower than 1,536); the next layer's rows are
written with non-temporal stores. On the cluster node: 62 -> 33 ms per order at 2,048
orders, 126 -> 65 at 128. The sweep is now bound by memory bandwidth.

Line values move at the rounding level only (seeds taken as anchor times
pattern; the sink summed over fixed chunks of end states, so the same bits
at any thread count). Every build since was checked bit-identical to the
one before it on the foundation's 128- and 2,048-order lines where only the
schedule changed.

    c_cases.txt            1 renamed, 0 added or dropped:
                           test_a_long_line_keeps_every_thread_busy ->
                           test_a_line_is_one_stretch_wherever_it_fits
                           (the plan it checked no longer exists: a stretch
                           now always has every thread)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    pytest_cases.txt       unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

`beam_line_work_new` and `beam_line_work_free` are newly external (internal
header only). The gate passed on everything else before recording, `exact.py`
at 411 quantities. The full suite: 931 passed, 2 skipped; C 345 passed.

# Why the pytest inventory moved for power sums taken only when needed

Re-recorded 2026-10-01, tag `prelazysums`. Profiling the figure steps on
the cluster node found the exact-occupancy engine spending a minute of every process on
ninety real power sums M(1..90) at construction -- the series route's, which
the pairwise, depth-sweep and partition workloads never reach -- and four
more full sweeps on every save and load of its lines to recompute the
model's fingerprint. The ninety are now taken on first use (checks that need
only M(1) take that one order), and the fingerprint once per engine. No
value changes.

    pytest_cases.txt       4 added, 0 renamed or dropped:
                           test_series_power_sums_are_taken_only_when_a_series_needs_them[aa|nt],
                           test_the_fingerprint_is_taken_once[aa|nt]
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 935 passed, 2 skipped.

# Why the moments and the C inventory moved for a new real-order sweep

Re-recorded 2026-10-01, tag `prerealsweep`. Profiling the figure steps found
real power sums M(q) -- the series route's ninety, the planner's grid, the
lines' fingerprints, single orders -- at 40% of the exact work, from a
per-length sweep that took libm's exp once per edge per order: 0.65 s an
order on the foundation. `beam_mellin_terms` and `beam_model_log_mellin_many`
now share one sweep (`jet_sweep_real`): all threads share out each layer's
targets; an edge's factors exp(q w - shift) are taken eight orders at a time
by a vectorised exp (`vm_exp8`, beam/vmath.h, within two ulp, exactly 1 at
0); each order keeps the old fan's own shift -- its largest weight over the
states still carrying its mass -- and an exact power-of-two scale. The ninety
integer orders: 58 s -> 16 s on the cluster node.

`log_mellin` and `log_mellin_many` still agree to the bit (test_mellin_many,
560 values). Against the old sweep ln M moves by at most 3.2e-13 in absolute
terms at q = 90. Checked against enumeration on the order-4 dense fixture
(3.4M strings): ln M(1), M(0.5) and M(2) within 6e-15 -- which also showed that
the model's stored normaliser is 3.6e-12 off there, something the old sweep
hid by repeating finalize's own rounding (test_sparse now allows 1e-11 and
says why).

    numeric.json           6 keys moved, the surprisal moments at every
                           order and prior (they take their length weights
                           from beam_mellin_terms): at most 2.3e-15
                           relative (10 ulp, o3/uneven), 1 to 4 ulp elsewhere
    c_cases.txt            4 added: test_exp_within_two_ulp,
                           test_exp_is_exact_at_zero_and_flushes_below_the_normals,
                           test_exp_bits_do_not_depend_on_the_call_size
                           (test_vtrig.c), test_large_orders_stay_finite_and_in_bounds
                           (test_mellin_many.c)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    pytest_cases.txt       unchanged (likewise)
    threads.json           unchanged (likewise)

Hill numbers, D0, entropy, scores and every other pinned number are
unchanged: they come from other sweeps. The gate passed on everything else
before recording, `exact.py` at 411 quantities. The full suite: 935 passed,
2 skipped; C 349 passed.

# Why the pytest inventory and the callables moved for a C log-gamma ratio

Re-recorded 2026-10-01, tag `preloggamma`. Profiling the figure steps found
the contour kernels' ln Gamma(w) - ln Gamma(w + z) -- a ninety-term polygamma
series in numpy, a full matrix per term -- at a quarter to a half of the
pairwise, depth-sweep and partition steps, most of it in the tail bound,
which evaluates the kernel at 481 points per depth. It is now one C function
(`beam_log_gamma_ratio`, math/lgamma_ratio.c, bound as
`_cbeam.log_gamma_ratio`): Stirling's series for the difference, arranged so
nothing cancels, shifted up below w = 15, on every thread. Against values
taken to 30 significant digits it is within 2.1e-16 of its scale
|z| ln(w + |z|) over the tested grid, where the numpy form was 5.8e-15; the
numpy form stays in the module as the tests' second opinion.

    pytest_cases.txt       3 added: test_log_gamma_ratio.py::
                           test_matches_thirty_digits_everywhere_it_is_used,
                           test_agrees_with_the_numpy_form_it_replaces,
                           test_zero_is_zero
    cbeam_methods.txt      1 added by hand: log_gamma_ratio (previous kept as
                           cbeam_methods.preloggamma.txt)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 938 passed, 2 skipped; C 349 passed.

# Why the pytest inventory moved for a floor-aware line planner

Re-recorded 2026-10-01, tag `prefloorplan`. Two planner changes found by
profiling the figure steps:

- A line's own value at t = 0 is M at its real part, so the bounds read it
  there instead of sweeping that real order again -- a full sweep per line
  per process (most of what remained of real power sums in the steps that
  reuse saved lines).
- The planner chose a line's q to balance its two aliasing tails, blind to
  the rounding floor, which for a small value grows steeply with q: on the
  foundation the discovery curve built three lines at q ~ 0.22 for 81 deep
  values of U whose floor there was 1e-5 to 1e-2 of themselves (99 s, none
  resolved). It now predicts a line's floor before building it -- from the
  kernel's size along the line and the planning grid of M(q) -- takes the
  highest q whose predicted floor clears the target, and builds nothing for
  a value no allowed q could resolve. The discovery curve's U: one line at
  q = 0.08 (70 s) resolving 28, the rest returned within 3.4e-6 instead of
  1e-3; R unchanged to the bit.

    pytest_cases.txt       4 added: test_a_line_carries_its_own_real_power_sum[aa|nt],
                           test_a_value_no_allowed_q_can_resolve_builds_no_line[aa|nt]
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 942 passed, 2 skipped.

# Why the pytest inventory and the callables moved for fused contour sums

Re-recorded 2026-10-01, tag `prefused`. With the log-gamma ratio in C, the
richness and novelty integrals were still a nodes-by-parameters complex
matrix per line -- exp, abs and a matrix product over 77 million values on a
2,000-node line at 38,538 depths, single-threaded -- and the tail bound
another such matrix at 481 points. Both are now one C pass per parameter
(`beam_beta_contour_sums`, `beam_beta_contour_tail`, math/lgamma_ratio.c),
in log space, on every thread; the planner's small magnitude queries take
the C ratio directly. The fused path drops the `extra` phase allowance,
which was for the direct log-gamma difference below w = 200 that the C ratio
never forms. Values agree with the matrix form to 1e-12 and both hold against
enumeration (test_the_fused_contour_sums_agree_with_the_matrix_form).

    pytest_cases.txt       2 added: test_the_fused_contour_sums_agree_with_the_matrix_form[aa|nt]
    cbeam_methods.txt      2 added by hand: beta_contour_sums, beta_contour_tail
                           (previous kept as cbeam_methods.prefused.txt)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 944 passed, 2 skipped; C 349 passed.

# Why the pytest inventory and the callables moved for the cohort private kernel

Re-recorded 2026-10-01, tag `precohort`. `private_at_depth`'s kernel,
-Gamma(z) Gamma(w)/Gamma(w+z) expm1(D) with D the ratio's shift when w drops
by a repertoire's depth, was the last contour kernel built in numpy: D as a
Taylor series in the depth, a polygamma matrix per power, then the nodes-by-
depths matrix and its tail bound. D is now taken in C by Stirling's series
differenced term by term so nothing cancels (`beam_log_gamma_ratio_shift`,
within 2.2e-16 of |D| + d |z| / (w - d) against mpmath), and each line's
three sums are one C pass per depth (`beam_cohort_private_sums`), on every
thread; the tail is |B|'s, scaled. Values agree with the Taylor form to
1e-12 and both hold against enumeration
(test_the_cohort_private_sums_agree_with_the_taylor_form).

    pytest_cases.txt       4 added: test_the_cohort_private_sums_agree_with_the_taylor_form[aa|nt],
                           test_the_shifted_ratio_keeps_its_digits,
                           test_the_shifted_ratio_refuses_a_small_shifted_argument
    cbeam_methods.txt      2 added by hand: cohort_private_sums, log_gamma_ratio_shift
                           (previous kept as cbeam_methods.precohort.txt)
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    c_cases.txt            unchanged (likewise)
    numeric.json           unchanged (likewise)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 948 passed, 2 skipped; C 349 passed.

# Why the C test inventory moved for the grouped spectrum transport

Re-recorded 2026-10-01, tag `prespectrum`. The spectrum DP's per-layer
transport (math/spectrum.c) now runs a GROUP of targets at a time -- the up
to R targets that share every source -- over 512-bin tiles, with a
branch-free vector inner loop, so a source histogram comes from memory about
once instead of once per target; the lengths of one call share their scratch
instead of allocating and freeing tens of gigabytes per length; and the sink
runs on every thread, each owning a slice of the output bins. Every bin is
summed in the order the per-target, per-bin form summed it, so nothing moves:
a new C test keeps that form as a sequential reference and holds every public
route to it bit for bit, and on the foundation the pipeline's 16,384-bin
`histogram_pair` and 8,192-bin per-length spectra reproduce the cached
outputs bit for bit (915 -> 191 s and 282 -> 49 s on the cluster node).

    c_cases.txt            2 added: test_every_route_matches_the_reference_bit_for_bit,
                           test_the_fine_grid_loses_mass_off_its_top
    python_api.txt         unchanged (re-written by the recorder, byte-identical)
    pytest_cases.txt       unchanged (likewise)
    numeric.json           unchanged (likewise; its atoms keys are spectrum outputs)
    threads.json           unchanged (likewise)

The gate passed on everything else before recording, `exact.py` at 411
quantities. The full suite: 948 passed, 2 skipped; C 351 passed.

# Why the API and pytest inventory moved for the read-total-conditioned chain

Re-recorded 2026-10-01, tag `prefixedtotal`. `repertoire_likelihood`'s pieces
are now each conditioned on the repertoire's read total N, so they multiply
to the multinomial `P(counts | N)` itself. Before, they factored the Poisson
field, a world whose read total is free, and the richness piece was `P(n)`
rather than `P(n | N)`. Against 20,000 repertoires drawn at fixed N from the
test suite's enumerable model, the old piece's distribution of n was off by a
total-variation distance of 0.56 at N = 30 (n varies by 1.5 there, the
free-total piece said 4.8). The new one is at the sampling-noise floor
(0.016 at N = 300). The joints with N are new saddlepoints in
`BEAM.likelihood.fixed_total`, each held to exact convolution. The default
spectrum resolution rises from 2048 to 8192 bins, and the richness piece's
binning error is now measured against half the bins and added to its error.
On an Emerson donor, 2048 bins left the expected richness 85 sequences high
and the piece 57 nats off.

    python_api.txt   repertoire_likelihood: bins 2048 -> 8192, new atoms_coarse=None
    pytest_cases.txt 26 added (tests/python/likelihood/test_fixed_total.py,
                     including the exact total-at-the-pattern's-edge cases and
                     test_an_unreliable_split_says_so;
                     test_a_pattern_that_fixes_the_total_is_conditioned_on_exactly,
                     test_the_expected_profile_tightens_with_more_sequences);
                     3 replaced by their fixed-N forms:
                       test_the_pieces_sum_to_the_poisson_field
                         -> test_the_pieces_multiply_to_the_multinomial
                       test_the_profile_piece_matches_exact_convolution
                         -> test_the_profile_piece_is_P_F_given_S_and_N
                       test_the_richness_piece_matches_exact_convolution
                         -> test_the_richness_piece_is_P_n_given_N (test_fixed_total.py)
    c_cases.txt      unchanged (re-written by the recorder, byte-identical)
    numeric.json     unchanged (likewise)
    threads.json     unchanged (likewise)

The gate passed on everything else before recording. The full suite: 969
passed, 2 skipped.

# Why the callables and pytest inventory moved for the bin moments in C

Re-recorded 2026-10-01, tag `preztpc`. Every Newton step of
`counts_given_set_log_pmf` needs, per sequence the repertoire saw, the tilted
probability of each abundance bin and the first two moments of its count.
The numpy form (`_Units.moments`) built a (sequences x counts) matrix per
step and scattered it into bins with `np.add.at`: on a 100,994-sequence
Emerson donor that was 11 of the 12 seconds a donor cost, to produce the
eight numbers per sequence the caller then summed. `math/ztp_moments.c`
walks each sequence's counts once instead, accumulating straight into its
bins and returning only the sums over sequences, parallel over sequences and
reduced in fixed chunks so the answer does not depend on the thread count.
The same donor now takes 0.3 s, at the full 101-read top bin which the numpy
form could not afford (2.2 s even with the bins cut to 11).

Two faults the comparison against the numpy form caught, both of which would
have been silent wrong answers rather than failures:
  * the series mu^r / r! peaks at r = mu, so starting at r = 1 starts up to a
    thousand orders of magnitude below the peak; at mu = 1058 the first term
    is exp(-1041), which underflows to zero and lost the whole sequence. The
    walk now starts twelve standard deviations below the peak.
  * the normaliser runs over the ALLOWED bins only, so a profile with no
    large-count bin leaves a big clone's mass entirely outside the window.
    It is centred on the largest term an allowed bin can reach.

    cbeam_methods.txt  2 added by hand: ztp_bin_reduce, ztp_bin_expect
                       (previous kept as cbeam_methods.preztpc.txt)
    pytest_cases.txt   17 added (tests/python/likelihood/test_ztp_moments.py)
    python_api.txt     unchanged (re-written by the recorder, byte-identical)
    c_cases.txt        unchanged (likewise)
    numeric.json       unchanged (likewise)
    threads.json       unchanged (likewise)

The gate passed on everything else before recording. The full suite: 990
passed, 2 skipped; C 351 passed.

# Why the clone-size spectrum and automatic bins moved the baselines

Re-recorded 2026-10-01, tag `preautobins`. The chain's `profile` piece bins
abundances so that a saddlepoint has few enough coordinates, and those fixed
bins were the fault, not the solver: "over 100 reads" is reached only by
clones the model gives essentially no chance of, so its count has no variance
under any tilt, the Hessian is singular and the Newton oscillates between step
limits until it gives up. That returned nothing for 79 of 846 donors of one
cohort (9.3%) and left others with a split whose own reported error was 1.3e7
nats.

Two changes, which replace the exact-conditioning kernel an earlier commit
would have needed:
  * `abundance_spectrum` reports the clone-size spectrum with NO bins and no
    approximation. Given the set seen, each count is an independent
    zero-truncated Poisson, so E[F_k] = sum_s P(count_s = k) and
    Var[F_k] = sum_s p_sk (1 - p_sk) are plain sums over sequences
    (`beam_ztp_count_spectrum`, math/ztp_moments.c): clone sizes 1 to 3,874
    over 100,994 sequences in 0.02 s. This is the quantity to compare between
    repertoires; only the profile PROBABILITY ever needed bins, because the
    joint P(F = f) unbinned is a permanent, #P-hard with distinct rates.
  * `profile_edges="auto"` is the new default: counts are merged upward until
    the model expects at least five sequences in each bin, so no coordinate
    is degenerate by construction. It rescued every repertoire fixed bins
    could not split and cut the reported error fiftyfold on those they could
    (6.6 -> 0.11 nats).

    cbeam_methods.txt  1 added by hand: ztp_count_spectrum
                       (previous kept as cbeam_methods.preautobins.txt)
    python_api.txt     repertoire_likelihood: profile_edges default is now
                       "auto"; abundance_spectrum, auto_profile_edges and
                       AbundanceSpectrum added, and exported from the package
                       top level beside repertoire_likelihood (26 lines)
    pytest_cases.txt   14 added (test_abundance_spectrum.py, including the
                       guard below, and the automatic-bin rescues); 2 reworded
                       to say which binning they test

A standardised departure also had to be withheld where it means nothing. The
spectrum's z divides by a standard deviation, and at a clone size the model
all but forbids that is 1e-65: seeing a single clone was reported as a
departure of 1e136. Such a count is Poisson-like, not Gaussian, so z is now
`nan` below ten expected sequences and the size is read off `observed`
against `expected` instead.
    c_cases.txt        unchanged (re-written by the recorder, byte-identical)
    numeric.json       unchanged (likewise)
    threads.json       unchanged (likewise)

The gate passed on everything else before recording. The full suite: 1018
passed, 2 skipped; C 351 passed.

## 2026-10-05: fingerprint search and pending power-product inventories

Added the fingerprint C entry points, Python binding, and new test cases to
the surface inventories. The contract run also found additive power-product,
Bhattacharyya and Hellinger APIs/tests already present in the working tree but
not yet recorded. These inventories were reconciled with a check that no
existing declaration, signature or test was removed. The related Python
regression tests and all 28 native mixture tests passed.

No numerical baselines were rewritten. The 78 numerical keys, saved-model
bytes, thread independence and 411 independent enumeration checks passed
before reconciling the inventories; the surface checks then passed separately.
The fingerprint pilot's validation logs and exact additions are kept with the
pilot's working files, outside the repository.

# Why the pytest inventory moved for the swept power sums

Re-recorded 2026-10-07, tag `presweptsums`. ExactOccupancy now sweeps the
real power sums it always needs -- D0, the fingerprint and the planning grid --
in one batch at construction, routes every later real order through the same
batcher, and saves what it swept in the lines file so a later process sweeps
none of it again. Every value is unchanged to the bit: an order's power sum
depends on the model and q alone.

    pytest_cases.txt   6 added (3 tests x aa/nt in test_exact_occupancy.py):
                       the first power sums are one sweep, sums saved with
                       the lines are not swept again and give the same bits,
                       and a lines file without them still loads. Two tests
                       that counted sweeps by their size (one of 90, one of
                       4) now count each order once, since the batches are
                       no longer those sizes; names unchanged.
    python_api.txt     unchanged (re-written by the recorder, byte-identical)
    c_cases.txt        unchanged (likewise)
    numeric.json       unchanged (likewise)
    threads.json       unchanged (likewise)

The gate passed on everything else before recording. The full suite: 1009
passed, 2 skipped.

# Additions for the local-window distance API

Recorded 2026-10-13, tag `prelocaldistance`. Previous inventories are retained
under that tag. This is an additive API change; no existing entry point or
test was removed or renamed.

- `_cbeam` gains `local_distance`.
- The C symbol inventories gain `beam_local_distance` and
  `beam_local_distance_free`, declared in `include/beam/distance.h`.
- The Python test inventory gains 37 cases in `test_distance.py`.
- The C test inventory gains six cases in `test_distance.c`.

The public Python API is `BEAM.analytics.distance`, following the existing
analytics submodule convention; the top-level `BEAM` API is unchanged. The
new tests compare every local marginal and contribution with independently
enumerated small sequence laws, check bounded ranking and exact remainder
accounting, and test overlap grouping and separate consensus probabilities.
The six native cases also pass with undefined-behavior instrumentation.

Only these five inventories were updated. Numerical references, thread
references and saved-model byte references were not rewritten. The optional
`verification/distance_manuscript.py` script checks locally available frozen
Figure 5 models and attribution tables without changing manuscript assets.

# Additions for published models and the package version

Recorded 2026-10-16, tag `prepretrained`, with `check.py --record`; the
previous `python_api.txt` and `pytest_cases.txt` are kept under that tag. Every
other check passed before recording, `exact` included, and the three other
files the recorder writes (`c_cases.txt`, `numeric.json`, `threads.json`) came
out byte-identical, so no copies of them were kept.

- The Python API gains `load_pretrained`, `pretrained_models`,
  `pretrained_path` and `PretrainedModel` (`BEAM.pretrained`), and
  `__version__` moves from `0.1.0` to `1.0.0.dev0`, now the single source of
  the package version.
- The Python test inventory gains the ten cases in
  `tests/python/pretrained/test_pretrained.py`.

No C symbol, C test, numerical reference, thread reference or saved-model byte
reference changed.

# The API audit and the 0.9.0 version (2026-10-19)

Recorded with `--record preapiaudit`; the previous files are kept as
`python_api.preapiaudit.txt` and `pytest_cases.preapiaudit.txt`. Numbers,
thread results, C cases and saved-model bytes did not move, and `exact`
passed (411 quantities against enumeration), so those files are unchanged.

`python_api.txt`, all intended:

1. `__version__`: `1.0.0.dev0` -> `0.9.0`, the first public release.
2. `__all__` and two classes added: `LikelihoodPieceError` and
   `SaddlepointDidNotConverge` ("Raise BEAM errors from the likelihood
   pieces and record their bins", 2ca9f7b).
3. `BeamModel.hill_number(self, alpha)` -> `hill_number(self, q)`, the
   order named as in `Mixture.hill_number` ("Tidy the model's public
   surface", d060134). No caller passed it by keyword.

`pytest_cases.txt`: 38 cases added and 0 removed. Besides the tests
of the fixes above, they record cases added since the last recording and never
written in: the richness standard deviation and variance, `max_length="data"`,
`explain`'s combined factor, the Windows cache and lock, and the UTF-8
registry.

# The 1.0.0 development cycle (2026-10-19)

After the 0.9.0 release, `--record prenextcycle`: one line, `__version__`
`0.9.0` -> `1.0.0.dev0`. Every other file, and `exact`, unchanged.

# The long-sequence work: max_length past 255 (2026-11-10)

Nucleotide models now take `max_length` up to 512 (amino-acid models stay at
255). Nothing was recorded with `--record`; the inventory files were kept in
step by hand as each change landed, and `python_api.txt` was edited by hand
once, at the end. `check.py --record` rewrites every baseline, and on a
Python 3.14 interpreter it would write the 3.14-only rendering of the builtin
exception members into the API list.

**Every recorded number is unchanged.** The numeric references, the thread
references, the saved-model byte references and the 78 pinned quantities did not
move, and `exact.py` gives identical output on `main` and on this branch for its
411 existing quantities (run from a second worktree built separately; the two
builds were checked by hash). Goal 2 is therefore true of the numeric contract
and false of the inventories, which move by design.

`exact.py` gained a nucleotide case at `max_length=300` (5 quantities, 416 in
all). The support at that length is 5**300 sequences and cannot be enumerated,
so it checks what can be summed: the length prior over all 300 lengths, and at
lengths 3 and 4, which can be enumerated, that the within-length conditional
sums to one and that the joint over the length equals the prior mass.

`c_cases.txt`: 15 cases added, 1 removed (390 lines). Added: the length
constants, the per-alphabet validation cap, the row-count and budget
distinctions, the over-length scoring and query behaviour and the format 9 / 10
read and write cases. Removed: `test_the_widest_table_still_fits_a_uint32_row_index`,
which pinned a headroom this change deliberately spends. An interim replacement,
`test_the_ceiling_fits_a_uint32_row_index_at_the_default_order`, pinned the
ceiling only at each default order; it was added and deleted within this work
and never reached a recorded inventory, because the sweep over the 11 legal
(alphabet, order) pairs supersedes it. Both deletions were made in earlier
commits, not by the commit that records this section.

`pytest_cases.txt`: 22 cases added, 3 removed (1216 lines). Added: the long
model build, copy, round-trip and thread-independence cases, the
format 9 / 10 compatibility cases, and the performance-warning cases. Removed:
`test_max_length_two_is_the_smallest_model` (replaced by
`test_a_length_one_model_builds` and
`test_a_two_residue_model_exercises_both_position_kinds`),
`test_max_length_from_the_data_stops_at_the_formats_ceiling` (renamed
`..._at_its_alphabets_ceiling`) and the `max_length` row of
`test_out_of_range_configuration_is_refused` (the ceiling is now per alphabet).

`python_api.txt`: `BeamPerformanceWarning` is added to `__all__` with one class
block (26 lines, 1350 -> 1376). The block is a copy of the recorded
`BeamValueError` block in its recorded spelling, because the two classes render
identically. The new `alphabet_info` key, `max_max_length`, is a key of a
returned dict and is not part of the recorded API surface.

**The API check still fails on this machine, on purpose.** The ten-line block
that `check.py` reports for builtin exception members is a rendering
difference between Python 3.14 (real signatures, `object.__replace__`) and the
interpreter that made the recording (`(?)`). It is unrelated to this work and
is a known gate defect. Do not re-record it from 3.14: that would turn a visible
environment difference into a silent break on 3.11 and 3.12. Compare by member
name, or re-record under `/usr/bin/python3.12`.

## 2026-11-11: three tests added by the shared engineering package

`pytest_cases.txt`: 3 cases added, 0 removed (1216 -> 1219 lines). The
previous file is kept as `pytest_cases.engineering.txt`, and
`diff pytest_cases.engineering.txt pytest_cases.txt` is exactly the three
added lines:

    tests/_engineering/test_imports_are_explicit.py::test_no_fixture_path_depends_on_nesting_depth
    tests/_engineering/test_imports_are_explicit.py::test_no_test_imports_a_bare_helper_module
    tests/_engineering/test_imports_are_explicit.py::test_the_fixture_directory_is_the_one_holding_the_irreplaceable_files

They are the suite's own import-hygiene tests: no test imports a bare helper
module, no fixture path is reached by counting directories up from the file
doing the counting, and the fixture directory is the one holding the two
irreplaceable `.beam` files.

**What this re-record does NOT absorb, and the reason it can say so.** The
same commit moved three helper modules out of the suite -- `_helpers.py` to
`tests/_engineering/corpora.py`, `_tiny.py` to `tests/oracles/mixture.py`,
`_brute.py` to `tests/oracles/likelihood.py` -- rewrote 43 import statements
across 42 files, and put pytest under `--import-mode=importlib`, where a
helper module's directory is no longer added to `sys.path` behind the
caller's back. Not one of the 1,216 recorded ids moved: the comparison above
is additions only, with nothing missing. That is the first restructure this
gate could have reported honestly either way -- the inventory has compared
WHOLE ids, path included, as a multiset since this branch's Phase 0, where
before it compared a set of bare names and a file move was invisible to it.

The ids keep their `tests/` prefix although the configuration file moved to
`tests/pytest.ini` in the previous commit, which makes pytest's rootdir
`tests/` and would otherwise have renumbered every id at once. The gate pins
its rootdir explicitly for that reason (`check_lib.python_collect_argv`).

Nothing else was recorded: `--only pytest_cases` wrote one file. The numeric
baselines, the C inventory and the saved-model bytes were unchanged by this
work and are byte-identical, and `python_api.txt` must not be recorded on
this machine at all -- see the note at the end of the previous section, which
still applies.

## 2026-11-11: five tests added by the oracle layer

`pytest_cases.txt`: 5 cases added, 0 removed (1219 -> 1224 lines). The previous
file is kept as `pytest_cases.oracles.txt`, and the diff between them is
exactly the five added lines, all in
`tests/oracles/test_oracles_are_independent.py`: no oracle imports the shared
engineering, no oracle imports another oracle, the reference model imports
only the standard library and numpy, the C prior reference calls one library
function and derives the rest itself, and the C harness header no longer
carries an oracle inside it.

The same commit moved `tests/reference/beam_model.py` to `tests/oracles/` and
extracted 129 lines of independent arithmetic -- the hierarchical prior
restated from its rule -- out of `tests/native/test_utils.h`, which every one
of the 35 C suites includes, into `tests/harness/oracles/prior_reference.h`.
No test id moved: the comparison above is additions only, with nothing
missing, and the C inventory is unchanged at 390.

Nothing else was recorded. The numeric baselines, `c_cases.txt` and the
saved-model bytes are byte-identical, and `python_api.txt` must not be
recorded on this machine -- see the note two sections above, which still
applies.

## 2026-11-11: the suites moved to tests/suites/

`pytest_cases.txt`: 1,216 ids changed path, 0 added, 0 removed (1,224 lines
before and after). `tests/python/` is now `tests/suites/`, so that the
directory says what it holds and stands beside the other layers -- `harness`,
`_engineering`, `oracles`, `fixtures`. Not one test name changed, and no test
body changed with the move.

This is the re-record this whole branch was built to make safe, and it is the
one that would have been impossible to audit before it. The gate compared test
inventories as a SET of BARE NAMES: a reorganisation that moves every id at
once produced no difference at all there, so re-recording it was
indistinguishable from re-recording a suite with a test deleted. Phase 0 of
this branch changed the comparison to whole ids, path included, as a multiset.
The run that recorded this file therefore reported 1,216 `missing` and 1,216
`added` -- the move, stated in full, before anything was written.

`MOVES.txt` is the mapping, one `old_id -> new_id` per line, with the old side
preserved as `pytest_cases.presuites.txt`. It is checked rather than trusted:
`verification/tests/test_moves_are_a_bijection.py` holds it to being total on
the recorded old inventory, injective, and onto ids the suite actually
collects today. An id with no line maps to itself; eight ids are in that
position, all in `_engineering/` and `oracles/`, which were already where they
belong.

Injectivity is the assertion that matters most here. Two tests collapsing into
one is a drop that a COUNT cannot see -- the count after would be right -- and
a set of bare names could not see it either. That is the shape of the failure
this work exists to prevent, and it is now a test that runs on every gate.

Nothing else was recorded. `c_cases.txt` is unchanged at 390, the numeric
baselines and the saved-model bytes are byte-identical, and `python_api.txt`
must not be recorded on this machine.

## math_values.json — a new baseline, nothing re-recorded

`--only math_values` wrote `math_values.json` for the first time. No existing
baseline was touched: `python_api.txt` is byte-identical, `c_cases.txt` is
unchanged at 390, and the numeric baselines and saved-model bytes compare
equal on the same run that recorded this one.

58 quantities, every public math method of `BeamModel` against two models
built from the corpus already in `corpus.json`, at orders 2 and 3. Floats are
`float.hex()`, the spelling the numeric block uses; arrays are a SHA-256 over
their raw bytes, because a 1,024-bin spectrum listed in full would be most of
the file. Nothing raised.

Why it exists: `numeric.json` pins four math quantities -- entropy, Hill,
moments, range. The other twenty-two were covered only by tests asserting a
property, and a property holds either side of a change that moves the number.
Moving code between modules can move a number.

Why orders 2 and 3 rather than 2 and 4: order 4 over the 20-residue alphabet
is 160,000 contexts and costs 212 s to capture, against 0.9 s for order 2 and
11.3 s for order 3. The third order already reaches the backoff path the
second never does, so the fourth pins nothing extra for 20x the gate time.

The capture pins the thread count at 4 and restores the previous setting
afterwards. That is a measurement decision, not a preference: on a machine
whose load exceeds its core count, one `spectrum_pair` took 1.5 s at 16
threads and 0.00 s at 8, five times each. Values do not depend on it --
`set_threads` documents bit-for-bit agreement across thread counts, and
`test_capture_is_thread_invariant` checks that rather than trusting it.

The baseline was watched failing before it was trusted: nudging `entropy` by
one `nextafter` moved 8 of the 58 keys -- `entropy`, `entropy:base2`, and the
downstream `diversity_profile` and `hill_profile`, in both models -- and the
gate reported `FAIL math values (8/58 keys differ)`.

## pytest_cases.json — eight ids added by the math extraction, none removed

`--only pytest_cases` re-recorded the inventory at 1,232 ids, up from 1,224.
No other baseline was written: `python_api.txt` must not be recorded on this
machine, and every recorded NUMBER compared equal on the same run — `numeric`
at 78 keys, `math values` at 58, the saved-model bytes, thread independence,
and 416 quantities against enumeration.

The eight, all added, none moved and none removed:

```
tests/suites/analytics/test_spectrum.py::test_spectrum_rejects_a_length_above_max_length
tests/suites/analytics/test_spectrum.py::test_spectrum_rejects_an_unknown_measure
tests/suites/analytics/test_spectrum.py::test_spectrum_rejects_bins_below_two
tests/suites/math/test_hill_profile.py::test_entropy_base_is_keyword_only
tests/suites/math/test_hill_profile.py::test_entropy_rejects_a_degenerate_base
tests/suites/math/test_mellin.py::test_log_mellin_many_rejects_a_string
tests/suites/math/test_mellin.py::test_log_mellin_many_rejects_a_two_dimensional_argument
tests/suites/math/test_mellin.py::test_log_mellin_many_rejects_non_finite_orders
```

They are the Review Focus guards of the math extraction: the argument
validation that moved out of the `BeamModel` class body with the functions
that use it. Each one passes before the extraction as well as after, which is
what they are for — they pin behaviour the move had to preserve rather than
describe behaviour it introduced.

The delta was checked as a MULTISET before recording, not as a count and not
as a set of bare names: 8 added, 0 removed, no duplicate ids. A count cannot
see two tests collapsing into one, and bare names cannot see a test moving
between files. `removed: 0` is the line that matters here — re-recording an
inventory is the one operation in this repository that can silently absorb a
dropped test, which is why it is never recorded together with anything else.

# Why the C test inventory was re-recorded for the thread-count policy

Re-recorded 2026-11-12, for the policy's own test suite. The previous file is
kept beside it as `c_cases.preplan.txt`.

    c_cases   390 -> 403   (+13, nothing removed)

Thirteen tests added, none replacing anything, all in one new suite
(`tests/native/test_plan.c`) for one new function, `beam_plan_threads`:

  - test_auto_plans_half_the_available_cores
  - test_a_saturated_machine_plans_one_thread
  - test_the_plan_never_drops_below_one
  - test_more_free_cores_never_plans_fewer_threads
  - test_an_explicit_cap_is_honoured_exactly
  - test_an_omp_env_setting_is_not_overridden
  - test_the_memory_cap_is_never_exceeded
  - test_an_explicit_cap_does_not_override_the_memory_cap
  - test_no_more_threads_than_work_items
  - test_the_same_input_always_plans_the_same_count
  - test_degenerate_input_is_defined
  - test_availability_above_the_core_count_is_clamped
  - test_a_null_input_plans_one_thread

The change was not taken on trust. The two files were compared as MULTISETS
rather than diffed, because a plain diff cannot see two tests collapsing into
one name and `comm` refuses these files as unsorted:

    old 390, new 403, added 13, removed 0

`removed 0` is the line that matters. A wholesale re-record is how a dropped
test disappears quietly, so the additions are enumerated above and the count
of removals is asserted, not assumed.

**No recorded NUMBER moved.** On a freshly built extension -- the first run
of the gate reported `FAIL extension freshness` and so had tested the
previous binary, which is why it was rebuilt and the gate re-run -- `numeric`
(78 keys), `math values` (58, bit-identical), `saved-model bytes`,
`thread independence` and `exact against enumeration` (416 quantities) all
report OK. Nothing calls `beam_plan_threads` yet: the function is compiled
and tested but consulted by nothing, so it cannot move a number, and the
gate confirms it did not.

Two notes the gate prints that are NOT from this change, recorded here so the
next reader does not attribute them to it:

  - `17 internal symbol(s) newly external`. Only `beam_plan_threads` is new
    here. The other sixteen (`beam_line_plan`, `beam_log_gamma_ratio`,
    `beam_ztp_count_spectrum` and so on) are absent from
    `c_symbols.txt` as well, so they are pre-existing drift from earlier
    merged work. Newly external internal symbols are noted and not failed,
    by design, so none of them blocks.
  - `1 internal symbol(s) no longer exported: beam_positional_banded_bytes`.
    Also pre-existing.

The `Python public API` FAIL is the known Python 3.14 rendering difference
(`__init_subclass__`, `__subclasshook__`, `__replace__`) and is judged by
diff against a same-interpreter capture, never by the gate's exit code.
`python_api.txt` must never be recorded on this machine: 3.14 would write
signatures that do not exist on the 3.11 that CI checks against.

# Why the C test inventory was re-recorded for the plan scope

Re-recorded 2026-11-12, for the tests covering the plan in force. The previous
file is kept beside it as `c_cases.preplanscope.txt`.

    c_cases   403 -> 410   (+7, nothing removed)

Seven tests added to the existing `tests/native/test_plan.c`, none replacing
anything:

  - test_beam_threads_is_stable_inside_a_plan_scope
  - test_leaving_a_plan_scope_restores_the_previous_value
  - test_plan_scopes_nest
  - test_with_no_plan_active_nothing_changes
  - test_effective_threads_reports_the_cap_not_the_plan
  - test_budget_concurrency_follows_the_active_plan
  - test_a_plan_does_not_reach_another_thread

Compared as multisets, as before: old 403, new 410, added 7, **removed 0**.

**No recorded NUMBER moved**, on a freshly built extension: `numeric` (78
keys), `math values` (58, bit-identical), `saved-model bytes`,
`thread independence` and `exact against enumeration` (416 quantities) all
report OK. That is the point of the change and not a happy accident. Nothing
calls `beam_plan_enter` yet, so no plan is ever in force during the gate, and
`beam_threads()` falls through to exactly the value it returned before.

Three of the newly external internal symbols are from this work --
`beam_plan_enter`, `beam_plan_leave`, `beam_plan_threads`. The other sixteen
in that note, and the one no longer exported, are pre-existing drift from
earlier merged work; see the previous section.

The `Python public API` FAIL remains the known Python 3.14 rendering
difference, judged by diff rather than by exit code. `python_api.txt` must
never be recorded on this machine.

# Why the C test inventory was re-recorded for the free-core estimate

Re-recorded 2026-11-12, for the availability signal and a corrected policy
rule. The previous file is kept beside it as `c_cases.preavail.txt`.

    c_cases   410 -> 422   (+13, -1)

**This is the first of these sections with a REMOVAL, so it is the one to read
carefully.** The removed line is a rename, not a dropped test:

    - test_auto_plans_half_the_available_cores
    + test_auto_plans_the_free_cores_up_to_the_scaling_ceiling

The policy's rule changed from `available / 2` to `min(available, 8)`, so the
test's name no longer described what it asserts. The assertions were rewritten
with it; this is not the same test under a new name, and it is not a test that
stopped running. The count of cases in `test_plan` went from 20 to 22: the
rename is net zero, plus `test_beyond_the_ceiling_more_free_cores_buy_nothing`
and the rule test itself.

Why the rule changed, since a baseline move should name its cause: the first
rule halved availability, having been fitted against free cores counted as
`cores - competitors`. That ignores the two or three other runnable entities
any real machine has, so it halved a number already contention-aware --
conservative twice, and 33% and 69% off the measured optimum at the two
busiest points. `min(available, 8)` is exact at two of four points and worst
by 8%.

The other eleven additions are one new suite, `tests/native/test_avail.c`, for
the free-core estimate:

  - test_the_runnable_count_is_read_from_the_fourth_field
  - test_an_unreadable_loadavg_is_reported_as_unknown
  - test_the_cgroup_quota_is_read_as_whole_cores
  - test_no_cgroup_limit_is_reported_as_unknown
  - test_an_unreadable_cpu_max_is_reported_as_unknown
  - test_free_cores_is_what_is_allowed_minus_what_is_running
  - test_unknown_contention_falls_back_to_the_headroom_rule
  - test_free_cores_is_never_below_one_or_above_what_is_allowed
  - test_more_competitors_never_frees_more_cores
  - test_the_machine_reports_a_usable_estimate
  - test_the_estimate_does_not_exceed_the_cores_present

Compared as multisets: old 410, new 422, added 13, removed 1, and the one
removal is accounted for above. Nothing else left the inventory.

**No recorded NUMBER moved**, on a freshly built extension: `numeric` (78
keys), `math values` (58, bit-identical), `saved-model bytes`,
`thread independence` and `exact against enumeration` (416 quantities) all
report OK. Still nothing calls `beam_plan_enter`, so no plan is ever in force
during the gate and the estimate is never consulted.

The `Python public API` FAIL remains the known 3.14 rendering difference.

# Why the C test inventory was re-recorded for the plan wiring

Re-recorded 2026-11-12, for the availability pin and the per-call gathering.
The previous file is kept beside it as `c_cases.prewiring.txt`.

    c_cases   422 -> 430   (+8, nothing removed)

Three in `test_avail.c`, for pinning the estimate through
`BEAM_AVAILABLE_CORES`:

  - test_a_pinned_estimate_overrides_the_measurement
  - test_a_nonsense_pin_is_ignored_rather_than_obeyed
  - test_a_pin_above_the_cores_present_is_clamped

Five in `test_plan.c`, for `beam_plan_enter_default` -- the once-per-call read:

  - test_the_default_scope_plans_from_the_pinned_availability
  - test_the_default_scope_stops_at_the_ceiling
  - test_the_default_scope_honours_an_explicit_cap
  - test_the_default_scope_stands_aside_for_omp_num_threads
  - test_leaving_a_default_scope_restores_the_previous_count

Compared as multisets: old 422, new 430, added 8, removed 0.

**This is the commit where behaviour changes**, so the numbers matter more here
than in the three before it. Twenty-nine analytics bindings now resolve a
thread count per call, from the machine, and every recorded number is
nonetheless byte-identical on a freshly built extension: `numeric` (78 keys),
`math values` (58, bit-identical), `saved-model bytes`, `thread independence`
and `exact against enumeration` (416 quantities). That is not luck. It is the
thread-independence guarantee -- every reduction either order-independent or
summed in a fixed index order -- doing the job it was built for, and this is
the first change that actually leaned on it.

The full Python suite was also run, not only the gate: **1230 passed, 2
skipped**. The gate pins recorded quantities; the Python suite is what covers
the analytics surface broadly, and a wiring change to 29 call sites deserves
both.

A new gate check arrives with this commit, `thread plan wiring`. It reads
source rather than timing anything: no bare `Py_BEGIN_ALLOW_THREADS` may
remain in the planned binding files, and no `return` or `goto` may appear
inside a planned region, because the macro's exception-safety rests on there
being no such path. A static answer cannot be passed by a lucky machine and it
fails on the next region added without the macro.

The `Python public API` FAIL remains the known 3.14 rendering difference. Note
for whoever records it on 3.11: nothing in this commit adds Python API. The
`parallel_plan` probe, which does, is deliberately held back -- it would also
need `cbeam_methods.txt` edited by hand, since that baseline has no `--record`
path at all.

# Why three baselines moved for the parallel-plan probe

2026-11-12. `BEAM.parallel_plan()` and `BEAM.available_cores()` let a caller
ask how many threads the next call will use and why. Three baselines move, and
they move by three different mechanisms, which is the reason this section is
longer than the addition deserves.

## `pytest_cases` -- recorded normally

    pytest_cases   +5, nothing removed

Five tests in the existing `tests/suites/model/test_runtime.py`:

  - test_the_plan_reports_every_input_it_used
  - test_an_explicit_cap_is_what_the_plan_reports
  - test_the_plan_is_capped_by_the_scaling_ceiling
  - test_a_pinned_availability_is_visible_in_the_plan
  - test_available_cores_never_exceeds_the_cores_present

Previous file kept as `pytest_cases.preprobe.txt`; compared as multisets.

## `cbeam_methods` -- edited BY HAND, because it has no recorder

    cbeam_methods   99 -> 101   (+available_cores, +parallel_plan)

`cbeam_methods.txt` is not in `check_lib.RECORDABLE`, so `--record` cannot
write it and there is no mechanism to regenerate it. It was therefore edited
by hand, and then checked two ways rather than trusted: the two names are the
only difference from `cbeam_methods.preprobe.txt` as multisets, and the
recorded list is identical to `dir(BEAM._cbeam)` as the module now exposes it.

A hand-edited baseline is the weakest kind in this directory, so the check
that it matches the live module is the one that makes it safe. If this file
needs editing again, do that comparison.

## `python_api` -- CANNOT be recorded on this machine

Two lines are expected to appear, and they are the entire intended change:

    __all__ gains 'available_cores' and 'parallel_plan'
    runtime: def parallel_plan() and def available_cores()

`python_api.txt` can only be recorded by the interpreter CI checks against,
and the only interpreter here that can import BEAM is Python 3.14, which
renders inherited dunders differently from 3.11 and would write signatures
that do not exist there. So it stays stale until someone records it on 3.11.

**Whoever does that: the diff should contain the two additions above and
nothing else beyond the known 3.14 rendering noise** (`__init_subclass__`,
`__subclasshook__`, `__replace__`). Anything else in it is a real change that
nobody intended.

Done on 2026-11-13, and the constraint in this section's title is retired
rather than satisfied: the rendering noise is gone from the file, so the
baseline no longer depends on which interpreter writes it. See the last
section of this document.

## The layout-count fix: `c_cases` 430 -> 437, `pytest_cases` 1237 -> 1238

Inventory only. Not one recorded NUMBER moved, and the numeric baselines were
re-run against the new build to prove it rather than assumed to be safe
because only inventories were recorded.

Eight test cases were added, all of them about one defect: a memory LAYOUT
derived from the thread plan followed the machine's load, so two identical
calls could quote different scratch figures and, at a low enough budget, be
refused inconsistently. CI found it; this machine is too wide and too idle to
have shown it.

`c_cases` 430 -> 437, every one new, none removed:

    test_the_layout_count_ignores_how_busy_the_machine_is
    test_the_layout_count_never_undercuts_the_plan
    test_an_explicit_cap_sizes_memory_for_itself
    test_an_omp_env_setting_sizes_memory_for_itself
    test_an_unknown_core_count_still_covers_the_plan
    test_the_layout_count_holds_still_as_the_machine_fills
    test_the_layout_count_covers_the_team_with_no_plan_active

`pytest_cases` 1237 -> 1238, one new, none removed:

    tests/suites/analytics/test_memory_budget.py::test_a_refusal_does_not_move_with_the_machines_load

Snapshots before recording are `c_cases.prelayout.txt` and
`pytest_cases.prelayout.txt`. Both diffs are additions only; compare against
those two files if any line above looks wrong.

`test_the_default_scope_stops_at_the_ceiling` was CHANGED, not added, so it
does not appear above: it asserted the literal 8 and so passed here and failed
on a four-core runner. It now asserts against `beam_cores_present()` and
`beam_plan_max_width()`, the two limits the rule is made of.


## 2026-11-13: `python_api` 1376 -> 381, and why it stopped depending on the interpreter

Recorded on Python 3.11.17, as the section above asks. The previous file is
`python_api.prefilter.txt`.

Three lines were added, and they are the entire intended change:

    __all__ gains 'available_cores' and 'parallel_plan'
    def available_cores() -> 'int'
    def parallel_plan() -> 'dict'

998 lines were removed and not one of them was BEAM's. `_api_snapshot` fed
`dir()` straight into the file, so every member CPython supplies was recorded
as though this library had declared it: 821 inherited from `object`, 151 from
`BaseException`, the rest `__new__` off the exception classes. 26 distinct
member names, repeated across 46 public classes, 22 of them exceptions.

Their RENDERING tracks the interpreter, not this source, which is what made
the file unrecordable here. 3.11 cannot introspect `__init_subclass__` and
writes `(?)` where 3.14 writes `(type, /)`; `@dataclass` grows a `__replace__`
on 3.13 and later. So the baseline was only ever correct on the interpreter
that wrote it, and on any other it reported 372 differences, none of them a
change to BEAM -- which is how a gate teaches the person reading it to skip
the gate.

`check.py` now records what BEAM's own source declares. `_beam_declares` asks
which class in the MRO actually defines a member and keeps it only if that
class is BEAM's. `_SYNTHESISED` covers the one member `@dataclass` writes INTO
a BEAM class, where the MRO test reads it as ours: `__replace__`, 3.13+.

The fix was verified BEFORE the baseline was touched. The same snapshot run
under 3.11.17 and under 3.14.4 -- two interpreters, the 3.11 one importing a
separately installed copy rather than this tree -- produced byte-identical
output:

    sha256 f6ae0268e626f2c1c61d85f5be1d6218b7d1c38014e3e8cba9751ed5817cd8d7

Before the change those two disagreed on 372 lines. The three real additions
were also confirmed against the OLD baseline first, by applying the new filter
to both: the pre-change file, written by an older interpreter, and a fresh
3.14 snapshot differ by exactly those three lines and nothing else.

What this costs, stated plainly: the gate no longer notices if a BEAM class
stops inheriting from `BaseException`, or if `object`'s surface shifts beneath
it. Neither was ever BEAM's decision to make, and the check could not report
them without also reporting the noise that made it unreadable. Nothing
non-dunder was removed -- checked line by line against the preserved file, not
assumed.

The whole gate was also run under 3.11, which nothing had done before. Every
other check passes there unchanged, `math values` (58 quantities, bit-identical)
and `exact against enumeration` (416 quantities) included. `python_api` was the
only version-fragile baseline in this directory.
## 2026-11-13: `c_symbols` 232 -> 261, closing the drift the last two sections declined

Two baselines moved. Neither absorbs a change to any computed quantity.

### `c_cases` 437 -> 439 (+2, nothing removed)

Previous file kept as `c_cases.prerealplan.txt`. Both additions are in the
existing `tests/native/test_mellin_many.c`, and nothing was renamed:

  - test_real_plans_cover_the_orders_within_the_budget
  - test_no_threads_plans_as_one_thread

`beam_real_plan` had no test. Its complex sibling `beam_line_plan` has had one
since the Mellin work -- the sweep in `test_mellin_complex.c` -- and the real
planner, which is the path every Hill number and every spectrum takes, was
covered only through the values the plans it returns happen to produce. That
is not coverage of a planner: a plan wrong in the same direction at every
length still yields self-consistent numbers, because each sweep is checked
against itself. What a bad plan spends is the budget, and the overrun lands on
a machine with less memory than the one that produced the numbers.

The first test sweeps 11 order counts x 4 thread counts x 5 budgets and holds
each plan to: no orders means no sweep; a budget under one vector refuses;
the stretches cover the line; the last stretch is not empty; a split line is
cut on whole vectors; and the padded width fits the budget it was given.

The second exists because the first could not see the planner's thread
normalisation. Written against a round budget it passed with
`if (nth == 0u) nth = 1u;` deleted, because at any ordinary budget one
thread's scratch is too small a share of the total to move the answer. It now
derives its budget instead: one byte below what the whole line costs with a
single thread, which is still above what it costs with none. A planner that
took `0 threads` at its word prices the line with no scratch at all, reads
that as "it fits", and returns the line in one stretch.

Each assertion was made to fail before being kept. Three defects were
introduced into `beam_real_plan` one at a time and the suite rebuilt against
each: dropping the whole-vector rounding of the stretch width (caught, width
5 at N=9), ignoring the budget (caught, width 9 where the budget allows 8),
and deleting the thread normalisation (caught by the second test only --
`0 threads planned 12000 x 1 and 1 thread planned 6000 x 2`). `mellin.c` was
restored afterwards and the extension rebuilt: the `.so` is bit-identical to
the one built before the mutations, sha256 `227a5fb3931208cfc4b6d9f91d43b2dd06dca6e915b171ecfa54f0c470d4f6b0`.

### `c_symbols` 232 -> 261 (+30, -1)

Edited BY HAND -- `--record` has no target for this file -- and regenerated
from `nm -g --defined-only build/libbeam.a` so it is what the gate computes,
not a second derivation of it. Previous file kept as `c_symbols.predrift.txt`.

This is the drift the 2026-11-12 section named and left in place ("pre-existing
drift from earlier merged work"). It is closed here rather than carried,
because a note that never goes away is a note nobody reads -- the same failure
the `python_api` section above describes, in the check immediately below it.

**None of the 30 is a lost `static`.** Every one is declared in a header under
`src/native/internal/beam/`, and every one is reached from outside the
translation unit that defines it -- by another `.c`, by the Python bindings,
or by a C unit test that links `libbeam.a`. The 30, by the merge that brought
each to `main`:

`feb4003` 2026-11-13, the parallel policy -- 14. `avail.c` and the plan, with
`beam_plan_*` and `beam_cores_present` read by `core/threads.c`, `core/plan.c`
and `bindings/python/model_bindings.c`, and the rest exercised by
`tests/native/test_avail.c` and `tests/native/test_plan.c`:

    beam_allowed_cores          beam_plan_enter
    beam_available_cores        beam_plan_enter_default
    beam_available_from         beam_plan_inputs
    beam_cores_present          beam_plan_layout_threads
    beam_layout_threads         beam_plan_leave
    beam_parse_cpu_max          beam_plan_max_width
    beam_parse_nr_running       beam_plan_threads

`5fbab3e` 2026-10-01, the complex Mellin merge -- 12. The line and real sweeps
shared between `math/mellin.c` and `dp/jet.c`, and the lgamma ratios called
from `bindings/python/analytics_bindings.c`:

    beam_beta_contour_sums      beam_line_work_new
    beam_beta_contour_tail      beam_log_gamma_ratio
    beam_cohort_private_sums    beam_log_gamma_ratio_shift
    beam_line_plan              beam_real_plan
    beam_line_work_free         beam_real_work_free
    jet_sweep_real              beam_real_work_new

`fc137a0` 2026-10-01 -- 2, and `80e986a` 2026-10-01 -- 1. The zero-truncated
Poisson moments, all three called from `bindings/python/analytics_bindings.c`:

    beam_ztp_bin_expect         beam_ztp_bin_reduce
    beam_ztp_count_spectrum

`d470328` 2026-10-07, the optimizations merge -- 1. Called from
`insights/logo.c`:

    beam_positional_banded_cost

The one removal, also named by the 2026-11-12 section and also pre-existing:

    beam_positional_banded_bytes

It left the source in `d470328`, where the banded logo work replaced it with
`beam_positional_banded_cost` above. It is internal -- absent from
`c_public_symbols.txt`, which is unchanged at 135 and still fully contained in
the new file. A public symbol disappearing still fails; that is the direction
this check guards.

`beam_real_plan` is the one of the 30 used in a single file (`math/mellin.c`,
declared in `dp.h`), so it is the one that could be `static` today. It is kept
external and given the test above instead: hiding an untested planner and
testing it are both ways to close the note, and only one of them tells you
whether the planner is right.

### What did not move

No recorded NUMBER. On the rebuilt extension the gate reports OK for `numeric`
(78 keys), `math values` (58 quantities, bit-identical), `saved-model bytes`,
`thread independence` and `exact against enumeration` (416 quantities), and
`C public symbols` is unchanged. The two notes this section exists to silence
are gone from the gate's output, which now has no `note` lines at all.

## 2026-11-14: `gil_regions.txt` — a new baseline, nothing re-recorded

`--record preforkguard --only pytest_cases,gil_regions` wrote
`gil_regions.txt` for the first time. **No recorded number moved on that
run:** `numeric.json` (78 keys), `math_values.json` (58 quantities), the
saved-model sha256, the thread-independence table at 1/4/16 threads and
`exact` (416 quantities) all compared equal, `python_api.txt` is
byte-identical at 381 signature lines, and `c_cases.txt` is unchanged at 439.
The only other baseline written is `pytest_cases.txt`, in its own section
below. The forced rebuild that preceded the run produced a byte-identical
extension, `sha256 227a5fb3931208cfc4b6d9f91d43b2dd06dca6e915b171ecfa54f0c470d4f6b0`,
so nothing in `src/native/` changed.

69 lines, one per region that drops the GIL, each
`<file>::<function>[#N] planned|unplanned`:

| file | planned | unplanned |
|---|---|---|
| `algorithm_bindings.c` | 0 | 2 |
| `analytics_bindings.c` | 28 | 0 |
| `common.c` | 1 | 0 |
| `distance_bindings.c` | 0 | 1 |
| `fingerprint_bindings.c` | 0 | 1 |
| `insights_bindings.c` | 0 | 1 |
| `mixture_bindings.c` | 0 | 7 |
| `model_bindings.c` | 0 | 14 |
| `publicness_bindings.c` | 0 | 4 |
| `query_bindings.c` | 0 | 8 |
| `scoring_bindings.c` | 0 | 2 |
| **total** | **29** | **40** |

### Why it exists

The check this replaces read TWO of the fourteen binding files, named in a
`PLANNED_BINDINGS` tuple, and on a clean tree printed

    OK    thread plan wiring (29 analytics regions planned, no escapes)

A reader takes that for a statement about the library. It was a statement
about `analytics_bindings.c` and `common.c`. The other twelve files hold 40
regions that drop the GIL and resolve no thread plan, so `beam_threads()`
falls through to `threads_cap()` — with no cap set, `omp_get_max_threads()`,
which is one thread per core: the default `plan.h` exists to stop asking for.
Measured on this 16-core box with 15 cores free, `BEAM.parallel_plan()`
reports `plan: 8` while `effective_threads()` is 16, so an analytics call runs
8 and `py_observe` runs 16. On the saturated 48-core node it asks for 48,
which was measured at 301x worse than serial at half that.

`model_bindings.c`'s 14 are the expensive half of the library: `py_observe`,
`py_finalize`, `py_build`, `py_load`, `py_save`, `py_temper`, `py_posterior`,
`py_set_prior`, `py_subtract`, `py_add`, `py_depth_occupancy`,
`py_path_count_total`, `py_accumulator_max`, `py_log_partition_by_layer`.

That is a DEFERRAL and not a defect. DESIGN.md decision 9 reads: *"Does the
adaptive default apply to fitting? No. Query-time calls only, for now;
fitting keeps today's behaviour until it is profiled."* So the 40 are
recorded rather than failed. What recording buys is what a printed count
cannot: a **new** unplanned region fails the gate, so the deferral cannot
quietly grow, and wiring one up prints a note asking to be re-recorded. The
lesson behind that is `c_symbols.txt` two sections above — a baseline with no
recorder at all, which drifted by thirty symbols across four merges.

Identified by function rather than by line, because a line-numbered baseline
churns on every unrelated edit above it and teaches its reader to re-record
without reading.

### The count is 40, not 41

Worth recording because the first version of this file said 41. The scan is a
text search, and `mixture_bindings.c` opens with a doc comment explaining
what holds across "the `Py_BEGIN_ALLOW_THREADS` region". That sentence was
counted as a 41st unplanned region, attributed to no function at all because
it sits above the first one — the same mistake `public_text_names` records
near the top of `check.py`, where `jet_sweep` matched a prose comment and was
counted as public API. `check_lib._strip_c_comments` now removes comments,
tracking `/* */` across lines, before anything is matched, and
`verification/tests/test_gil_regions.py` pins it with
`test_a_region_named_only_in_a_comment_is_not_a_region`. The `::?` guard in
that file is what found it.

### How it was proved to work

Five mutations against the real gate, each caught by the intended branch:

| mutation | result |
|---|---|
| clean tree | `OK ... 29 of 69 ... 40 unplanned by decision 9, none new` |
| a second `Py_BEGIN_ALLOW_THREADS` added to `scoring_bindings.c` | FAIL, 1 new region |
| a `BEAM_PY_PLANNED_BEGIN` in `analytics_bindings.c` turned back into `Py_BEGIN_ALLOW_THREADS` | FAIL, 1 region stopped planning |
| `py_observe` wired with a matched BEGIN/END pair | note, "now resolve a thread plan", no failure |
| `BEAM_PY_PLANNED_BEGIN` with no matching END | FAIL, one line naming `py_observe` |

The last of those is why `gil_regions` returns `unbalanced` separately. The
first attempt left the scanner inside a region for the rest of the FILE, so
every later `return` became an escape: that mutation printed **87** escape
lines and never said the macro was unbalanced.

## 2026-11-14: `pytest_cases` 1238 -> 1242, four ids added by the fork guard

Four added, **none removed** — the whole diff is additions:

```
tests/suites/model/test_runtime.py::test_a_fork_with_nothing_running_is_silent
tests/suites/model/test_runtime.py::test_a_real_fork_after_parallel_work_warns_in_the_child
tests/suites/model/test_runtime.py::test_an_unreadable_thread_count_is_one_rather_than_a_guess
tests/suites/model/test_runtime.py::test_the_fork_warning_names_the_hang_and_the_remedy
```

They cover `BEAM.runtime`'s new at-fork guard. An OpenMP thread pool does not
survive `fork`: only the calling thread exists in the child, so the child
waits at its first parallel computation and hangs — no exception, no
traceback, nothing to search for. The documentation said to use `spawn` and
did not say what happens otherwise, so the advice was read after the hang
rather than before it. The guard warns in the child when the process had more
than one native thread at fork time, read from `/proc/self/status` because an
OpenMP worker is not a Python thread and `threading.active_count()` cannot
see it. A fork before any computation is safe and is not warned about —
verified: a fresh import reports 1 thread, and building a model under
`set_threads(4)` reports 4.

All four were mutation-tested, and one of them was wrong until that was done.
`test_a_fork_with_nothing_running_is_silent` originally used
`simplefilter("error")`, which `_after_fork_in_child` swallows on purpose, so
it passed against a guard mutated to warn on **every** fork. It now asserts
on the recorded warning list.

| mutation | caught by |
|---|---|
| `os.register_at_fork` call removed | only `test_a_real_fork_...` (the other three pass — which is why an end-to-end fork test is there at all) |
| predicate `> 1` relaxed to `> 0` | `test_a_fork_with_nothing_running_is_silent`, after it was fixed |
| `"spawn"` dropped from the message | `test_the_fork_warning_names_the_hang_and_the_remedy` |
| unreadable thread count guesses 99 instead of 1 | `test_an_unreadable_thread_count_is_one_rather_than_a_guess` |

No other baseline moved: `python_api.txt` is byte-identical, which is the
check that matters here — every added name is underscore-private, so BEAM's
declared surface is unchanged.

## 2026-11-14: `gil_regions` 29 planned of 69 -> all 69, fitting wired once profiled

`--record wiredfitting --only gil_regions`. **No recorded number moved**, and
that is the result worth stating plainly: this change alters the thread count
of 40 entry points, the whole model-building path among them, and
`numeric.json` (78 keys), `math_values.json` (58 quantities, bit-identical),
the saved-model sha256, the thread-independence table at 1/4/16 and `exact`
(416 quantities) all compared equal on the run that recorded it.
`python_api.txt` is byte-identical at 381 lines; `pytest_cases.txt` is
unchanged at 1242 and `c_cases.txt` at 439. The Python suite is 1240 passed /
2 skipped and the C suite 439/439.

The extension's sha256 DID change, `227a5fb3...` -> `4dc81355...`, because
this is the first change in the series that edits C. Numbers surviving a new
binary is the point of the numeric baselines, not a contradiction of them.

### What decision 9 asked for, and what the profile said

> | 9 | Does the adaptive default apply to fitting? | **No. Query-time calls
> only**, for now; fitting keeps today's behaviour until it is profiled. |

Matched-sample sweep, 5 processes per thread count, median of medians, on the
16-core desktop at load 2.8-6.5:

| threads | order 2 | order 3 |
|---|---|---|
| 1 | 189.0 ms 1.00x | 630.8 ms 1.00x |
| 3 | 159.7 ms **1.18x** | 405.6 ms 1.56x |
| 6 | 169.1 ms 1.12x | 378.7 ms **1.67x** |
| 8 | 171.2 ms 1.10x | 397.7 ms 1.59x |
| 12 | 215.2 ms 0.88x | 509.9 ms 1.24x |
| 16 | 410.7 ms **0.46x** | 693.4 ms 0.91x |

Fitting parallelises weakly and degrades past 8. The behaviour decision 9
preserved asked `omp_get_max_threads()`, which on this box is 16 -- the WORST
point on both curves, and 2.2x worse than serial at order 2. Measured again
in auto mode after wiring: order 2 410.7 -> 178.1 ms (2.31x), order 3
693.4 -> 405.2 ms (1.71x), with `parallel_plan()` reporting 8.

A fitting-specific ceiling of 4-6 was considered and rejected: it adds ~7%
(order 2) and ~5% (order 3) over the existing ceiling, which does not pay for
a second measured constant that has to stay correct on machines nobody has
measured. The ceiling is a cap, and both workload classes now measured --
analytics, which scales to 8, and fitting, which peaks at 3-6 -- are better
served by any value at or below 8 than by one thread per core.

### Why the wiring was mechanical

Checked before any edit, across all 40 regions: every one sits in a file that
already includes `python_bindings.h`, **none** contains a `return` or `goto`,
and **none** lacks a matching `Py_END_ALLOW_THREADS`. `BEAM_PY_PLANNED_BEGIN`
is `Py_BEGIN_ALLOW_THREADS` plus `beam_plan_enter_default()`, and `_END` is
`beam_plan_leave(token)` plus `Py_END_ALLOW_THREADS`, so it is a drop-in. The
replacement was made comment-aware rather than textual, so
`mixture_bindings.c`'s doc comment was not silently rewritten -- it was
corrected by hand, because the region it describes is no longer spelled that
way.

### The baseline is kept although nothing is exempt

69 lines, all `planned`. The record is not about today's count: a region added
later without the macro is a FAILURE against it, which is the whole reason
this check stopped being a printed number. The gate's line now reads `all 69
GIL-releasing regions resolve a thread plan; no escapes` -- phrased without
the word "unplanned", because "0 unplanned" is a sentence a reader parses
twice to learn that nothing is wrong.

### Still open

Why fitting degrades at all. A 2.2x penalty at sixteen threads points at
barrier or contention cost in the per-length regions rather than at a thread
count being wrong; `omp critical(beam_live_cache)` and the per-length regions'
small bodies are the candidates. That is an optimisation, possibly a larger
one than choosing a thread count. And this is one idle-ish desktop: on the
saturated 48-core node auto mode asked for 48, further past the degradation
point than 16 is here, so the direction is robust and only the magnitude
needs the cluster node.

## 2026-11-14: `pytest_cases` 1242 -> 1243, and the check that should have existed first

`--record forkerrfallback --only pytest_cases`. One id added, none removed:

```
tests/suites/model/test_runtime.py::test_the_fork_warning_survives_warnings_as_errors
```

No other baseline moved. `gil_regions.txt` is byte-identical at 69,
`c_cases.txt` at 439, `python_api.txt` at 381 lines, and `numeric.json` (78
keys), `math_values.json` (58 bit-identical), the saved-model sha256, thread
independence and `exact` (416 quantities) all compared equal -- although this
change edits C and the extension's sha256 moved
`4dc81355...` -> `a2cc902b...`.

### Why: the gate was certifying something it did not check

An independent review of the branch found it. The gate printed

    OK    thread plan wiring (all 69 GIL-releasing regions resolve a thread plan; no escapes)

under the heading "The thread plan is actually in force". The scan proves the
macro is present at the Python boundary. It cannot prove the region
underneath NAMES the plan -- and **one did not**:
`src/native/occupancy/poisson_binomial/pgf.c` carried no `num_threads` clause
at all, the only such region in `src/native`. So `py_publicness_pgf` ran at
one thread per core however narrow a team the caller's plan had resolved,
measured at 16 native threads after `set_threads(1)`. Wrapping an entry point
and applying a plan are different things: a plan is applied by NAMING it in
the clause.

This is the same fault the `c_symbols` and `python_api` sections above
record -- a green line that asserts more than it verifies -- reproduced while
fixing it. `plan.h` carried the matching overstatement ("Every `omp parallel`
... carries `num_threads(...)` with this"), untrue twice over: 29 regions name
a budget-derived local rather than `beam_threads()`, and one named nothing.

### What now holds it

`check_lib.thread_count_clauses`, the brace-matched check the parallel policy
plan specified as Task 5 and that was never built. It joins `\`
continuations, strips comments, finds every `#pragma omp parallel`, and
paren-matches the `num_threads(...)` expression -- matched and not
pattern-captured, because `conc ? (int)conc : 1` contains parentheses and a
regex stopping at the first `)` truncates it. Two failures: a region naming no
count, and a count outside `_PERMITTED_THREAD_COUNTS`.

That set is a tripwire in source rather than a recorded baseline: adding a
name to it is a decision someone makes in review, and the question it forces
is "what resolves that count". The seven forms in the tree are
`beam_threads()` (64), `conc` (14), `nth` (10), `team` (2), `conc_e`,
`conc_z` and `conc ? conc : 1`. What it rejects is
`omp_get_max_threads()`, `omp_get_num_procs()` and any literal.

`#pragma omp for` and `omp critical` are deliberately not matched: an
`omp for` inside an enclosing `parallel` takes no `num_threads`, and
demanding one would be a demand the language rejects.

Both failure paths were mutated against the real gate, not only unit-tested:
stripping the clause from `math/moments.c` gives `FAIL 1 parallel region(s)
name no thread count`, and changing it to `omp_get_max_threads()` gives
`FAIL 1 region(s) name a thread count that is not a permitted form`. 11 unit
tests in `verification/tests/test_thread_counts.py`.

### The recorded id

The same review found the fork guard mute under `-W error`: `warnings.warn`
RAISES there, and the `except Exception: pass` that existed so a child which
cannot warn still runs had turned the guard off in exactly the configuration
that asked to hear about warnings most loudly. Measured: the child hung and
printed nothing. There is now an `os.write(2, ...)` fallback of a constant
built at import -- the most that can safely be done in a child forked from a
threaded process -- and it degrades to a stderr line rather than an exception
because an exception raised from an at-fork handler has nowhere to go. The
new test uses `capfd` and not `capsys`, since the fallback writes to the file
descriptor and never passes through `sys.stderr`; it fails when the fallback
is removed.


## Contention on macOS and Windows (2026-11-15)

Two files moved, both inventory. No recorded NUMBER changed: `numeric`,
`math_values`, the saved-model sha256, thread independence and `exact` are all
byte-identical, which is the property that matters, since this change adds a
reading of the machine and must not touch an answer.

### `c_cases.txt`: 439 -> 450

Eleven tests, all in `tests/native/test_avail.c`, for the estimate the
platforms without `/proc` now compute. Six exercise the pure arithmetic:

- `test_a_window_too_short_to_mean_anything_is_unknown`
- `test_an_idle_machine_reports_only_ourselves`
- `test_competitors_are_counted_in_whole_cores`
- `test_our_own_threads_are_not_competition`
- `test_a_saturated_machine_cannot_report_more_than_it_has`
- `test_a_fraction_of_a_core_rounds_towards_contention`
- `test_an_inconsistent_sample_is_not_negative_competition`

and four the sample-to-sample step, which carries the state:

- `test_a_threads_first_reading_is_only_a_baseline`
- `test_a_short_window_leaves_the_baseline_to_age`
- `test_a_reading_that_moves_backwards_resets_rather_than_underflows`
- `test_the_sampled_estimate_tracks_competitors_over_the_window`

Four of them were mutated against the real suite rather than merely written:
advancing the baseline on a short window, dropping the backwards guard,
dropping the subtraction of BEAM's own CPU time, and rounding a fraction of a
core down instead of up each fail exactly the test that names the property.
The third of those is the one that matters most -- without the subtraction a
window spanning BEAM's own eight-thread region reads as eight cores busy, so
each call would narrow the next because of the previous one, which is the
feedback loop `avail.h` rejects the load average for.

(The mutation run also produced a false green worth recording: `cp -p` restored
the backup with its original mtime, `make` judged the object current, and the
"restored" run still reported the mutant's failure. The source was clean and
the binary was not. `touch` before the rebuild is what the file's own warning
about mtime granularity is for.)

### `c_symbols.txt`: 261 -> 263

- `beam_competitors_from_cpu_time`
- `beam_competitors_from_samples`

Both are declared in the internal header beside the existing
`beam_parse_nr_running` and `beam_available_from`, and are external for the
same reason those are: the tests link `libbeam.a` and call them directly. The
gate only NOTES a new internal symbol, so leaving these unrecorded would have
cost nothing today and 2 permanent notes thereafter -- which is how 30 symbols
drifted across four merges before they were recorded in #7. Previous versions
kept as `c_cases.availsample.txt` and `c_symbols.availsample.txt`.

## The estimate says whether it measured (2026-11-15)

A follow-up to the section above, and the reason it was needed: CI passed on
all fifteen checks with the new sampled estimate, and that proved nothing about
whether the estimate ever ran. On a quiet runner `available == cores` whether
the reading worked or fell back to "assume no contention", so a working
estimate and a dead code path produce identical output — which is how those
platforms could have stayed on the fallback with every leg green, in both
directions.

`parallel_plan()` therefore reports `available_measured`, filled from the same
single reading (`beam_available_cores_ex`) rather than from a second one: on the
sampled platforms a sample CONSUMES the window it is measured over, so a probe
that re-read would report "not measured" almost always and would perturb the
signal it describes.

Three files moved, all inventory. No recorded NUMBER changed.

### `pytest_cases.txt`: 1243 -> 1244

- `tests/suites/model/test_runtime.py::test_the_estimate_says_whether_it_measured_the_machine`

Mutated against the real build, which is the only reason it is worth having:
pointing the Linux reader at `/proc/loadavg_absent` makes the machine never
answer, and the test fails with `assert False is True`. Restored, it passes. So
a pass on the macOS and Windows legs is evidence that the sampled path
measures, and not merely that it compiles.

### `c_cases.txt`: 450 -> 452

- `test_the_estimate_reports_whether_it_measured`
- `test_the_two_spellings_of_the_estimate_agree`

The first pins that a pin counts as measured (the estimate came from outside,
not from the fallback), which holds on every platform unlike a bare reading.
The second pins `beam_available_cores()` against
`beam_available_cores_ex(NULL)` under a pin, which removes the per-call freedom
the sampled platforms otherwise have and makes the comparison exact.

### `c_symbols.txt`: 263 -> 264

- `beam_available_cores_ex`

Previous versions kept as `c_cases.measuredflag.txt`,
`pytest_cases.measuredflag.txt` and `c_symbols.measuredflag.txt`.

`BeamPlanIn` gained `available_measured` to carry it. The field is reporting
only: `beam_plan_threads()` does not read it and must not, since a plan that
behaved differently depending on whether the estimate was measured would make
the fallback a second policy.

## Amended 2026-11-15, for the nesting hazard

`beam_threads()` now answers 1 when `omp_get_active_level() > 0`, before it
consults the plan or the cap. Two files moved, both inventory. **No recorded
NUMBER changed**, and the gate's own run says so in full: `numeric`, `math
values`, `saved-model bytes`, `thread independence` and all 416 `exact against
enumeration` quantities were OK in the same run that failed these two. So was
`thread counts (93 parallel regions, every one names a permitted thread
count)`, which is the check this change might have been expected to disturb
and does not: the clauses are untouched, only what one of them evaluates to on
a thread that is already inside a team.

### `c_cases.txt`: 452 -> 454

- `test_a_nested_region_is_planned_at_one_thread`
- `test_an_inactive_region_does_not_lose_the_plan`

The first is the fix. The second pins the choice of `omp_get_active_level()`
over `omp_get_level()`: a team of one is an inactive region, it multiplies
nothing, and reading the plain level there would serialise the work inside a
single-length sweep for no gain. Written before the fix; the first failed, the
second passed, which is why both are here -- the second is a guard against a
later simplification, not a demonstration.

### `pytest_cases.txt`: 1244 -> 1245

- `tests/suites/model/test_runtime.py::test_a_nesting_environment_does_not_multiply_the_planned_width`

Mutated against the real build, since it was written after the fix and would
otherwise prove nothing. With the one line commented out and the extension
rebuilt (`touch` first -- a preserved mtime makes `make` judge the object
current and the "restored" run still exercises the mutant), it fails: 3.74 s
and a process 109 threads above its plan. Restored, it passes in 0.35 s.

### One existing assertion changed, which is the part to scrutinise

`tests/native/test_plan.c`, in `test_a_plan_does_not_reach_another_thread`:

```c
-    ASSERT_MSG(worker_saw == 7,
-               "a worker must fall back to the cap, 7, not inherit the plan");
+    ASSERT_MSG(worker_saw != want, "a worker must not inherit the plan");
+    ASSERT_MSG(worker_saw == 1, ...);
```

The test keeps its name and its property -- the plan is thread-local and does
not reach another thread, so the plan's value must not appear there -- and the
cap of 7 is still configured, still required to differ from the plan, so the
test still cannot pass by the two coinciding. What changed is the fallback,
deliberately. That fallback was the defect: a worker holds no plan, so the
nested pragmas it encounters were asking for `threads_cap()`, which with no
configured cap is `omp_get_max_threads()`. An 8-thread plan opened eight teams
of sixteen.

Measured on one `entropy()` call with the plan pinned at 8, nesting enabled
from the environment with `OMP_MAX_ACTIVE_LEVELS=2`: **117 threads in the
process against 9 with nesting off, 0.24 s against under a millisecond**.
After the fix, 9 either way, and the entropy is 17.6075259553 in all four
runs. Phase 0 measured that class of oversubscription at 301x to 2275x worse
than serial on a loaded cluster node, which is what makes this worth a
behaviour change rather than a note in the documentation.

Previous versions kept as `c_cases.prenesting.txt` and
`pytest_cases.prenesting.txt`.

# Why the C test inventory was re-recorded for the resolved-row index

Re-recorded 2026-11-22, for the index finalize now builds over the sparse
tables so that its per-length sweeps stop walking to the same ancestor rows
once per length (`src/native/dp/row_home.c`).

### `c_cases.txt`: 454 -> 458

Four tests added, all in the new `tests/native/test_row_home.c`, none
replacing anything:

- `test_a_home_is_the_row_the_walk_returns`
- `test_a_partition_function_has_the_same_bits_either_way`
- `test_a_budget_without_room_for_it_finalizes_the_same`
- `test_a_dense_model_has_nothing_to_resolve`

`diff c_cases.prerowhome.txt c_cases.txt` shows those four lines and no
others. No existing assertion changed and no numeric baseline moved: the
gate's saved-model bytes, thread independence and exact-against-enumeration
checks pass unre-recorded, which is the point of the change.

Mutated against the real build. With the backward ancestor step replaced by
the forward one in `row_home_of`, the first three fail (a row differs, a
partition function moves, a narrowed budget finalizes to different bits);
restored, all four pass. A second mutant, finalize never releasing the
index, is NOT caught by any assertion and cannot be: finalize installs the
index on its private copy of the model, so one left behind is a leak and
nothing else. Under `-fsanitize=address` the same file reports three leaked
blocks with that mutant and none without.

Three internal symbols are newly external, as the gate notes:
`beam_row_home_bytes`, `beam_row_home_install`, `beam_row_home_drop`.
Internal to `src/native/`, declared in `internal/beam/dp.h`, not installed.

Previous version kept as `c_cases.prerowhome.txt`.

# Why the C test inventory was re-recorded for the shared sweep

Re-recorded 2026-11-22, for `beam_compute_log_z_many`
(`src/native/dp/partition.c`): finalize now advances a group of lengths one
layer at a time on models where most of a layer's states are unreachable, so
that the lengths share the rows each layer reads instead of each rebuilding
them.

### `c_cases.txt`: 458 -> 463

Five tests added, all in the new `tests/native/test_logz_many.c`, none
replacing anything:

- `test_every_ring_width_gives_the_same_bits`
- `test_any_set_of_lengths_gives_the_same_bits`
- `test_the_number_advancing_at_once_changes_nothing`
- `test_a_dense_model_takes_the_same_driver`
- `test_the_driver_refuses_what_it_cannot_hold`

`diff c_cases.prelogzmany.txt c_cases.txt` shows those five lines and no
others. No existing assertion changed and no numeric baseline moved.

`beam_compute_log_z` was restructured to share its layer step with the new
driver, so it is worth saying what holds it still: `test_row_home` compares
finalize's output with single sweeps bit for bit, the new file compares the
grouped driver with single sweeps bit for bit, and the gate's saved-model
bytes, thread independence and exact-against-enumeration checks pass
unre-recorded.

Mutated against the real build, six ways, each restored afterwards:

| mutant | caught by |
|---|---|
| backward half built at the wrong depth | 6 tests in 3 files |
| accumulation ignores the backward half | 6 tests in 3 files |
| maximum skips the states with nothing to settle | 6 tests in 3 files (last bits only: -16.839224674899974 against -16.83922467...) |
| an evicted block is used anyway | `test_every_ring_width...`, `test_any_set_of_lengths...` |
| forward half built at the wrong depth | 6 tests in 3 files |
| finalize files a group's results under the wrong length | `test_row_home` x2, `test_finalize_budget` |

The fourth is the one a reader should check, because the path it guards is
not one finalize takes: finalize sizes the ring to the group's span, so
nothing is evicted. The test reaches it by asking for a ring narrower than
the lengths it passes.

Under `-fsanitize=address,undefined` the new file and the two beside it
report nothing. Under ThreadSanitizer with Archer (`make tsan`,
`tools/qa/run c --tsan`): 3 suites, 0 with races.

Two internal symbols are newly external: `beam_compute_log_z_many` and
`beam_logz_many_bytes`. Internal to `src/native/`, declared in
`internal/beam/dp.h`, not installed.

Previous version kept as `c_cases.prelogzmany.txt`.

# Why the numeric baselines were re-recorded for the linear-domain sum

Re-recorded 2026-11-22. The partition functions are now summed as products of
exponentiated table rows (`beam_lin_cell`, `src/native/dp/row_home.c`,
`logz_layer` in `partition.c`) where each edge's weight used to be one
`exp` of a sum. `exp(a + b)` and `exp(a) * exp(b)` are the same number
rounded in different places, so log Z moves in its last digits and takes
every quantity normalised by it along.

This is the first of the three re-records on this branch in which NUMBERS
move, so what follows is how far, measured rather than argued.

### What moved in the baselines

| file | keys moved | values moved | largest relative change |
|---|---|---|---|
| `numeric.json` | 31 of 80 | 134 of 524 | 7.9e-11, `o3/uneven/public[4]` |
| `threads.json` | 3 of 3 | 33 of 129 | 1.9e-16 |
| `math_values.json` | 75 of 240 | 75 of 248 | see below; arrays are stored as hashes |

`threads.json` moved because it records the values, not because threads
matter: the three thread counts still agree with each other bit for bit, in
the new file as in the old, and a direct check at 1, 2, 4, 7 and 16 threads on
an amino-acid and a nucleotide model returned identical arrays.

`o3/uneven/public[4]` is an expected count out of the occupancy pipeline,
which bins the spectrum into 256 atoms and runs numpy's FFT over it. That is
why check.py already compares the `public` keys to 1e-9 and not exactly, and
none of them was among the keys the gate reported: the value went from
0.4089663544393549 to 0.40896635447169255. Excluding those keys the largest
relative change in `numeric.json` is at the 1e-13 level.

`math_values.json` hashes its arrays, so a hash says "moved" and nothing
else. The same twenty-nine methods were therefore run on the baseline's own
two models under both builds and compared value by value (2,560 numbers):

- 1,951 unchanged to the bit;
- largest elementwise relative change 2.2e-12, in a `surprisal_pdf` value far
  out in the tail (below 1e-24); 2.6e-13 in the surprisal cumulants, the
  surprisal statistics and the saddlepoint; everything else under 5e-14;
- `log_mellin(1)`, whose exact value is 0, went from -2.2e-16 to 8.9e-16 --
  a relative change of 1.2 and an absolute one of 1.1e-15;
- no value changed its finiteness and no call changed what it raises.

### What moved for a user, beyond the baselines

Nine models built for the purpose -- real amino-acid CDR3s from 200 to 35,278
sequences at orders 3 and 4, with and without abundances, and nucleotide
models from 1 to 2,000 sequences at orders 4 and 6 -- 22,386 values:

| quantity | values | unchanged | largest change |
|---|---|---|---|
| log partition function | 455 | 150 | 2.8e-14 |
| score, sequences trained on | 12,212 | 10,227 | 1.4e-14 |
| score, sequences never seen | 4,500 | 4,250 | 2.8e-14 |
| entropy | 9 | 7 | 1.4e-14 |
| Hill numbers | 45 | 38 | 2.8e-14 relative |
| length distribution, path count | 473 | 473 | 0 |
| tempered models (0.5, 2), log Z and scores | 4,306 | 2,267 | 1.6e-13 |
| 2,000 seeded samples per model | 18,000 | 18,000 | identical |

### Is the new sum less accurate?

No. Against the same recurrence carried in `long double`, error in log Z:

| model | before, max | after, max | between the two |
|---|---|---|---|
| nt order 6, one sequence | 1.3e-13 | 1.2e-13 | 3.5e-14 |
| nt order 6, 2,000 sequences | 1.2e-14 | 1.2e-14 | 5.3e-15 |
| aa order 4, 5,000 real CDR3s | 5.0e-13 | 5.0e-13 | 7.1e-15 |

The two differ from each other by less than either differs from the truth.

### One recorded value was changed by hand, and one was not

`tests/suites/model/test_format_compatibility.py` holds twenty scores that
0.9.0 computed for a format-9 fixture, compared with `np.array_equal`. They
are still 0.9.0's scores. The comparison became a tolerance of 1e-12 (the
observed difference is 1.4e-14) rather than the values being replaced, because
replacing them would have kept the test green and deleted what it records.

### `c_cases.txt`: 463 -> 467

Four tests added, none replacing anything:

- `test_a_linear_row_is_its_log_row_exponentiated` (test_row_home.c)
- `test_the_row_scratch_moves_no_partition_function` (test_row_home.c)
- `test_the_row_scratch_changes_nothing_together_either` (test_logz_many.c)
- `test_a_layer_too_small_to_multiply_is_summed_in_logs` (test_logz_many.c)

and `test_a_budget_without_room_for_it_finalizes_the_same` gained a fourth
budget, the one that admits the linear copy.

Mutated against the real build, each restored afterwards:

| mutant | caught by |
|---|---|
| the floor is 0, so no layer is ever redone in logs | `test_a_layer_too_small...` (tempering then fails outright) |
| the copy built with half the expert's weight | 6 tests in 2 files |
| the rows kernel multiplies the wrong backward cell | 5 tests in `test_logz_many.c` |
| a live cell scaled, a dead cell not zero | `test_a_layer_too_small...` (its untempered half) |

The last test also records a defect that predates this change and is fixed by
it. Its model, tempered a thousandfold, came back from the previous build with
8 of its 12 lengths reported as having no path: a densely reached layer was
rescaled by the maximum over every state, and a state whose oldest slot is the
sentinel weighs eight hundred nats more than any state a sweep can reach.
Layers that fall to the log form are now rescaled by the frontier's maximum.

Clean under `-fsanitize=address,undefined`; under ThreadSanitizer with Archer,
3 suites, 0 with races.

Previous versions kept as `numeric.prelinear.json`, `threads.prelinear.json`,
`math_values.prelinear.json` and `c_cases.prelinear.txt`. The scripts and
dumps behind the tables above are not in the repository.

# Why the C test inventory was re-recorded for the kept regrouping

Re-recorded 2026-11-22. A sweep used to regroup its frontier by target at
every layer; it now keeps the grouping with the frontier and regroups only
when the frontier has moved (`logz_regroup`, `src/native/dp/partition.c`).
On a model with an ordinary prior the frontier stops moving after `order`
layers, so that is nearly every layer.

### `c_cases.txt`: 467 -> 468

One test added, in `tests/native/test_logz_many.c`, replacing nothing:

- `test_a_frontier_that_moves_is_regrouped`

`diff c_cases.prefrontier.txt c_cases.txt` shows that line and no other. **No
recorded number changed**: `numeric`, `math values` (58 quantities,
bit-identical), `saved-model bytes`, `thread independence` and the 416
`exact against enumeration` quantities were OK in the run that failed on this
one inventory line, before anything was re-recorded. Outside the gate, 22,386
values on nine models (log partition functions, scores, entropies, Hill
numbers, tempered models) and 18,000 seeded samples are byte for byte what
the previous commit gives.

Why a new test, when nothing moved. The grouping is kept across layers, so
the thing that can now go wrong is a grouping kept across a frontier that
changed. Mutated against the real build, two ways, each restored afterwards:

| mutant | caught by |
|---|---|
| the grouping is never refreshed after the first | 162 tests in 21 files |
| the grouping is refreshed only when the frontier's SIZE changes | `test_a_frontier_that_moves_is_regrouped`, and nothing else |

The second is why the test exists. Before it, all 467 passed with that
mutant: with every cell positive a frontier grows for `order` layers and then
stands, so a model with an ordinary prior does not move one at equal size.
The test's model has a prior of strength 1e-300, under which a residue never
seen where it stands underflows to nothing and the frontier is a handful of
states beside an observed path. Traced once with a temporary print: at the
three observed lengths the frontier held at most 3 states, moved at equal
size in 5, 7 and 9 layers of each sweep, and was kept in none.

The test asks the log-domain reference only about the lengths the corpus
has, and the reason is a limit worth recording rather than leaving in a
comment. On that model, at eight of the ten lengths nobody observed, the
sweep and the reference DISAGREE, by 0.3 to 695 nats in log Z, and they
disagree the same way on `main` at 17cda19 (which is also off at a ninth,
by 1038 nats at L=9). Every path of such a length underflows somewhere, a
path that underflows is dropped, and one dropped early can be the one that
would have carried the sum. That is a property of summing a rescaled linear
mass and is older than this branch. It needs a prior nobody fits: on the same
three sequences the sweep and the reference agree to 2.3e-13 with every
strength at 1e-60 and are 231 nats apart at 1e-100, on this branch and on
`main` alike, and the estimator searches no lower than 1e-3. At the observed
lengths the two agree to the last bit or the one before it. Not changed here.

Two sizing functions moved bytes between them and their sum did not change:
the regrouped frontier is now counted in `beam_logz_state_bytes`, which takes
the state shift, and no longer in `beam_logz_scratch_bytes`. So one
`beam_compute_log_z` sweep holds what it held, and `beam_compute_log_z_many`
holds one regrouped frontier per length instead of one per thread.

Under `-fsanitize=address,undefined` with leak detection, 37 of the 39 suites
report nothing; the other two are `test_allocator_linkage` and
`test_allocator_policy`, which assert glibc's own allocator policy and cannot
hold under a sanitizer that replaces the allocator. Under ThreadSanitizer
with Archer (`make tsan`, `tools/qa/run c --tsan`): 35 suites, 0 with races.

Previous version kept as `c_cases.prefrontier.txt`.

# Why the C test inventory was re-recorded for the rows' homes in the cache

Re-recorded 2026-11-25. The whole-model analytics -- entropy, the Hill
numbers, the path count, the surprisal range and sampling -- now read table
rows through the rows' homes, the index finalize already used, which the
first of them resolves and the model's cache keeps (`beam_rows_view`,
`src/native/dp/row_home.c`; storage in `src/native/memory/live_cache.c`).

### `c_cases.txt`: 468 -> 476

Eight tests added, in a new file `tests/native/test_rows_view.c`, replacing
nothing:

- `test_an_analytic_leaves_the_homes_in_the_cache`
- `test_every_answer_is_the_one_read_without_them`
- `test_without_room_the_model_is_read_as_it_is`
- `test_a_view_borrows_what_the_cache_holds`
- `test_a_dense_model_is_read_as_it_is`
- `test_changing_the_tables_drops_the_homes`
- `test_readers_arriving_together_share_one_copy`
- `test_a_short_draw_does_not_pay_for_the_homes`

`diff c_cases.prehomes.txt c_cases.txt` shows those lines and no other. **No
recorded number changed**: `numeric`, `math values` (58 quantities,
bit-identical), `saved-model bytes`, `thread independence` and the 416
`exact against enumeration` quantities were OK in the run that failed on the
inventory alone, before anything was re-recorded. Outside the gate, 22,386
values on nine models (log partition functions, scores, entropies, Hill
numbers, path counts, surprisal ranges, tempered models) and 18,000 seeded
samples dump to a file identical to the previous commit's.

Why eight tests, when nothing moved. The homes used to live for the length
of one finalize, on a private copy. They are now held by a cache, borrowed by
readers and shared between threads, so what can go wrong is ownership and
staleness, neither of which shows in an answer until it is a crash or a
number from a model that no longer exists. Mutated against the real build,
each restored afterwards:

| mutant | caught by |
|---|---|
| dropping a view's scratch frees the homes it borrowed | the file crashes (segfault); under ASan, heap-use-after-free in `test_a_view_borrows_what_the_cache_holds` |
| the view is copied before the cache exists, so it grows a cache of its own | `test_an_analytic_leaves_the_homes_in_the_cache`, `test_a_view_borrows_what_the_cache_holds` |
| the cache's bound is ignored (lookup and publish) | `test_every_answer_is_the_one_read_without_them`, `test_without_room_the_model_is_read_as_it_is` |
| the homes are not counted in the cache's bytes | `test_readers_arriving_together_share_one_copy` |
| the view carries the two directions' homes swapped | the file crashes (segfault) |
| a second publisher overwrites the first | `test_readers_arriving_together_share_one_copy` |
| the view is not marked as borrowing | `test_a_view_borrows_what_the_cache_holds` |
| dropping the cache does not free the homes | LeakSanitizer only; no test fails under a plain allocator |
| sampling always resolves the homes | `test_a_short_draw_does_not_pay_for_the_homes` |
| sampling never resolves them | `test_a_short_draw_does_not_pay_for_the_homes` |
| the variant that must not resolve them does | `test_a_short_draw_does_not_pay_for_the_homes` |

Two mutants are NOT caught and are recorded as such. Ignoring the bound in
the publish alone changes nothing, because the lookup has already refused.
Ignoring it in the lookup alone resolves homes that the publish then
declines: time is wasted and no result or byte count changes, and no test
measures that waste.

`test_every_answer_is_the_one_read_without_them` gets its reference from the
same library with the memory budget set so the cache has no room, and
asserts which path each run took. Its amino-acid model is order 2 because
that budget is four times the homes, which grow with the length, and the
sweeps must still fit under it: at order 3 and length 12 sampling is
refused, and the test would compare an error with an answer.

`live_cache_bytes` now includes the homes: 37 MB on a nucleotide model at
order 6 and length 100, 42 MB on an amino-acid model at order 4. They take
their room from the cache's quarter of the budget, so on a budget small
enough that the live sets alone nearly fill it, fewer live sets are kept.

Under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer
`test_rows_view` and `test_live_alias` report nothing.
Under ThreadSanitizer with Archer (`make tsan`, `tools/qa/run c --tsan`):
36 suites, 0 with races, `test_rows_view` among them.

Previous version kept as `c_cases.prehomes.txt`.

# Why the C test inventory was re-recorded for the checked invariants

Re-recorded 2026-11-25. The C core gained `BEAM_INVARIANT`
(`src/native/internal/beam/check.h`, `src/native/core/check.c`): a statement
the code makes about itself, tested where it is made in a checked build
(`make checked`, or `BEAM_CHECKED=1` for the extension) and compiled to
nothing in every other. Seven statements are checked to begin with.

### `c_cases.txt`: 476 -> 483

Seven tests added, in a new file `tests/native/test_check.c`, replacing
nothing:

- `test_the_library_and_the_test_agree_on_the_build`
- `test_a_condition_is_evaluated_only_when_checked`
- `test_a_row_past_the_table_is_reported`
- `test_a_view_handed_to_a_mutator_is_reported`
- `test_a_home_of_no_level_is_reported`
- `test_ordinary_work_breaks_no_invariant`
- `test_unheard_a_broken_invariant_aborts`

`diff c_cases.precheck.txt c_cases.txt` shows those lines and no other. **No
recorded number changed, and none could have.** Compiled with the same flags
at the previous commit and at this one, all 77 objects that existed before
have identical code and read-only data, section for section (`.text*`,
`.rodata*`, and the disassembly). The one new object is `check.o`, which
nothing calls unless the build is checked. The shipping extension contains
none of the invariants' text; the checked one does.

Each test has a verdict in both builds, because the contract has two halves
and either is easy to lose. Checked: a broken invariant is reported from a
header's inline function and from inside the library, and aborts with the
report on stderr when nobody is listening. Unchecked: the same call reports
nothing and does not evaluate its condition.

What a checked build says, measured by putting four defects back, each
restored afterwards:

| defect | unchecked build | checked build |
|---|---|---|
| a sweep keeps its grouping when only the frontier's size is unchanged | one test fails, the one written for it two commits ago | "a sweep's grouping by target is the grouping of the frontier it is about to read", at the layer that read it |
| a frontier is left unsorted | one test fails | "a frontier's reached and live states are listed in strictly ascending order", where the frontier is built |
| a home entry names the level above its own | every suite tried dies of a segmentation fault | "a row's home names a level of this model's hierarchy" |
| the backward depth is one too deep | every suite tried dies of a segmentation fault | "a row is addressed inside its table" |

The third found a gap while it was being run. The linear rows decode a home
entry at a second place, which had no check, and the crash came from there
before the report. Both places now read the level through `beam_home_level`.

The fourth found one in the test file. A handler that leaves by `longjmp`
cannot do so from an OpenMP worker thread, and the first version tried. A
handler now returns when it is called where it cannot leave from, and the
library prints the report and aborts.

Across everything the suites do, no invariant fires:

- `make checked`: 483 tests, 483 passed.
- The Python suite against a checked extension built out of the tree: 1241
  passed, 4 skipped, no report in the log. The shipping build: 1243 passed,
  2 skipped. The two further skips are the two tests that read C sources
  beside the package (`test_error_contract.py:252`,
  `test_configuration.py:359`), which a copy of the package outside the tree
  does not have.

Under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer
`test_check`, `test_rows_view` and `test_live_alias` report nothing, checked
and unchecked.
Under ThreadSanitizer with Archer (`make tsan`, `tools/qa/run c --tsan`):
37 suites, 0 with races, `test_check` among them.

Previous version kept as `c_cases.precheck.txt`.

# Why the C test inventory was re-recorded for the loops' kept error

Re-recorded 2026-11-25. The seventeen parallel loops that run one sweep per
length, or per pair of models, each kept the error of a failed sweep in a
hand-written `int` with a cast on the way in and out. They now share
`BeamWorst`, `beam_worst_of` and `beam_worst_error`
(`src/native/internal/beam/error_macros.h`).

### `c_cases.txt`: 483 -> 484

One test added to `tests/native/test_model.c`, replacing nothing:

- `test_a_sweep_that_runs_out_of_memory_is_never_a_silent_answer`

`diff c_cases.preworst.txt c_cases.txt` shows that line and no other. **No
recorded number changed.**

Why a test, for a change that was meant to move nothing. The first thing
tried against the new helper was to make it drop every error it is handed.
All 483 tests passed. So did the 130 Python tests of the files that exercise
refusals (`test_error_contract.py`, `test_memory_budget.py`,
`test_sample_budget.py`, `test_spectrum.py`, `mixture/test_errors.py`,
`model/test_error_reporting.py`, `test_dynamic_programming.py`,
`test_binding_guards.py`). No test, before this change or after, made a sweep
fail inside one of these loops, and what such a loop hides when it loses the
error is a length left out of a sum and returned as the answer.

The test uses the `malloc` wrapper `test_model` already links: from the Nth
allocation of a call onwards every allocation fails, for every N the call
reaches, and each time the call must refuse or return exactly what it
returns undisturbed. Eighteen entry points, on dense and on sparse storage:
entropy, a Hill number, the path count, the accumulator's maximum, the
surprisal range, the length marginals, the surprisal moments, the length
derivatives, the tilt, the surprisal by depth, the spectra by length, the
Mellin transform at real orders, at complex ones and on a line, sampling,
and the mixture's inner product by length, Gram matrix and named pairs.
Each must refuse at least once, or the test fails as proving nothing.

It passes on the previous commit's library too, built with this test added:
the behaviour it pins is the one the hand-written loops had.

Mutated against the real build, each restored afterwards:

| mutant | caught by |
|---|---|
| the helper drops every error | the new test: "entropy (dense) lost allocation 1 and returned BEAM_OK with a different answer" |
| the loop's code is read back as `BEAM_OK` | the new test, same line |
| the helper keeps the lower code | the new test, same line |
| `beam_model_entropy` alone drops its error | the new test, same line |
| the serial branch of `beam_model_spectra_by_length` drops its error | the new test: "spectra_by_length (dense) lost allocation 116 ..." |

Two mutants are NOT caught and are recorded as such. The two loops in
`mellin.c` that run on one thread and stop at their first failure can drop
it unnoticed: the one way their sweep fails is not getting its live
frontier, and the call builds every frontier into the cache before the loop
starts, so no failed allocation reaches it. And a helper that keeps the last
error instead of the highest passes, because every failure this test can
inject is the same code.

One branch is not reached at all: the test runs on one thread, where
`beam_model_spectra_by_length` takes its serial branch, so its concurrent
one is exercised only by the tests that do not make it fail.

Object code, compiled with the same flags before and after: 76 of the
library's 78 objects have identical code and read-only data. In `mellin.o`
three functions differ (`real_terms`, by the operand order of one compare;
`beam_model_log_mellin_line` and the outlined loop of
`beam_model_log_mellin_complex`, by register allocation) and in `spectrum.o`
one (`beam_model_spectra_by_length`). All four are the loops that call the
sweeps; none contains a vector instruction, and the sweeps they call are
unchanged. Two of them, the complex Mellin loop and the spectra's serial
branch, wrote their test as one condition, `e != BEAM_OK && (int)e > failed`,
where the shared spelling is the two nested conditions the other sites
used. The other two are the serial loops in `mellin.c`, whose accumulator
went from `int` to `BeamError`.

Under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer
`test_model` reports nothing, the new test included: a call that fails
part-way through releases what it had taken.
`make checked`: 484 tests, 484 passed, no invariant reported.
The Python suite: 1243 passed, 2 skipped.
Under ThreadSanitizer with Archer (`make tsan`, `tools/qa/run c --tsan`):
37 suites, 0 with races. `test_model` is not among them; it links the
`malloc` wrapper, which the sanitiser replaces.

Previous version kept as `c_cases.preworst.txt`.

# Why the C test inventory was re-recorded for a frontier's edges

Re-recorded 2026-11-26. A frontier no longer builds a state's weights to
learn which of its edges are finite. The first frontier built on a model
finds the least cell of its finalized tables (`beam_rows_least_cell`,
`src/native/dp/row_home.c`), the model's cache keeps it, and where that cell
gives a finite weight every edge bit is set without a lookup
(`beam_live_edges_all_finite`, `src/native/dp/liveness.c`).

### `c_cases.txt`: 484 -> 490

Six tests added in a new file, `tests/native/test_frontier_edges.c`,
replacing nothing:

- `test_a_built_model_has_no_dead_edge`
- `test_a_dead_cell_anywhere_is_found`
- `test_a_weight_that_overflows_is_not_trusted`
- `test_the_least_cell_goes_with_the_cache`
- `test_a_wrong_least_cell_is_caught`
- `test_readers_arriving_together_agree`

`diff c_cases.preedges.txt c_cases.txt` shows those six lines and no other.
**No recorded number changed.**

Why tests of their own. A frontier is the same bytes with the shortcut or
without it, so nothing that compares an answer can tell whether the shortcut
was taken, or whether it was right to take it. Each test puts one thing in
front of the decision and asks what was decided, and whether the frontier
built on that decision passes `beam_live_selfcheck`, which reads every
weight of every reached state.

No finalized model has a dead cell: a prior strength must be positive
(`alpha = 0` is refused) and the tables are formed in logs, so a model built
with `alpha = 5e-324` at every level still has -2984 as its least cell. The
dead cells here are therefore made by hand, as `test_live_alias.c` makes its
dead states.

Mutated against the real build, each restored afterwards:

| mutant | caught by |
|---|---|
| the decision is always yes | `test_a_dead_cell_anywhere_is_found`, `test_a_weight_that_overflows_is_not_trusted`, `test_the_least_cell_goes_with_the_cache`; and in `test_live_alias` the self-check, "dead states len=5 selfcheck 7: an edge bit is not the weight" |
| the decision is always no | `test_a_built_model_has_no_dead_edge` and the other five of the new file |
| the scan skips the backward tables | `test_a_dead_cell_anywhere_is_found`: "a dead cell at place 0 direction 1 was not found" |
| the scan skips the lower levels | same test: "place 1 direction 0" |
| the scan skips the top table | same test: "place 0 direction 0"; and `test_a_built_model_has_no_dead_edge`: "a lookup returned less than the least cell" |
| the scan skips the uniform row | same test: "place 4 direction 0" |
| the scan reads the uniform row's first cell only | same test: "place 4 direction 0" |
| the dense scan reads the forward table only | same test: "place 5 direction 1"; and `test_the_least_cell_goes_with_the_cache` |
| the scan reads the first cell of each stored row only | same test: "place 0 direction 0" -- see below |
| only the forward term is tested for overflow | `test_a_weight_that_overflows_is_not_trusted`: "a backward weight that overflows was trusted" |
| the weights are not required to be non-negative | same test: "a negative weight and a large cell was trusted" |
| the bits set are one residue short | ten suites, the values they compare having lost a residue |
| the cache keeps the least cell across a drop | `test_the_least_cell_goes_with_the_cache`: "the least cell survived the cache it was kept in"; and `test_a_dead_cell_anywhere_is_found` |

The mutant that reads only the first cell of each stored row passed the
first version of these tests. The cell they killed in a sparse table was the
first of its row, so a scan of first cells found it. A packed row's cells
are positions in a dictionary other rows share, so killing the last cell of
a row is not enough either: the same value may be some other row's first.
`kill_a_stored_cell` now picks a value that no row of the dictionary uses
for residue 0, and the mutant fails.

One mutant is NOT caught and is recorded as such. The shortcut is refused
for a length the model has no slot for, where the weights would be read from
depths the tables do not have. `beam_live_acquire` builds a frontier for
such a length rather than trusting its callers, and no caller passes one;
with the refusal removed all 490 tests pass.

Also not established by a test: that the bound is tight. A table with a
finite least cell and weights that keep it finite has no dead edge, which is
the direction the frontier relies on. The converse is not claimed, and a
model on which the decision is no is listed by its weights exactly as
before.

A checked build holds each layer listed this way to the weights
(`BEAM_INVARIANT` in `trim_frontier`). `test_a_wrong_least_cell_is_caught`
tells the cache that a model with dead states has none: an unchecked build
must then fail its self-check with "an edge bit is not the weight", and a
checked build must abort from the first layer whose weights say otherwise,
naming the least cell and `liveness.c`.

Object code, compiled with the same flags before and after: 75 of the
library's 78 objects have identical code and read-only data. In `liveness.o`
`trim_frontier` changed and `beam_live_edges_all_finite` is new. In
`row_home.o` `beam_rows_least_cell` is new and `beam_row_lin_install` differs
by the displacements to its own outlined loops and the padding between them.
In `live_cache.o` the two functions that read and publish the least cell are
new, and `beam_live_cache_publish` and `beam_live_cache_homes_publish` differ
by one constant, the size of the cache's struct, 40 bytes before and 56
after.

Results: 22,386 values on nine models and 18,000 seeded samples dump to a
file identical to the previous commit's.

One timing was looked into rather than averaged away. A repeated
`path_count()` on a 5,000-sequence amino-acid model at order 4, one thread,
frontiers cached, runs none of the code changed here and is about 5% slower:
1.08 to 1.12 s before, 1.12 to 1.18 s after, in six rounds of seven. The
previous commit rebuilt with 320 bytes of padding appended to `liveness.c`
puts `beam_model_path_count._omp_fn.0` at the address it has after this
change and alters nothing else; it takes 1.15 to 1.22 s. The difference is
where the loop landed in the shared object.

Under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer
`test_frontier_edges` reports nothing in a checked build or an unchecked
one, and neither do `test_live_alias` and `test_rows_view`.
`make checked`: 490 tests, 490 passed, no invariant reported.
The Python suite: 1243 passed, 2 skipped.
Under ThreadSanitizer with Archer (`make tsan`, `tools/qa/run c --tsan`):
38 suites, 0 with races.

Previous version kept as `c_cases.preedges.txt`.

# Why the C test inventory was re-recorded for the depth census's walk

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_depth_occupancy_reads_a_bitmap_as_it_reads_thawed_counts   (test_model)

`beam_model_depth_occupancy` read frozen counts by asking
`beam_frozen_row_id(f, k)` for every row `k` in turn. On a table that names
its rows with a bitmap that function counts set bits from the first word, so
the loop was quadratic in the table: `metadata()` on a model with 2.4 million
rows a direction took 95.9 s, and 0.00 s with `lengths=False`. It now walks
the table once with the cursor and takes 0.03 s. The dictionary it returns
is the same: a hash over the whole of it is unchanged on that model.

The two existing tests of this function build three-sequence models, whose
frozen counts take the list of row ids, so the bitmap had never been read
by a test. The new one builds a model dense enough to take the bitmap,
checks that it did, and compares the census from the frozen counts with the
census after thawing, which a different loop computes. It passes before the
change and after it. With the walk made to read the next row's mask it
fails ("cells per depth differ between the forms").

`make test` and `make checked`: 491 tests, 491 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped.

Previous version kept as `c_cases.preoccupancy.txt`.

# Why the C test inventory was re-recorded for the comparison-free mask

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_exp_is_its_scalar_definition_in_every_lane   (test_vtrig)

`vm_exp8` and the real-order sweep's edge body each decide one thing per
lane with a vector comparison (`x < lim`, `raw > 0`). In every CPU-specific
copy of those functions the compiler was making that decision one lane at a
time: sixteen `vcomisd`, twenty-four conditional moves and eight `vpextrq`
per eight-lane step, in the AVX2 copy and the AVX-512 copy alike, while the
arithmetic around them ran at full width. `vm_lt` (beam/vmath.h) now reads
the decision off the sign of the difference with integer operations; the
copies contain no scalar comparison.

No number moves. The gate's 58 math values and 78 numeric keys are compared
bit for bit and pass with nothing re-recorded. The new test holds the vector
code to its scalar definition -- the same operations in the same order with
the two decisions written as comparisons -- over 20,000 inputs and the cases
a comparison could get wrong: either side of the flush and the flush itself,
both zeros, both infinities, and NaN with either sign. It passes on the old
code and on the new. With the NaN mask left out of `vm_lt` it fails
("exp(-nan): got 0, the definition gives -nan"): a negative NaN has its sign
bit set and would be flushed to zero, where `<` leaves it NaN.

Wall seconds, 5,000-sequence amino-acid model at order 4, eight threads,
fresh process per call, the smallest of four alternating runs:

    log_mellin(0.5)        10.62 ->  8.67
    log_mellin_many(8)     11.05 ->  8.78
    hill_profile(5)        13.89 -> 11.49
    surprisal_moments      16.49 -> 14.32
    surprisal_by_depth     20.67 -> 17.85

`make test` and `make checked`: 492 tests, 492 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped.

Previous version kept as `c_cases.prevlt.txt`.

# Why the C test inventory was re-recorded for the homes in ten more analytics

Re-recorded 2026-11-28. Two lines added, none removed or renamed:

    + test_the_mellin_and_moment_analytics_resolve_the_homes               (test_rows_view)
    + test_the_mellin_and_moment_answers_are_the_ones_read_without_them    (test_rows_view)

Entropy, the Hill numbers, the path count, the surprisal range and sampling
read rows through the homes kept in the model's cache. Ten other analytics
that run one sweep per length over the same tables did not, and found every
row by walking the hierarchy: `log_mellin`, `log_mellin_many`,
`log_mellin_complex`, `log_mellin_line`, `surprisal_tilt`,
`surprisal_moments`, `length_derivatives`, `length_marginals`,
`surprisal_by_depth` and `accumulator_max`. Each now takes `beam_rows_view`
where it starts, after its argument checks.

The first test asks each of the ten, one at a time on a model whose cache is
empty, and requires the homes to be in the cache afterwards; before the
change all ten fail it. The second compares each one's answer, byte for
byte, with the same call made under a budget that leaves the cache no room
for the homes, which is the path every one of them took before, and asserts
which path each run was on. The line sweep needs megabytes of scratch on any
model, more than four times the homes of the models this file already had,
so it is compared on two longer ones. With one analytic made to compute
something else on the homed path the second test fails for that analytic on
both models.

Results: the gate's 58 math values and 78 numeric keys pass bit for bit with
nothing re-recorded.

Wall seconds, eight threads, fresh process per call, smallest of three
alternating runs:

                          aa order 4, 5,000 seqs    nt order 6, 2,000 seqs
    log_mellin(0.5)          8.09 ->  8.31            1.95 -> 1.60
    cgf_jet(0.5)             4.10 ->  3.76            0.94 -> 0.71
    surprisal_moments       14.01 -> 13.32            2.97 -> 2.50
    length_marginals         4.35 ->  4.03            1.01 -> 0.76
    surprisal_by_depth      17.09 -> 16.06            5.83 -> 3.76
    accumulator_max          1.71 ->  1.41            0.54 -> 0.32

The first amino-acid line is within the spread of its own runs (8.09 to 8.72
before, 8.31 to 8.4 after): no change there. Each call that resolves the
homes holds them in the cache afterwards, 40 MB on the amino-acid model and
21 MB on the nucleotide one, counted against the cache's bound as before.

`make test` and `make checked`: 494 tests, 494 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped.

Previous version kept as `c_cases.previewall.txt`.

# Why the C test inventory was re-recorded for the frontier's shared layers

Re-recorded 2026-11-28. Three lines added, none removed or renamed:

    + test_layers_with_the_same_lists_share_one_copy              (test_live_alias)
    + test_a_list_is_shared_exactly_when_it_is_the_same_list      (test_live_alias)
    + test_the_byte_count_counts_a_shared_list_once               (test_live_alias)

A frontier keeps, for each layer of a length, the states reached, their edge
bits and a membership mask. A state holds the last `order` residues, so
from layer `order` on every layer reaches the same states, and where no
edge is dead -- every model under the hierarchical prior -- carries the same
bits and the same mask. Each layer of each length held its own copy. The
cache for one model's lengths was 402.6 MB on an amino-acid model at order 4
and 213.9 MB on a nucleotide model at order 6, whatever the model's own
size: 13 MB and 994 MB amino-acid models held the same 402.6 MB.

`live_share_equal_layers` (dp/liveness.c) runs once a frontier is complete
and, for each of the four kinds of list, points a layer at the layer before
it when the two have the same contents. The decision is made by comparing
the lists, so nothing about the model has to hold for it to be right, and a
layer that differs keeps its own. `beam_live_free` and `live_bytes` treat
"is the pointer before it" as "not mine", the way they already treat
`live[i] == reached[i]`. Readers only read through these pointers.

Bytes the cache holds after a path count over every length:

    aa order 4,  5,000 sequences      402.6 MB ->  73.3 MB
    aa order 4,  foundation           402.6 MB ->  73.3 MB
    nt order 6,  2,000 sequences      213.9 MB ->  31.8 MB

Peak resident memory a call adds in a fresh process, eight threads:

                          aa order 4, 5,000 seqs    nt order 6, 2,000 seqs
    path_count()              431 ->  255 MB           217 ->  70 MB
    entropy()                 688 ->  358 MB           235 ->  94 MB
    hill_number(2)            662 ->  333 MB
    surprisal_range()         654 ->  344 MB
    log_mellin(0.5)           455 ->  253 MB
    spectrum(bins=1024)      1699 -> 1370 MB
    sample(5000)              514 ->  519 MB           199 -> 199 MB

Times are unchanged: each of the ten calls timed is within 1% of itself
before, in three alternating runs, except the two sub-second path counts
(0.31 against 0.33 s and 0.11 against 0.10 s). No number moves: the gate's
math values and numeric keys pass bit for bit with nothing re-recorded.

The first test fails before the change with eighteen equal lists held twice
on its model. The second runs on the model with dead states, where one
layer's bits and mask differ from its neighbours' and the next layer
reaches fewer states, and requires a pointer to be shared exactly when the
contents agree; with the edge bits shared on their count alone it fails, and
so does the existing self-check ("an edge bit is not the weight"). The third
recomputes what the lists the cache owns occupy and requires the reported
bytes to stop charging for the shared ones. With a shared list freed by
every layer that points at it, AddressSanitizer reports the double free in
`beam_live_free`; as committed, `test_live_alias` and `test_rows_view`
report nothing under AddressSanitizer, UndefinedBehaviorSanitizer and
LeakSanitizer.

`make test` and `make checked`: 497 tests, 497 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped.

Previous version kept as `c_cases.preshare.txt`.

# Why the C test inventory was re-recorded for the operand read as it stands

Re-recorded 2026-11-28. Two lines added, none removed or renamed:

    + test_an_operand_is_left_frozen_and_no_larger               (test_model)
    + test_a_frozen_operand_gives_what_a_thawed_one_gives        (test_model)

`beam_model_add`, `beam_model_subtract` and `beam_model_posterior` take the
other model as `const` and cast that away to thaw its counts, which they
then left thawed. A finished model holds its counts frozen at a fraction of
their thawed size, so any model that had been an operand went on holding the
thawed table. `copy()` makes its source one: the foundation model went from
994 MB to 1,783 MB the first time it was copied or tempered, for good.

The three loops walk the operand's rows in ascending order. `BeamCountWalk`
(frozen_counts.h, defined in model/freeze.c) is that walk: through
`beam_cnt_row` when the counts are mutable, as before, and through the
frozen cursor when they are frozen, which yields the same rows in the same
order with the same cells. The operand is no longer thawed or written.

On the foundation model, `copy()`: the source stays at 994 MB (was 1,783 MB
afterwards), and the peak the call adds falls from 3,521 MB to 2,732 MB.
`tempered(2.0)`: 3,523 MB to 2,733 MB. Times are unchanged (44.7 against
43.7 s, 45.5 against 44.5 s).

The first test runs each operation against a finished model and requires
it to come back frozen and reporting the same bytes; before the change all
three left it thawed at twenty times its size (35,811 to 708,604 bytes).
The second runs each operation twice from identical operands, once with
the other model frozen and once with it thawed first -- the only form the
loops used to read -- and compares the strengths, the partition functions,
the length prior, ten scores and the per-depth census bitwise. With every
frozen cell doubled as it is decoded, `add` and `subtract` fail it
(`posterior` normalises each row and is rightly indifferent); with the last
frozen row dropped all three fail.

`make test` and `make checked`: 499 tests, 499 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped. The
gate passes with nothing else re-recorded.

Previous version kept as `c_cases.prewalk.txt`.

# Why the C test inventory was re-recorded for the copy's carried strengths

Re-recorded 2026-11-28. Three lines added, none removed or renamed:

    + test_a_copy_is_finalized_under_its_sources_strengths     (test_model)
    + test_a_copy_is_the_model_add_then_finalize_builds        (test_model)
    + test_only_a_copy_takes_its_sources_strengths             (test_model)

`copy()` adds its source into an empty model of the same configuration and
finalizes it. The finalize estimated the prior strengths again, from counts
that are exactly the source's and for which the source already holds the
estimates; on the foundation model that estimation is 38 of the copy's 45
seconds. `beam_model_add_finalized` (model/algebra.c) is the add and the
finalize as one step, and when the target holds nothing and both models
estimate, it finalizes under the source's strengths and puts the auto flags
back -- as `beam_model_load` has done since 2026-09-30 for a file written by
a finalized model, and for the same reason. The Python `add` binding calls
it, so `copy()`, and `tempered()`, `merged()`, `with_prior()` and
`without()` through it, need no change of their own.

Wall seconds and the digest of the result (configuration and strengths,
3,300 scores, every length's partition function, the length distribution,
the counters), before and after:

                              copy()             tempered(2.0)       digests
    foundation (994 MB)       45.2 ->  6.8 s     44.8 -> 7.8 s       unchanged
    aa order 4, 5,000 seqs     0.8 ->  0.3 s      1.2 -> 0.7 s       unchanged
    nt order 6, 2,000 seqs     0.8 ->  0.2 s      1.0 -> 0.3 s       unchanged

In each case the copy's digest is also the source's.

ONE THING THIS CAN CHANGE, and only across machines. A model loaded from a
file carries the strengths estimated where the file was written. The old
copy re-estimated them on the machine at hand, which gives the same doubles
on the same libm and may differ in the last digits on another; the copy now
has the source's strengths exactly. On the foundation model, written on
another machine, the two agree anyway (the digests above).

The first test overwrites the source's strengths after its finalize, which
no real model's are, and requires the copy to come out with the overwritten
values and still flagged as estimated; with the function written as the
plain two calls it fails ("the copy derived strengths of its own"). The
second requires the copy to be, bitwise, the model the two separate calls
build, and its source. The third takes the three cases that are not copies
-- a target that already holds something, a target given its own strengths,
a source whose strengths were given -- and requires each to come out as the
two calls leave it; it fails when the emptiness test is dropped and when a
given strength is carried as if it were an estimate.

`make test` and `make checked`: 502 tests, 502 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped. The
gate passes with nothing else re-recorded.

Previous version kept as `c_cases.precopy.txt`.

# Why the C test inventory was re-recorded for the by-layer sweep's scratch

Re-recorded 2026-11-28. Two lines added, none removed or renamed:

    + test_a_by_layer_sweep_reads_through_the_cached_homes             (test_rows_view)
    + test_by_layer_masses_are_the_ones_the_private_scratch_gave       (test_rows_view)

`beam_model_log_partition_by_layer` runs one sweep of one length, and for it
resolved every row's home into a private copy and exponentiated every stored
row into a linear copy the size of the tables, then dropped both. Python's
`log_pseq_by_position` calls it once per scored sequence. On the foundation
model that was 913 MB added for a 0.2-second call, every call.

It now starts from the homes the cache keeps, as every other whole-model
reader does, and makes the linear copy only when the copy has no more cells
than the sweep has edges (`beam_row_lin_repays`); otherwise the sweep
exponentiates what it reads. Every factor comes from `beam_lin_cell` either
way, so the masses cannot differ.

A digest of every length's layer masses and of 40 `log_pseq_by_position`
results is unchanged on all three models. Measured while another job was
loading the machine, so the times are indicative; the memory is not
affected by that:

                             every length     40 by-position    peak added
    foundation (994 MB)      9.24 -> 3.48 s   12.72 -> 4.21 s   913 -> 46 MB
    aa order 4, 5,000 seqs   1.71 -> 0.75 s    2.43 -> 0.86 s    57 -> 57 MB
    nt order 6, 2,000 seqs   2.14 -> 0.49 s    1.04 -> 0.02 s    30 -> 31 MB

The first test requires the homes to be in the cache after a by-layer call
and the model itself to carry no scratch; it fails before the change. The
second compares every length's masses, byte for byte, with what the
function did before -- a private view with its own homes and the full linear
copy -- on three models, and requires the lengths to go both ways (46 with
the copy, 15 without). Both suites report nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer.

`make test` and `make checked`: 504 tests, 504 passed. The Python suite:
1243 passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped. The
gate passes with nothing else re-recorded.

Previous version kept as `c_cases.prebylayer.txt`.

# Why the Python test inventory was re-recorded for the profile's one sweep

Re-recorded 2026-11-28. Two lines added, none removed or renamed:

    + tests/suites/math/test_mellin.py::test_diversity_profile_is_the_four_separate_calls
    + tests/suites/math/test_mellin.py::test_diversity_profile_sweeps_for_the_entropy_once

`diversity_profile()` returned `D1` from `hill_number(1.0)` and the entropy
from `entropy()`. At order 1 `beam_model_hill_number` is the entropy sweep
followed by `exp`, so the profile ran the model's most expensive sweep
twice to report a number and its exponential. It now runs it once and takes
`D1 = exp(H)` in Python, saturating to `inf` where Python's `exp` would
raise, as the C side's does.

That is the same double. CPython's `math.exp` is the C library's `exp`:
over 2,000,000 arguments between -745 and 709 the two agree bit for bit
here, and so do glibc's two versioned `exp` symbols over 20,000,000, which
is the case of an interpreter built against an older glibc than the
extension. On the two models measured all four entries are unchanged to the
bit, and the gate's `diversity_profile` math value passes with nothing
re-recorded.

Wall seconds, eight threads, frontiers cached, smallest of three (the
machine was busy with another job): 12.85 -> 6.38 on the 5,000-sequence
amino-acid model, 2.31 -> 1.51 on the 2,000-sequence nucleotide one. What is
removed is one of the call's three sweeps.

The first test requires each entry to be, to the bit, what its own method
returns; it passes before and after. The second counts the calls that reach
the C entropy sweep -- `entropy`, or `hill_number` at order 1 -- and requires
exactly one; before the change there were two.

The Python suite: 1245 passed, 2 skipped. `make test` and `make checked`:
504 tests, 504 passed. `verification/tests`: 131 passed, 5 skipped. The
extension is byte-identical to the previous commit's.

Previous version kept as `pytest_cases.preprofile.txt`.

# Why the C test inventory was re-recorded for the expected counts' layout

Re-recorded 2026-11-28. Three lines added, one removed, two renamed:

    + test_every_cell_is_the_sum_the_serial_sweep_makes                (test_expected_counts_cells)
    + test_the_answer_does_not_depend_on_the_thread_count              (test_expected_counts_cells)
    + test_a_row_no_mass_reaches_is_left_out                           (test_expected_counts_cells)
    - test_the_doubling_paths_refuse_too                               (test_expected_counts_budget)
    + test_the_call_holds_the_answer_and_one_field_and_nothing_else    (test_expected_counts_budget)
    ~ test_the_accumulators_refuse_and_say_it_was_the_budget
        -> test_the_answer_is_refused_and_says_it_was_the_budget       (test_expected_counts_budget)
    ~ test_the_sweep_and_the_accumulators_share_one_budget
        -> test_the_sweep_and_the_answer_share_one_budget              (test_expected_counts_budget)

`beam_model_expected_counts` added every edge's posterior into two hash maps
keyed by table row, serially, with two probes per edge, and copied the maps
out sorted at the end. The maps existed because the rows of the answer were
taken to be a property of the corpus. Under the hierarchical prior they are a
property of the model's shape -- `R^min(depth, order)` rows per depth, which
`test_expected_counts_budget.c` had already written down as `reachable_rows`
-- so the two blocks are now allocated at that size before the sweep starts
and the sweep adds straight into them. A context's place among its depth's
rows is its real digits read in base `R`.

Within one length every cell an edge settles receives exactly one edge, so a
layer's edges can be added in any order and the layer is swept in parallel,
by the state's low digits, so that a thread owns every row it writes. The
lengths are still taken in ascending order and the sink is still summed
serially over states, so every cell receives the terms it always did in the
order it always did.

That is what the new suite holds it to. Its reference is the old serial
sweep written into a table the shape of the model's own, addressing every
cell through `beam_row` and `beam_ctx_backward_counts_from_state`; the
library's answer has to be the reference's row for row and bit for bit, over
both alphabets, for one length below, at and above the order and for the
pooled answer. All three tests pass on the code before the change, which is
what shows the reference to be the old function. A row that no mass reaches
(every edge through it underflows to zero) was never created by the maps and
is left out of the new blocks; the third test builds a model where some of
the rows the trellis can form are like that, and requires that there be some.

The removed test pinned that a map's doubling was charged; nothing doubles
now. What replaces it is stronger: the call holds its answer and the
backward field of one length and nothing else, to the byte, a budget of
exactly that admits the call and one byte less refuses it. Before the change
the same call held 2,134,004 bytes against 1,446,000. Making the figure
exact exposed one allocation that had never been charged, the backward
field's table of layer pointers (104 bytes here), which the slack in the
maps' figure had been covering; `beam_fb_alloc` charges it now.

Seven deliberate breakages each fail a test: the backward context packed
nearest-first; the forward row ignoring the state's oldest residue; rows of
zeros kept; lengths taken in descending order; the sink summed in descending
state order; the answer not charged; the pointer table not charged.

Digests of both blocks, the pooled answer unless a length is given, are
unchanged on every model tried, here and on a 24-core AVX-512 machine with
an older compiler and libm (the cluster node; gcc 11.5, glibc 2.34). Wall seconds and
peak resident memory added by the call, eight threads here:

                                       seconds          peak added      held by the C call
    foundation (994 MB)             122.8 -> 12.4    2,012 -> 1,800 MB   2,017 -> 1,229 MB
    aa order 4, 5,000 seqs          117.3 -> 12.2    2,012 -> 1,800 MB   2,017 -> 1,229 MB
    aa order 4, one length (15)       5.5 ->  1.0      993 ->   863 MB     997 ->   611 MB
    nt order 6, 2,000 seqs           13.9 ->  3.9      153 ->   122 MB     156 ->    96 MB
    foundation, cluster, 24 threads  75.8 ->  5.6    2,006 -> 1,793 MB

What is left of the peak is the Python side's copy of the answer while the C
blocks are handed over.

Both suites report nothing under AddressSanitizer, UndefinedBehaviorSanitizer
and LeakSanitizer with the invariants on, and the race detector reports
nothing over the 39 suites it runs.

`make test` and `make checked`: 507 tests, 507 passed, here and on the cluster node. The
Python suite: 1245 passed, 2 skipped. `verification/tests`: 131 passed, 5
skipped. The gate passes with nothing else re-recorded.

Previous version kept as `c_cases.preexpected.txt`.

# Why the C test inventory was re-recorded for the jets a model remembers

Re-recorded 2026-11-28. Seven lines added, none removed or renamed:

    + test_a_jet_does_not_depend_on_the_order_carried_or_the_threads   (test_jet_memo)
    + test_every_answer_is_the_one_computed_with_nothing_remembered    (test_jet_memo)
    + test_a_remembered_jet_is_answered_without_a_sweep                (test_jet_memo)
    + test_a_changed_model_forgets_its_jets                            (test_jet_memo)
    + test_the_jets_a_model_keeps_are_bounded                          (test_jet_memo)
    + test_a_tilt_remembered_for_some_lengths_is_completed             (test_jet_memo)
    + test_readers_on_several_threads_get_the_same_answers             (test_jet_memo)

Four C entry points start by running `jet_sweep` once per length at a tilt:
`beam_model_surprisal_tilt`, `beam_model_surprisal_moments`,
`beam_model_length_derivatives` and `beam_model_length_marginals`. In Python
that is ten methods -- `cgf_jet`, `saddlepoint`, `surprisal_moments`,
`surprisal_cumulants`, `surprisal_stats`, `length_moments`,
`length_marginals`, `surprisal_distribution`, `surprisal_pdf`,
`surprisal_cdf` -- and each call swept every length again, at the same tilt,
for the same numbers. A table of summaries at tilt 1 ran the same sweep nine
times.

The four loops are now one, `beam_length_jets` (dp/jet.c), and the jets it
sweeps are kept in the model's cache (memory/live_cache.c) with the frontiers
and the rows' homes: the sixteen tilts asked about most recently, a few
kilobytes each, counted against the same bound and released by the same drop
when the model changes. A call copies out the lengths the model holds, sweeps
the rest and remembers them.

A remembered jet is the jet the call would have computed, because a jet is a
function of the model, the length, the tilt and the order and of nothing
else. The first test pins the two parts of that which are not obvious: the
bits do not move with the thread count, and the moments up to order `j` are
the same bits whether the sweep carried `j` of them or more, so a jet
remembered at order 4 answers a call at order 2. It passes before the change.
So does the second, which requires every answer of all four entry points and
of the cumulants, called twice in two different sequences on a warm model, to
be byte for byte the answer computed with the cache dropped before every
call; and the last, which has four threads race to remember the same jets.

The other four fail before the change. A tilt already swept answers under a
budget one byte too small for any sweep, including at a lower order than the
one remembered, while a tilt not yet swept is refused under it. A model that
has more sequences added gives what a model built in one step gives, and
holds no jets after the change. Asked about forty-eight tilts it keeps
sixteen, the last one asked among them and the first one not. And an entry
that holds only some lengths is completed by sweeping the others, whose slots
the test fills with a value no sweep returns.

Eight deliberate breakages each fail a test: any tilt answering any tilt; a
lower order answering a higher; a higher-order entry read at the lower
order's stride; lengths not swept read as held; nothing remembered; a full
memory taking no new tilt; the newest tilt being the one replaced; the log
mass not remembered.

One thing other than speed changes. A call whose jets are all remembered no
longer needs a sweep's memory, so under a budget too small for a sweep it now
answers where it was refused. One Python test met that:
`test_a_refusal_can_be_repeated_without_growing[cgf_jet]` lowers the budget
and requires fifty refusals, on a model the tests before it had already asked
for the same tilt, and it was answered. The test now calls `drop_caches()`
first, since a refusal needs a model that has not swept the tilt; its name
and the other six of its cases are unchanged.

Digests of every result of fourteen Python calls made in sequence in one
process are unchanged on both models, here and on the cluster node (24 threads, gcc
11.5, glibc 2.34). Wall seconds, eight threads here, 5,000-sequence
amino-acid model; the nucleotide model and the cluster node move in the same proportion:

    surprisal_stats                14.0 -> 14.2     (first call at the tilt)
    surprisal_cumulants            14.5 ->  8.7
    surprisal_moments              14.2 ->  8.7
    length_moments                 14.2 ->  8.7
    length_marginals                4.4 ->  0.25
    surprisal_distribution          4.1 ->  0.26
    surprisal_pdf                   4.1 ->  0.23
    surprisal_cdf                   4.1 ->  0.26
    cgf_jet(0)                      3.9 ->  0.00
    saddlepoint, first              49.1 -> 45.3
    saddlepoint, second             45.1 -> 33.2
    all fourteen                   205.9 -> 153.6

What is left of the moments is their other sweep, the length weights
(`beam_mellin_terms`), which is not remembered yet.

The suite reports nothing under AddressSanitizer, UndefinedBehaviorSanitizer
and LeakSanitizer with the invariants on, and the race detector reports
nothing over the 40 suites it runs.

`make test` and `make checked`: 514 tests, 514 passed, here and on the cluster node. The
Python suite: 1245 passed, 2 skipped. `verification/tests`: 131 passed, 5
skipped. The gate passes with nothing else re-recorded.

Previous version kept as `c_cases.prejets.txt`.

# Why the C test inventory was re-recorded for the length weights a model remembers

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_remembered_length_weights_are_answered_without_a_sweep      (test_jet_memo)

The moments, the cumulants, the per-length moments and the per-depth profile
each run two sweeps of every length: the jets, which the previous section
made the model remember, and the length weights they mix their lengths by
(`beam_mellin_terms`), each length's tilted mass from the real-order sweep.
`beam_model_log_mellin` and `beam_model_log_mellin_many` are that second
sweep and nothing else. It was run again on every call.

The model now keeps the weights of the sixteen tilts asked about most
recently, beside the jets and on the same terms: a vector of one double per
length, counted against the cache's bound, released when the model changes.
A call reads the tilts the model holds and sweeps only the others, together.
They are kept apart from the jets, with their own room, because the two come
from different sweeps -- the jet's log mass and this one are not the same
arithmetic -- and so that a profile over many orders does not push the jets
out.

That a tilt swept in different company comes out the same to the bit is what
makes this sound, and it is not new: it is the contract of
`beam_model_log_mellin_many`, pinned by `test_mellin_many.c`.

## The tests that hold one sweep to another had to be made to sweep

Remembering a sweep empties any test that compares two calls on one model:
the second is answered from the first, and the comparison is of a number
with itself. Every such test was found and now forgets in between. This is
the part of the change that could have gone wrong silently, so it is listed:

    test_mellin_many.c    test_every_order_is_its_single_order_value_bitwise
                          test_the_company_an_order_keeps_does_not_change_it
                          test_threads_and_budget_do_not_change_an_order
                          test_it_refuses_only_where_one_order_would_not_fit
    test_hill_profile.py  test_log_mellin_many_is_log_mellin_bit_for_bit
                          test_no_schedule_and_no_company_moves_a_bit
    test_memory_budget.py every test, through a fixture that drops the shared
                          model's caches first, and
                          test_a_reduced_budget_changes_no_answer between its
                          two rounds

The C tests use a new hook, `beam_live_cache_forget_sweeps`, which clears the
jets and the weights and keeps the frontiers, so that the budgets those tests
set are still the sweep's alone. The Python tests call `drop_caches()` and
then one `entropy()` to put the frontiers back. The last of these,
`test_a_reduced_budget_changes_no_answer`, had been answering its second
round from its first, for the calls built on jets, since the previous commit;
the suite stayed green, which is exactly why it was looked for.

With the forgetting in place a deliberate breakage shows they bite: scaling
every weight swept in a batch of more than one order by 1 + 1e-13 fails three
of the four `test_mellin_many.c` tests. Without it they would have passed.

The other tests that call these functions were read one by one and need
nothing: they compare an answer with an independent reference, or drop the
whole cache already (`test_rows_view.c`, and the out-of-memory test in
`test_model.c`).

## What is pinned, and measured

The new test fails before the change. After the moments at a tilt, the
cumulants and the per-length moments there, and the transform at two tilts
the model has swept, all answer under a budget one byte too small for any
sweep, with the bits a fresh model gives; a transform asked for a held tilt
and a new one together is refused, and so is the new one alone. The existing
tests were extended: the every-answer comparison now includes the transform
for one order and for three and the per-depth profile; a changed model must
hold neither jets nor weights; and of forty-eight tilts' weights sixteen are
kept, the last asked among them and the first not.

Six deliberate breakages each fail a test: the one above; any tilt's weights
answering any tilt; nothing remembered; swept orders put back in the wrong
place; weights remembered under another order of the batch; forgetting that
leaves the weights.

Digests of fourteen Python calls made in sequence in one process are
unchanged on both models, here and on the cluster node. Wall seconds, eight threads here,
5,000-sequence amino-acid model, before either change, with the jets
remembered, and with both:

    surprisal_stats                14.0   14.2   14.1    (first at the tilt)
    surprisal_cumulants            14.5    8.7    0.00
    surprisal_moments              14.2    8.7    0.00
    length_moments                 14.2    8.7    0.00
    surprisal_moments(q=2, to 6)   16.2   15.9    7.1    (after stats at q=2)
    all fourteen                  205.9  153.6  118.3
    all fourteen, cluster, 24 thr 125.7   87.8   79.1

Both suites report nothing under AddressSanitizer, UndefinedBehaviorSanitizer
and LeakSanitizer with the invariants on, and the race detector reports
nothing over the 40 suites it runs.

`make test` and `make checked`: 515 tests, 515 passed, here and on the cluster node. The
Python suite: 1245 passed, 2 skipped. `verification/tests`: 131 passed, 5
skipped. The gate passes with nothing else re-recorded.

Previous version kept as `c_cases.preweights.txt`.

# Why the C test inventory was re-recorded for the thaw's reserved partitions

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_a_thaw_allocates_each_partition_once_at_its_size            (test_model)

A model on disk holds its counts frozen, and loading it expands one count
table per direction to smooth from. `beam_frozen_thaw` inserted the rows one
at a time into partitions that started at eight rows and doubled, copying
what they held at every doubling, and then copied each partition once more to
trim the slack. The frozen form knows its rows, and its cursor walks their
ids without decoding a value, so the thaw now counts the rows of each
partition first and reserves it at that size. Nothing grows and the trim has
nothing to do.

The test sums what the thaw asks the allocator for, through the `malloc`
wrapper `test_model.c` already links, and requires it to be the table, its
directory and small change: before the change it asked for 1,155,880 bytes to
build a table of 318,488. It also requires the table to be the one row-by-row
insertion builds -- the same rows in the same slots, bit for bit -- which it
is before and after. Counting only every other row, and reserving half as
much again, each fail it.

On the foundation model the two tables come out with unchanged digests, and
thawing them takes 0.30 s each where it took 0.68 and 0.70; a load goes from
6.4 s to 5.6 s (eight threads). `test_model`, `test_frozen_counts` and
`test_lazy_thaw` report nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer.

`make test` and `make checked`: 516 tests, 516 passed. The Python suite: 1245
passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped. The gate
passes with nothing else re-recorded.

Previous version kept as `c_cases.prethaw.txt`.

# Why the C test inventory was re-recorded for the blend of a depth's rows

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_finalized_tables_do_not_depend_on_the_thread_count          (test_model)

Smoothing a direction (`finalize_sparse_hier`) goes depth by depth: it sums
the depth's observed rows into the lower levels, solves those bottom-up, and
then blends every observed top row with its parent, a logarithm and an
exponential per positive cell. On the foundation model that last loop is 2.6
million rows per direction and was the largest single-threaded piece of a
load.

The rows of a depth are now blended at once. Their places are still handed
out serially and in destination order, because a slot is the next free one
and that order is the table's layout; the table is reserved at its final size
before the first depth, so no place moves afterwards. Each row is then
written from its own counts and its parent, which the solve has finished,
into its own place. Nothing about a row's arithmetic changed and no row
depends on another.

A digest of every row of both finalized tables, read back through
`beam_lp_row`, with every `log_z` and `log_pi`, is unchanged on the
foundation model and on the two small ones, at three, eight and twenty-four
threads, here and on the cluster node -- and is the same number on both machines.

The new test builds one model at one, four and seven threads and requires
every row of every depth in both directions, the strengths and the partition
functions to be the same bytes. It passes before the change; it is there for
what a parallel loop adds, a row written to another's place. Having one
thread write its rows to the next row's place fails it. A mistake that is
the same on every team cannot show in such a test and does not need to:
blending each row from its neighbour's counts fails 21 of the existing tests
that hold finalized cells to their definition.

Loading the foundation model, seconds, with the thaw change of the previous
section: 5.6 -> 5.0 here at eight threads; on the cluster node 5.6 -> 4.1 at eight
threads and 5.3 -> 3.7 at twenty-four for the two changes together.

`test_model`, `test_lazy_thaw` and `test_interning` report nothing under
AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer, and the race
detector reports nothing over the suites it runs, every one of which
finalizes a model.

`make test` and `make checked`: 517 tests, 517 passed, here and on the cluster node. The
Python suite: 1245 passed, 2 skipped. `verification/tests`: 131 passed, 5
skipped. The gate passes with nothing else re-recorded.

Previous version kept as `c_cases.preblend.txt`.

# Why the C test inventory was re-recorded for the evidence's shared row terms

Re-recorded 2026-11-28. One line added, none removed or renamed:

    + test_the_strengths_do_not_depend_on_sharing_a_rows_term          (test_model)

Building a model fits each level's prior strength by maximising the evidence,
which is evaluated about ninety times per level: a grid of sixty-one
strengths and a golden section inside the best cell. On real repertoires that
fit is 43% of a single-threaded build at 23 thousand sequences and 66% at 293
thousand.

The evidence is a term per observed row and a term per positive cell. A row's
term, `lnG(a) - lnG(n + a)`, depends on the row only through its total `n`,
and the totals repeat: the top level of the first repertoire is 66,757 rows
over 530 distinct totals, of the second 283,848 rows over 1,680. Each
evaluation computed the term again for every row. It now computes it once
per distinct total and reads it back for each row
(`evidence_index_totals`). What a row adds is the same double it added
before -- the same function of the same two numbers -- and the rows are
summed in the same order and the same chunks, so the evidence, the strength
fitted to it and every table after it are unchanged to the bit. The cells'
terms are left alone: their arguments are different for nearly every cell.

On the two repertoires the five strengths, the partition functions and a
digest of every finalized row are unchanged at one thread and at eight.
Finalize, best of three, seconds:

                               one thread        eight threads
    23,164 sequences          3.49 -> 3.08       1.26 -> 1.21
    293,183 sequences        10.20 -> 8.92       3.20 -> 2.96

The test builds one corpus each way, through a switch that exists for it
(`beam_finalize_share_row_terms`), with whole and with fractional weights,
and requires the strengths, the partition functions and every finalized row
to be the same bytes. No C test saw this before: indexing a row to the wrong
total passed all 517, and only one Python test
(`test_the_estimated_strengths_maximise_the_evidence`) failed. The new test
fails on that and on a term computed for the wrong total.

`test_model` reports nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer.

`make test` and `make checked`: 518 tests, 518 passed. The Python suite: 1245
passed, 2 skipped. `verification/tests`: 131 passed, 5 skipped. The gate
passes with nothing else re-recorded.

Previous version kept as `c_cases.preterms.txt`.

# Why one math value was re-recorded when `hypot` was taken out of the core

Re-recorded 2026-11-29. In `math_values.json`, one key of 58:

    o3/log_mellin_line     sha256 5f1bf095...  ->  cdad1599...

and in the C test inventory four lines added, none removed or renamed:

    + test_the_bits_are_the_root_of_the_summed_squares                 (test_modulus)
    + test_the_modulus_is_within_two_ulp                               (test_modulus)
    + test_squares_that_overflow_or_vanish_still_have_a_modulus        (test_modulus)
    + test_zeros_infinities_and_nan                                    (test_modulus)

## What was wrong

The gate has been red on the hosted runner since GitHub moved `ubuntu-latest`
to 26.04, on `o2/` and `o3/log_mellin_line`, on a tree that passes on the
machine the baseline was recorded on. A temporary workflow on a branch that
was never merged (`diag/gate-log-mellin-line`) found why.

The runner's image enables Ubuntu's package variants
(`APT::Architecture-Variants "amd64v3"`), so its `libc6 2.43-2ubuntu2.7` is
the x86-64-v3 build. It carries the same version string as the baseline
build and is a different library, compiled for a target that has a fused
multiply-add: its `hypot` is 536 bytes where the baseline's is 954, and the
baseline's has no fused multiply-add in it. `hypot` has no run-time
variants to choose between; what it does is settled when the library is
compiled. Both answers are within a unit in the last place, so neither is
wrong and they differ.

A trace printed the two sums a complex line sweep ends with and what was
made of them. Each model takes a modulus 128 times: once per length and
order, 120 in all, and once per order where the lengths are combined. On
the runner and on the recording machine the sums were the same bits at all
128, and `hypot` of them differed in the last place at ten -- nine of the
first kind and one of the second, in each model. Nothing before a `hypot`
differed. The same values came back on an AMD and on an Intel runner, with
the AVX-512 copies of the line kernel compiled out, and with either store
and either body of the kernel: none of those is the cause. The cluster node, on glibc
2.34, has an older `hypot` again and failed for the same reason.

## What changed

The core no longer calls `hypot`. `beam_modulus` (`beam/modulus.h`) is two
multiplies, an add and a square root, each of which IEEE 754 fixes the
result of, in a core compiled with contraction off. Outside a band well
inside where a square overflows or vanishes it scales both parts by a power
of two first, which is exact. Five call sites: the two per-length complex
sweeps (`dp/jet.c`), the two places the lengths are combined
(`math/mellin.c`), and the absolute sums of the cohort's contour
(`math/lgamma_ratio.c`).

It is within 1.13 units in the last place of the true modulus over 400,000
pairs spanning the doubles, against `hypotl`; `hypot` is within one.

## What moved, and by how much

With the switch the temporary workflow carried, the runner's values were
the recording machine's on every one of the 68 lines it compared, and the
runner's digest of `o3/log_mellin_line` was the one recorded here.

On the recording machine, of the 64 components compared -- the eight orders
of `log_mellin_line(1.0, 0.0, 0.25, 8)` and `log_mellin_complex` at the same
eight orders, real and imaginary, on both models -- three moved, each by
2.2e-16 absolute: two components of the line and one of the per-order
transform, all on the order-3 model. `o2/log_mellin_line` and both
`log_mellin_complex` keys are unchanged, as are the 78 numeric keys, the
saved-model bytes and the 416 quantities checked against enumeration.

## What is pinned

`test_modulus.c` holds four pairs taken from that trace to the values the
plain operations give, three of which the two library builds disagreed on;
with `hypot` back the first test fails on the recording machine at the third
pair. It holds 200,000 ordinary pairs to the root of their summed squares
bit for bit, the whole range to two units in the last place, and the
corners: squares that overflow or vanish, subnormals, zeros, infinities and
NaN. `verification/tests/test_libm_build_dependence.py` fails if a source
under `src/native` calls `hypot` or `cabs` again, and proves on synthetic
sources that it sees a call and not a mention.

Other libm functions can differ between builds the same way; none that the
gate hashes does on the builds seen so far. A value that must agree between
machines should not end in one.

`test_modulus` and `test_mellin_complex` report nothing under
AddressSanitizer and UndefinedBehaviorSanitizer with the invariants on.

`make test` and `make checked`: 522 tests, 522 passed. The Python suite: 1245
passed, 2 skipped. `verification/tests`: 136 passed, 2 skipped, the two that
need the race detector's build. The gate passes on the recording machine
with nothing else re-recorded.

Previous versions kept as `math_values.prehypot.json` and
`c_cases.prehypot.txt`.

# Why the C test inventory was re-recorded when a model came to keep one frontier

Re-recorded 2026-11-29. Eight lines added, none removed or renamed:

    + test_a_lengths_frontier_is_the_one_built_for_it                  (test_live_prefix)
    + test_it_is_so_whatever_the_longest_length_is_to_the_order        (test_live_prefix)
    + test_the_lengths_of_a_model_share_one_set_of_lists               (test_live_prefix)
    + test_a_short_length_asked_first_is_built_for_itself              (test_live_prefix)
    + test_a_model_with_a_dead_edge_shares_nothing_between_lengths     (test_live_prefix)
    + test_a_model_with_a_dead_tail_shares_nothing_between_lengths     (test_live_prefix)
    + test_a_cache_too_small_for_the_longest_still_answers             (test_live_prefix)
    + test_readers_on_several_threads_share_the_same_lists             (test_live_prefix)

## What changed

A sweep reads, for its length, which states each layer reaches, which of
them can finish, and which edges leave them (`BeamLive`). A model kept that
once per length. Under the prior no edge and no tail is dead, and then none
of it depends on the length: layer `i` reaches the states holding the last
`min(i, order)` residues, every one of them can finish, and every edge bit
is set, whether the sequence ends at layer `i` or forty layers on. Layer `i`
of one length's frontier is, list for list, layer `i` of every longer
length's.

So a model with no dead edge and no dead tail now keeps the frontier of its
longest length, and a shorter length's is the same arrays read as far as its
own last layer. Both conditions are decided from the tables in hand, by the
least cell the cache already keeps: the edges as before
(`beam_live_edges_all_finite`), and the tails by the same rounding argument
applied to a tail's sum of at most `order` terms. A model that fails either
keeps a frontier per length, as before.

The longest frontier is not built layer by layer either. A layer's lists
follow from the layer before and its edge bits, and every bit is set; one
layer past the order the lists are the layer before's, so every later layer
is that pointer again. The frontier of length `order + 1` is built and its
last layer repeated out. A length that stops at or before the order is
cheaper than that to build and is still built for itself when it is the
first asked.

Nothing a sweep reads has changed: the same states in the same order, the
same masks, the same bits. Every result is the same bits.

## What it saves

Measured on the cluster node, idle, the old and new builds run alternately, best of two
or three. The first call that needs every length's frontier (`path_count`
over all lengths), seconds, and the cache once an analytic has swept every
length, MB:

                                               1 thread       8 threads       cache
    amino acids, order 4, 5,000 sequences    2.94 -> 1.84   1.17 -> 0.33   73.3 -> 41.5
    nucleotides, order 6, 2,000 sequences                   0.55 -> 0.11   31.9 -> 21.6
    the foundation model, 24 threads                        1.24 -> 0.35   73.3 -> 41.5

Of the cache, the frontier lists were 33.3 MB and 10.5 MB on the two small
models and are 1.4 MB and 0.2 MB; what is left is the rows' homes. That is
with the lengths asked longest first, as every analytic asks them. A caller
that asks the short lengths first keeps theirs as well: 2.4 MB and 0.5 MB.
Building every length's frontier on one thread, here: 1.13 s -> 0.06 s and
0.53 s -> 0.01 s.

Eleven Python calls that read a frontier -- path counts and topology at
every length, two Hill numbers, the entropy, a Mellin transform, the
surprisal summary, the length marginals, 2,000 sampled sequences, a
spectrum, the twenty most probable sequences -- return the same digests
before and after on the amino-acid model, ten of them on the nucleotide one
and seven on the foundation, here and on the cluster node.

The first call on a fresh model, for one length, milliseconds on one thread
on the cluster node (amino acids, then nucleotides):

    length         2      3      4      5      12      20
    before      23.4   32.9   46.7   53.8    98.3   150.0
    after       23.3   33.0   46.9   54.3    83.0   116.6

    before       4.5    5.8    7.2    8.5    11.7    14.4
    after        4.7    6.0    7.5    8.7    11.0    11.7

## A timing that is not the change's

With everything cached, three calls came out slower in the new build on
the cluster node on one thread: topology at every length 1.10 -> 1.21 s, path counts
1.67 -> 1.74 s, `hill_number(0)` 1.37 -> 1.44 s, repeatably. None of their
code changed; they are the objects linked after `liveness.o`, which grew.
The new sources with forty bytes of padding appended to that file gave 1.10,
1.65 and 1.35 s -- the old times or better. Both builds compiled with
`-falign-functions=64` agreed on the second and third and swapped on the
first: 1.21 s for the OLD sources and 1.11 s for the new. These loops move by
up to a tenth with where the linker happens to put them, in either
direction, and a comparison of two builds measures that as well as
whatever was changed. The other calls agree within 1.5% at one thread. At
eight the largest differences are a Mellin transform (4.30 -> 4.48 s) and a
spectrum (10.05 -> 10.45 s); neither reads a frontier any differently, and
the old build's own spectrum took 10.45 s in an earlier batch.

## What is pinned

`test_live_prefix.c`. The first test holds what the cache hands out for
every length to the frontier built for that length from the weights
(`beam_live_build`) -- every count, list, mask and bit -- on a model in both
layouts, on one with dead states and on one with dead tails, asked for in
ascending, descending and mixed order, cold and warm. It passes before the
change; it is what the change must not break. The second does the same on
models whose longest length is below the order, at it, one past it and two
past it, where the repeating has its seams. The third fails before the
change: every layer of every length must be the very list the longest
length has, and the cache must report less than twice what that one
frontier occupies. The rest hold the edges of the rule: a short length asked
first, a dead edge, a dead tail, a cache too small for the longest
frontier, and readers on four threads.

Two existing tests encoded a copy per length and were changed.
`test_the_byte_count_counts_a_shared_list_once` now counts each distinct
list once across lengths as well as across layers.
`test_live_cache_respects_the_memory_bound` starved the cache at a budget
that now holds the one frontier whole; its budget went from 1 MB to 275 kB,
where the longest frontier (72 kB) does not fit the cap and a path-counting
sweep (0.26 MB) still fits the budget.

Twelve deliberate breakages each fail a test, or a sanitizer on these
tests: taking the prefix whatever the tails; a view that keeps the longest
length; a view not marked as borrowing (a use after free); charging a
borrowed set in full; building the longest frontier one length short; never
releasing it (a leak); admitting it past the bound; offering a declined one
again every time; never offering it again; repeating the lists one layer
short; not repeating the edge bits; building the shared lists for a short
length asked first. Three do not, and the test file says why: dropping the
edge half of the condition, which the tail half implies on every model that
can be built; and either one of taking the short frontier a layer early or
dropping the check that its last layer is the layer before, which guard
each other -- with both together three tests fail.

One existing test found a mistake on the way.
`test_a_wrong_least_cell_is_caught` tells the cache that a model with dead
cells has none and requires a checked build to refuse, in a forked child,
before the frontier's first parallel region. Building the lists short went
past the dead layer without reading it and into that region, and the child
never came back. The checked build now builds the longest length outright
first, which reads every layer's weights against the claim, and holds the
repeated lists to it.

`test_live_prefix`, `test_live_alias`, `test_frontier_edges`,
`test_rows_view` and `test_model` report nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer with the invariants on, and the
race detector reports nothing over the 41 suites it runs.

`make test` and `make checked`: 530 tests, 530 passed. The Python suite: 1245
passed, 2 skipped. `verification/tests`: 138 passed. The gate passes with
nothing else re-recorded.

Previous version kept as `c_cases.preonefrontier.txt`.

# Why the Hill numbers, the Mellin transform and the summaries built on its length weights were re-recorded

Re-recorded 2026-11-29. The values move in the last digits, by design; this
section says which, how far and why.

`numeric.json`, 11 of 78 keys: `hill` and `moments` of the six models there
(all but `o2/default/hill`), by at most 3.5e-15 relative. `math_values.json`,
19 of 58 keys, on the two recorded models:

                              values moved       largest change (relative)
    hill_profile               3 of 6, 1 of 6         5.3e-15
    hill_numbers, hill_curve   0, 1 of 6 and 12       7.3e-16
    log_mellin:q1              1 of 1                 (2.3e-14 absolute; the value is 0)
    log_mellin_many            4 and 2 of 6           (2.3e-14 absolute, at q = 1)
    cgf                        1 of 1, 0              5.0e-16
    surprisal_moments          4 and 3 of 5           4.1e-16
    surprisal_cumulants        4 and 3 of 4           2.0e-13
    surprisal_stats            5 and 4 of 5           1.9e-13
    length_moments             14 and 15 of 112       2.9e-14
    surprisal_by_depth         14 and 16 of 32        2.9e-14

The cumulants and the statistics made of them move further than the rest
because they are differences of moments: a change of 4e-16 in a moment is
2e-13 of what is left after the subtraction. Everything else the gate
records is unchanged, the entropy, the saddlepoint, the densities and the
spectra among it.

The C test inventory gains ten lines, and the Python one two:

    + test_a_tilt_is_the_tempered_models_partition_functions           (test_tilted_logz)
    + test_the_answers_are_the_old_sweeps_to_rounding                  (test_tilted_logz)
    + test_the_transform_is_the_sum_of_the_partition_functions         (test_tilted_logz)
    + test_a_hill_number_is_made_from_the_transform                    (test_tilted_logz)
    + test_the_bits_do_not_depend_on_threads_or_budget                 (test_tilted_logz)
    + test_orders_summed_together_are_the_orders_summed_alone          (test_tilted_logz)
    + test_an_order_the_linear_sweep_cannot_carry_keeps_its_sweep      (test_tilted_logz)
    + test_a_model_with_large_rows_keeps_its_sweeps                    (test_tilted_logz)
    + test_order_zero_counts_what_it_counted                           (test_tilted_logz)
    + test_a_hill_number_falls_as_its_order_rises                      (test_tilted_logz)
    + test_a_refusal_can_be_repeated_without_growing[hill_number_below_zero]
    + test_a_refusal_can_be_repeated_without_growing[log_mellin_below_zero]

## What changed

`sum_s P(s)^q` is, length by length, `sum_s w(s)^q` over the sequences of
that length, and `w(s)` is a product of edge weights
`exp(w_f log F + w_b log B)`. Raising it to `q` multiplies the two expert
weights by `q` and changes nothing else. So the sum over one length is the
partition function of the same tables under `q w_f` and `q w_b`.

`beam_model_finalize` computes partition functions by exponentiating each
stored row once and multiplying two rows per edge. The real-order Mellin
transform and the Hill numbers each had a sweep of their own that called
`exp` once per edge per layer per length. They now take finalize's sweep
(`beam_partition_functions`, which is the end of finalize moved into a
function of its own in the commit before this one, bit for bit), through a
shallow copy of the model that differs in its two weights
(`beam_tilted_log_zs`, math/mellin.c).

A product of two exponentials is not the exponential of a sum: both are
rounded, in different places. That is the whole of what moves, and it is
what moved `log_z` itself when finalize changed over.

## Which orders, and which models

The linear sweep multiplies factors as they are, where the old one divided
each layer's by the largest first. It is exact to rounding while no factor
is small enough to cost a term that matters, and past that it is wrong, not
slow (below). An order's SPAN is the most nats an edge's tilted weight can
lie under zero, `q (w_f + w_b) |least cell|`. An order is summed the new way
while its span is at most 230: no edge factor under 1e-100, so a term must
be 1e-208 of its layer's largest to be lost, and since every row has a cell
of at least `1 / R` no state can make that up in the layers it has left. At
the default weights that is every order from 0 up to 230 over the least
cell: 9.5 on the 5,000-sequence model, 4.6 and 3.9 on two real repertoires
whose least cells are -49 and -59. A larger order, and a negative one, keep
the sweep they had and the bits they had.

And only on a model whose observed rows are small. The linear rows are a
copy per order, and several orders in one call each need theirs, where the
old sweep carried eight orders through one traversal. On the foundation
model, whose rows are 867 MB, one order is summed four to six times faster
the new way and thirty-one in one call are slower however they are scheduled (9.0 s
at best against 6.1 s, twenty-four threads). An order's bits may not depend
on its company, and may not depend on whether the tables are sparse or
dense, so the choice is the model's and is made on what the corpus
observed: the top rows a finalize blended from counts (`top_rows`, the same
number in both layouts), as doubles, up to 96 MiB. Past that every order
keeps the old sweep, and the foundation model's answers do not move at all.

Several orders in one call are swept together, four models' worth of
(order, length) sweeps in one loop (`beam_partition_functions_together`):
enough for a team wider than the lengths to have work, and few enough that
the copies' rows do not push each other out of the caches. All thirty-one at
once took 24.2 s where four at a time took 10.7 s.

The Hill number is now made from the transform's own per-length terms
wherever the transform is a partition function, so
`D_q = exp(ln M(q) / (1 - q))` holds to the bit there and a tilt the model
already holds length weights for is not swept again. Between that and a
span of 700, and below zero, it keeps its own sweep, which is the faster of
the two old ones and exact there.

The surprisal moments, cumulants, statistics, per-length moments and
per-depth profile, and `cgf`, mix their lengths by the same length weights
(`beam_mellin_terms`). They take the new weights with them, which is why
they are in the table above.

## Two things found at orders nobody uses

Both are older than this change.

**`hill_number` at a very large order was wrong.** Its own sweep forms
`exp(q (w - max))` per edge, with the maximum taken over the layer, and once
`q` times the layer's spread passes what `exp` holds it drops every edge
more than `708 / q` nats under the layer's best -- at a large order, edges
of the most probable sequence among them. On the first model of
`test_tilted_logz.c`, whose mode has probability 0.239, `hill_number(3000)`
returned 9,713, above `hill_number(40) = 4.34`; Hill numbers fall with the
order, and the answer is 4.19. Past a span of 700 the Hill number is now
made from the transform, whose sweep keeps a maximum per order and is right
there (`test_large_orders_stay_finite_and_in_bounds`).

**`beam_model_temper` at a very large exponent is wrong, and is NOT fixed
here.** It uses the linear sweep at any exponent. Against an enumeration of
every sequence up to length 4 on an order-2 amino-acid model it is right to
2e-16 up to `t = 100`; at `t = 1000` the dense model reports `log_z = -inf`
for lengths that have sequences and the sparse one is 355 nats off. The
driver's floor (`LOGZ_LINEAR_FLOOR`) catches a layer that underflows whole,
not one that underflows in part. It was sending a transform down this road
at `q = 3000` that showed it, and is why the span guard exists.

## What it saves

Measured on the cluster node, idle, the old and new builds run alternately, each call
on a dropped cache, seconds. A 5,000-sequence amino-acid model at order 4,
eight threads and one:

                               8 threads          1 thread
    hill_number(2)            3.08 -> 0.32      18.2 -> 2.8
    log_mellin(0.5)           4.59 -> 0.31      32.2 -> 2.8
    cgf(0.5)                  4.63 -> 0.31      37.7 -> 2.0
    log_mellin_many, 10       7.49 -> 2.69      52.0 -> 24.9
    hill_numbers, 10         26.91 -> 5.77     186.7 -> 42.9
    hill_curve()             64.99 -> 9.44     539.1 -> 70.2
    diversity_profile()       6.45 -> 3.81      48.1 -> 28.3
    surprisal_stats()        10.75 -> 6.62      69.2 -> 38.7

Two real repertoires, eight threads and twenty-four:

                               23,164 sequences                293,183 sequences
    hill_number(2)         3.08 -> 0.34   1.93 -> 0.21     3.17 -> 0.41   1.99 -> 0.25
    log_mellin(0.5)        4.60 -> 0.34   2.14 -> 0.21     4.74 -> 0.41   2.19 -> 0.25
    log_mellin_many, 31   13.10 -> 8.89   5.80 -> 4.02    13.25 -> 10.69  5.87 -> 4.65
    hill_profile, 31      16.38 -> 11.81  7.91 -> 5.98    16.68 -> 13.58  7.98 -> 6.62
    surprisal_stats()     10.74 -> 6.64   6.05 -> 4.18    11.00 -> 6.79   6.12 -> 4.25

What is left in `hill_profile`, `diversity_profile` and the summaries is
the entropy and the moment sweeps, which this does not touch.

On the 5,000-sequence model and a 2,000-sequence nucleotide one a transform
moved by at most 5.1e-15 relative and a Hill number at orders 0.5 and 2 by
at most 1.4e-14. Over a grid of orders that passes near one a Hill number
moved by up to 5.5e-13, since `1 / (1 - q)` multiplies whatever `ln M`
moved by; the skewness and kurtosis moved by up to 8e-13.

On the foundation model, twenty-four threads, seventeen of nineteen calls
return the bits they returned and take the time they took, within 2%. The
other two are the Hill number at orders 20 and 40, next.

**Two calls are slower.** The Hill number at an order past a span of 700
-- order 29 and up on the 5,000-sequence model, and already order 20 on
the foundation -- is made from the transform, for the reason in the section
above, and the transform's sweep is the slower of the two old ones:
`hill_number(40)` 3.04 -> 5.06 s on the small model, `hill_number(20)`
2.27 -> 2.43 s on the foundation. Its value there was right before; it is
the next orders up that were not, and nothing in the old sweep says where
that starts.

## What is pinned

`test_tilted_logz.c`, ten tests. A tilt's partition functions are the
`log_z` of a tempered copy of the model, bit for bit at the default weights
(halving is exact, so the two sweeps see the same factors) and to 1e-13 at
weights that are not a power of two. The transform and the Hill number at
seven orders on four models agree with the old sweeps' to 8.4e-15 and
1.5e-14 relative, through a switch that exists for the comparison
(`beam_tilted_take_partition_route`). The transform is, bit for bit, the sum
over lengths of those partition functions, which is what says the orders
took this road. The Hill number is the transform's. The bits do not depend
on the thread count, on which of the driver's three routes the memory
budget allows, or on which other orders share the call. An order below zero
or past the span keeps its bits, and so does every order of a model past
the size limit (lowered to a byte for the test); a sparse and a dense model
of one corpus count the same observed rows. Order zero still counts the
sequences. And a Hill number falls as its order rises, to just above one
over the mode's probability -- which fails before this change.

Twelve deliberate breakages each fail a test: the weights not multiplied
by the order; only the forward weight multiplied; the span not asked; the
size of the rows not asked; the swept orders put back in the wrong place;
the comparison's switch ignored; a negative order sent the linear way; one
order's answers written to another's place; a sweep run on the wrong copy
when copies go together; a length skipped there; the Hill number keeping its
own sweep past a span of 700; the Hill number never made from the
transform. A thirteenth fails under AddressSanitizer: the copy taking the
cache's homes for its own, which frees them twice.

Two tests in `test_jet_memo.c` set "a budget no sweep fits in" one byte
under the jet sweep; the partition sweep is smaller, so the budget is now
one byte under the smaller of the two. The Python table of which refusal
each call reaches under a starved budget
(`test_a_refusal_can_be_repeated_without_growing`) gained two rows: a
positive order of the Hill number or the transform now refuses in the
partition sweep, and an order below zero is what still reaches the two
refusals the table was written for.

The size limit was first put on the linear rows as stored. A dense model
stores every row, so it and its sparse twin fell on opposite sides and
`test_sparse_is_bit_identical_to_dense` failed; the measure became the rows
the corpus observed.

`test_tilted_logz`, `test_mellin_many`, `test_jet_memo`, `test_logz_many`
and `test_model` report nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer with the invariants on, and the
race detector reports nothing over the 42 suites it runs.

`make test` and `make checked`: 540 tests, 540 passed. The Python suite: 1247
passed, 2 skipped. `verification/tests`: 138 passed. The gate passes with
nothing else re-recorded.

Previous versions kept as `numeric.pretilt.json`, `math_values.pretilt.json`,
`c_cases.pretilt.txt` and `pytest_cases.pretilt.txt`.

# Why the inventories were re-recorded for the in-place and scoring additions

Re-recorded 2026-11-29. Only lists of names moved: nothing that is computed
did. The 78 numeric keys, the 58 math values, the saved-model bytes, the
thread-independence values and the 416 quantities checked against
enumeration are unchanged, and every test that existed passes as it stood.

What was added, all of it opt-in: a keyword whose default is the old
behaviour, or a new name.

    BeamModel(..., lengths=None | "observed" | [L, ...])
    model.add_sequences(sequences, abundances=None, finalize=True)
    model.remove_sequences(sequences, abundances=None, finalize=True)
    model.add(other, finalize=True)      model.subtract(other, finalize=True)
    model.finalize()
    BEAM.log_pseq_matrix(models, sequences)
    model.log_pseq_substitutions(sequence)
    model.consensus(length)

`python_api.txt`: those signatures, `log_pseq_matrix` in `__all__`, and a
`__getattr__` on `BeamModel` (below). `cbeam_methods.txt`: `log_pseq_matrix`,
`log_pseq_substitutions`. `c_public_symbols.txt` and `c_symbols.txt`:
`beam_model_set_lengths`, `beam_model_lengths_mode`,
`beam_model_lists_length`, `beam_models_log_pseq_batch`,
`beam_model_log_pseq_substitutions`. `gil_regions.txt`: the two new scoring
bindings, both planned. `c_cases.txt`: six tests in `test_lengths.c` and
`test_scoring_helpers.c`. `pytest_cases.txt`: seventy cases in
`test_lengths.py`, `test_incremental.py` and `test_scoring_helpers.py`.

## What it is for

A loop that keeps one small model per group and, for every new sequence,
scores it against every model and adds it to one. It calls the library
hundreds of thousands of times, and nearly all of its time was finalizes:
two per sequence, one of them for a throwaway one-sequence model, and each
computing a partition function for every length up to `max_length`.

## Each addition, and what it is held to

**Chosen lengths.** `lengths="observed"` prepares the lengths the model
contains under the empirical prior `n_L / N`; a list prepares exactly those
under the smoothed prior spread over the list. The observed form is what
`alpha_length=5e-324` reached by underflow, and is held to it bit for bit:
the prior, every partition function, every score. Listing every length is
held to the default model bit for bit. A length that was not prepared scores
`-inf`, as a length of zero prior always did. The setting is the model's
(`beam_model_set_lengths`) and not a field of `BeamModelConfig`, whose
layout is guarded for C callers that compiled against it. In a file the
observed form is a length strength of exactly zero, given, which no other
model can have; a listed model cannot be saved and says so.

**Raw sequences in and out.** `add_sequences` counts the sequences under
the model's configuration into a model that is never finalized and adds
those counts, so the counts are formed and added in the order
`add(BeamModel(sequences, ...))` forms and adds them: the same model bit for
bit, fractional abundances included, with one finalize. `remove_sequences`
is the same for `subtract`, with the same refusal when nothing would be
left.

**Finalizing once.** With `finalize=False` a change stops at the counts. The
model is finalized by the next call that needs its tables, or by
`finalize()`, and is then the model that finalizing after every change
gives, bit for bit. While a finalize is owed the attribute every reader
takes the handle from is unset, and the lookup that misses it
(`__getattr__`) is what finalizes and puts it back; a model that owes
nothing never takes that path. A test counts the finalizes the Python layer
asks for: none while changes are deferred, one at the first read, none
after.

**Many models at once.** `log_pseq_matrix` is `log_pseq_batch` on each
model, bit for bit, from one parallel loop.

**Every substitution.** `log_pseq_substitutions` is the changed strings
scored, bit for bit. A position's term reads only the residues within
`order` of it, so the terms of the sequence as given are computed once and
each substitution adds its window afresh and the rest as they stood, in the
same order.

**Consensus.** The argmax of `positional_marginals(length)`, as a string.

## What it costs now

Nucleotides, order 3, one thread, this machine, best of five. Building a
one-sequence model, and adding one sequence to a 50-member model, ms:

                                               length 51      length 361
    build, as it was                              3.80          108.5
    build, lengths="observed"                     1.76           10.7
    build, lengths="observed", alpha given        0.57            3.6

    add, as it was (build a model, add it)       11.5           245
    add_sequences                                 7.9           132
    add_sequences, lengths="observed"             5.8            34.0
    the same with alpha given                     1.7             6.8
    add_sequences(finalize=False)                 0.11            0.65

After the lengths, what is left of a finalize is the fit of the prior's
strengths, 70% of it by a stack profile; `alpha=` given as numbers, which
has always been there, skips it. Every substitution of a 361-base sequence:
27.2 ms as strings, 0.84 ms. One sequence against 2,000 models on one
thread: 45.7 ms in a Python loop, 45.2 ms in one call -- the time is the
models' own lookups.

## What was not done

**Incremental finalize.** Not without changing what is computed. A
partition function is a sum over every sequence of a length, so one changed
row changes all of them; and with the strengths estimated from the counts,
one new sequence moves the strengths and with them every row of every
table. With the strengths given, a new sequence changes only the rows it
passes through and the rows that back off to them, but the partition
functions still have to be summed again in full, and after the strengths
they are what a finalize costs. Preparing fewer lengths and finalizing less
often is what was possible.

**Substitutions at distance two.** Offered as optional; not built.

**A listed model in a file.** The header has a length strength and no set
of lengths. Recording one needs a format change, which is a separate
decision.

`test_lengths`, `test_scoring_helpers` and `test_model` report nothing under
AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer with the
invariants on, and the race detector reports nothing over the 43 suites it
runs.

`make test` and `make checked`: 546 tests, 546 passed. The Python suite: 1317
passed, 2 skipped. `verification/tests`: 138 passed. The gate passes with
nothing else re-recorded.

Previous versions kept as `python_api.preclustering.txt`,
`cbeam_methods.preclustering.txt`, `c_public_symbols.preclustering.txt`,
`c_symbols.preclustering.txt`, `gil_regions.preclustering.txt`,
`c_cases.preclustering.txt` and `pytest_cases.preclustering.txt`.

# Why the inventories were re-recorded for the cross-model null, the evidence and the low orders

Re-recorded 2026-11-29, in the same pull request as the section above. Again
only lists of names moved. The 78 numeric keys, the 58 math values, the
saved-model bytes, the thread-independence values and the 416 quantities
checked against enumeration are unchanged, every test that existed passes as
it stood, and nothing at order 2 or above is computed differently.

What was added, all of it a new name or a keyword whose default is the old
behaviour:

    model.calibrate_against(source, bins=None)
    calibration.pvalue(length, u, tail="upper")   .scale(..., tail=)
    model.scale_score(seq, calibration, tail="upper")
    model.log_evidence(alpha=None, alpha_length=None, parts=False)
    model.log_pseq_leave_one_out(sequences, abundances=None)
    model.log_pseq_by_position_batch(sequences)
    BEAM.log_pseq_by_position_matrix(models, sequences)
    model.log_pseq_ratio_by_position(other, sequence)
    model.log_pseq_region(sequence, start, stop, given=None)
    model.coarsened(order)
    BeamModel(..., alphabet="nt", order=1 | 0)

`python_api.txt`: those signatures, `log_pseq_by_position_matrix` in
`__all__`, `Calibration(..., lower=None)`. `cbeam_methods.txt`:
`cross_spectrum`, `log_evidence`, `explain_batch`, `coarsen`.
`c_public_symbols.txt` and `c_symbols.txt`: `beam_model_cross_spectrum`,
`beam_model_log_evidence`, `beam_model_explain_batch`, `beam_model_coarsen`,
`beam_model_effective_order`. `gil_regions.txt`: the four new bindings, all
planned. `c_cases.txt`: nine tests in `test_cross_spectrum.c` and
`test_low_orders.c`. `pytest_cases.txt`: 111 cases in `test_lengths.py`, `test_cross_null.py`,
`test_log_evidence.py`, `test_leave_one_out.py`, `test_position_scores.py`
and `test_low_orders.py`.

## The cross-model null, exactly

For a scored model A and a source model B of the same alphabet, order and
max_length, and a length L both generate, `A.calibrate_against(B)` holds the
law of

    U = -ln P_A(s),   s drawn from P_B( . | length L)

on a grid of `bins` cells of `spacing` nats, as `calibrate()` holds the law
of the same U for s drawn from A. `P_A(s)` is the joint probability with the
length, as `log_pseq` returns it. `survival[L][b]` is the mass of the bins
from b up and `lower[L][b]` the mass of the bins up to b, each summed from
its own end. A sequence B generates and A cannot spell has infinite U: it is
in every upper tail and in no lower one.

It is one walk over the states the two models share. B's edge weights are
the probability a path carries; A's are the surprisal it accumulates, split
linearly between the two bins it falls between, as the spectrum splits it.
With B = A every sum is the spectrum's in the spectrum's order, and the
result is `calibrate()`'s to the bit.

What is exact: the total mass; the mean of U; and that a sequence's mass
lies within L + 1 bins of its own U, one split per residue and one at the
sink. So a tail read at u is bracketed by the true tail at
u - (L + 2) spacing and at u + (L + 2) spacing, at any depth; nothing is
extrapolated and no mass is invented. The tests hold both tails to that
bracket against enumeration. What is not exact is the position of a
sequence's mass inside that window: it is spread with a standard deviation
of at most sqrt((L + 1) / 4) bins.

That makes the grid the thing to choose. `calibrate()` defaults to 512 bins,
of which max_length + 9 are headroom: at max_length 361 that leaves 142 bins
of 16 nats each, and the lower tail at a family member's score reads 1e-35
where finer grids converge on 1e-193 (2,048 bins: 1e-188; 8,192: 1e-192;
32,768: 1e-193). The coarse grid errs towards the larger probability, but by
160 orders of magnitude. `calibrate_against` therefore defaults to
max(512, 16 max_length) bins, and `bins=` is there to refine it.

A tail that is exact bin for bin is not available: it is a sum over every
sequence on one side of a threshold. The closest exact quantities are the
bracket above, and a bound from the exact cross moment
E_B[P_A(s)^t] -- P_B(U <= u) <= exp(t u) E_B[P_A^t] for every t > 0 -- which
one sweep over the same states gives for each t. The bound is not built.

## The log evidence, exactly

Every row of a model is a Dirichlet posterior centred on its parent row.
Level k, for k = 0..order, keeps the k residues nearest the scored one; its
parent is level k - 1 with one residue fewer, and below level 0 the even
1/R. `log_evidence(parts=True)["levels"][k]` is

    sum over observed rows of level k, of both experts, at every depth:
        lnG(a) - lnG(n + a) + sum over x with n_x > 0 of
        lnG(n_x + a m_x) - lnG(a m_x)

with a = alpha[k], n_x the row's counts, n their total and m the parent's
prediction built with alpha[0..k-1]. It is the number `finalize` maximises
(plus a weak hyperprior, not included here) to choose alpha[k]; the test
holds the fitted strengths to be its maximum, and holds the value to a
recomputation from the training sequences.

`["length"]` is the same expression for the one row of the length histogram
against the even distribution over the lengths the model prepares, at
alpha_length; 0 for a model on observed lengths. `["total"]` is the levels
added in order and then the length term, and is what `log_evidence()`
returns.

The two experts enter by their rows being pooled in each level's sum, so
each residue of each training sequence is counted twice per level: once as
predicted from the residues before it at its distance from the start, once
from the residues after it at its distance from the end. The expert weights
do not enter; they act on the tables, not on the counts.

Level 0 is centred on the even distribution, which no data moves: its term
is a marginal likelihood outright. A higher level is centred on the level
below as estimated from the same counts, so its term is a likelihood given
those centres, and the total is a sum of such terms and not one joint
likelihood of the sequences. For a merge, at the same strengths,
evidence(x + y) - evidence(x) - evidence(y) separates two samples of one
source from samples of two by more than a thousand nats at every strength
tried, from 0.1 to 100; the level-0 gain has the sign of the answer, and
the higher levels rank merges without their zero being a boundary (two
halves of one family: +194, -90, -113, -123 by level at strength 1).

## The rest, and what each is held to

**Leave one out.** `log_pseq_leave_one_out` is
`without([s], abundances=[a]).log_pseq(s)` for each member, to the bit: a
copy of the counts, a subtraction and a finalize each, so the strengths are
estimated again where the model estimates them. `nan` where removing the
sequence would leave nothing, which `without` refuses.

**By position.** `log_pseq_by_position_batch` is `log_pseq_by_position` row
by row, to the bit, `nan` past a shorter sequence's end; the expert terms
come from one parallel pass and a length's share of ln Z is worked out
once. The matrix form stacks it over models. The ratio is the difference of
the two calls.

**Regions.** `log_pseq_region(s, a, b)` is ln P(x[a:b] = s[a:b] | length),
and with `given=(c, d)` the conditional given another stretch; both run on
the query engine's masked sweep and are held to enumeration and to
ln P(s | L) = ln P(region | L) + ln P(rest | region, L).

**Orders 1 and 0.** Nucleotide order 1 runs through the code every other
order runs through. Order 0 is order 1 with its top level pinned to its
parent -- a top strength of +inf, the limit in which a row is the row one
level down -- because every sweep is written for a state of at least one
residue and was left alone. Its counts stay at one residue of context.
Held to the smoothed per-position frequencies, to enumeration, and to
round trips through copy, add, subtract and a file.

**Coarsening.** A count row's context is packed most-distant-first, so the
context a lower order counts the same residue under is its low digits; the
rows are summed there. Held to the model built directly at each order from
3 down to 0, to the bit, sparse and dense, under each length setting.

## What it costs

Nucleotides, order 3, observed lengths, one thread, this machine, best of
five, ms; a model of one sequence and of fifty, at lengths 51 and 361:

                                                51, 1    51, 50   361, 1   361, 50
    calibrate_against, 512 bins                  5.6       8.0     45.0      50.7
    scale_score(seq, null, tail="lower")         0.06      0.06     0.06      0.08
    log_evidence()                               0.14      0.39     0.92      3.6
    log_evidence(alpha=1.0)                      0.14      0.42     0.92      3.0
    log_pseq_leave_one_out, every member         0.09    244        0.22   1697
      the same with alpha given                    --     42.0        --    329
    log_pseq_by_position_batch, 100 sequences    0.33      0.34     1.8       2.1
      as 100 log_pseq_by_position calls         15.4      17.8     73.5      90.0
    log_pseq_by_position_matrix, 10 x 100        4.5       4.3     28.7      28.3
    log_pseq_ratio_by_position, one sequence     0.61      0.54     3.6       3.7
    log_pseq_region(seq, 10, 40)                 1.1       1.1      9.1       8.9
      with given=(0, 10)                         2.3       2.2     18.6      18.0
    coarsened(1)                                 0.75      1.9      4.2      11.4
    coarsened(0)                                 0.43      0.94     2.3       5.5
    BeamModel(order=1) from the sequences        0.75      2.0      4.1      11.3
    BeamModel(order=0) from the sequences        0.44      0.98     2.3       6.4

The cross-model null is linear in `bins`: at its default grid it is 11 ms
at length 51 (816 bins) and 487 ms at length 361 (5,776 bins), 0.43 nats a
bin in both.

## What was not done

**A tail exact bin for bin.** Above: the bracket is what is exact, and the
moment bound is the exact quantity not built.

**One joint evidence.** Above: the total is the sum the fit maximises level
by level.

**A shortcut for leave one out.** Each member is a finalize. With the
strengths estimated one sequence moves them and with them every row; with
the strengths given the partition function is still summed again in full.

**Amino-acid orders below 2.** The request named nucleotides, and an
existing test holds `order=0` to be refused for the default alphabet.

**Order 0 as a table of no context.** It is order 1 pinned, so its sweeps
run over six states where one would do, and `expected_counts` addresses its
cells in the order-1 tables it keeps.

**Coarsening fractional abundances to the bit.** The counts are added in
another order than a direct build adds them; whole-number abundances are
exact.

`test_cross_spectrum`, `test_low_orders`, `test_lengths`,
`test_scoring_helpers` and `test_model` report nothing under
AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer with the
invariants on, and the race detector reports nothing over the 45 suites it
runs.

`make test` and `make checked`: 555 tests, 555 passed. The Python suite: 1428
passed, 2 skipped. `verification/tests`: 138 passed. The gate passes with
nothing else re-recorded. The documentation's tests pass (71), its eleven
new examples reproduce what was recorded, and the site builds with every
internal link valid.

The first run on Windows found what no other platform could: the binding
that reads a list of lengths checked each against `(long)UINT32_MAX`, which
is -1 where a `long` is 32 bits, so every listed length was taken for one
out of range. It reads a `long long` now, and
`test_listed_lengths_keep_their_values_across_the_whole_range` lists
lengths on both sides of 64 and holds a refused one to be named as written.

Previous versions kept as `python_api.prenull.txt`,
`cbeam_methods.prenull.txt`, `c_public_symbols.prenull.txt`,
`c_symbols.prenull.txt`, `gil_regions.prenull.txt`, `c_cases.prenull.txt`
and `pytest_cases.prenull.txt`.

# Why the inventories were re-recorded for the tail bracket and the grid report

Re-recorded 2026-11-29, a follow-up in the same pull request. Lists of names
only: `python_api.txt` (a `bounds` keyword on `Calibration.pvalue`,
`Calibration.scale` and `BeamModel.scale_score`; `max_length` on
`Calibration`; the properties `bins`, `bins_per_residue`, `is_fine_grained`
and the method `resolution`) and `pytest_cases.txt` (fifteen cases in
`test_cross_null.py`). Every default returns what it returned.

## The bracket

`cal.pvalue(length, u, tail=..., bounds=True)` returns `(low, high)`, and
the true tail probability is never below the first or above the second. It
is the statement the section above makes in words, taken at its exact size.
The transport moves a sequence's mass once per residue and once at the
sink, each time splitting it between the bin its running surprisal falls in
and the next. So a sequence whose surprisal is at x bins has all its mass in
the bins k to k + length + 1, where k is the sum of the whole parts of its
steps and k <= x < k + length + 1. For a score in bin i:

    lower tail   lower[i - length - 1]  <=  P(U <= u)  <=  lower[i + length + 1]
    upper tail   survival[c + length + 1]  <=  P(U >= u)  <=  survival[i - length]

with c the first bin edge at or above u. Off the bottom of the grid a lower
tail is 0; off the top an upper tail is at least 0 and at most the last
bin's. A length the calibration does not cover returns (0, 1).

`scale` and `scale_score` return the same bracket as scores, `(low, high)`
with `low` from the larger probability. To decide that a score is too good
to be a draw from the source model the claim is that P(U <= u) is small, so
the end to act on is `high` (the `low` score): the largest the probability
could be.

Held to enumeration on models small enough to enumerate, at every kind of
place a score can fall -- on a sequence's own score, either side of it, on a
bin edge, off both ends -- for both tails, the cross-model null and a
model's own, on grids of 32, 256 and 4,096 bins; and to the rule itself on
a grid made by hand, since a bracket one bin tighter is violated only by a
sequence whose every step falls just short of a whole bin, which no
enumeration shows.

What it says at 361 bases, as log10 of [low, read, high] for the lower tail
of a 50-member model against a background of 500:

                   bins    member                    half mutated
                    512    [ -inf,  -33.5,   -0.0]   [ -inf,  -7.9,  -0.0]
                  5,776    [ -inf, -186.1, -134.5]   [-72.2, -48.5, -30.0]
                 23,104    [-204.9, -187.3, -172.7]  [-53.9, -48.7, -43.8]
                 92,416    [-191.5, -187.5, -183.6]  [-50.0, -48.7, -47.5]

At 512 bins the bracket is the whole interval: the 1e-33 read there was
never supported, and now says so.

## The grid, visible

A `Calibration` reports `bins`, `spacing` (nats a bin), `bins_per_residue`
(`bins / max_length`), `is_fine_grained` (at least 16 bins a residue, the
rule `calibrate_against` sizes its own grid by) and `resolution(length)`
(`(length + 1) * spacing`, the bracket's reach in nats). `calibrate()` keeps
its default of 512 and its results.

A property and not a warning, for three reasons. A warning from
`calibrate()` would fire on calls that are right today: sixteen bins a
residue is a rule for deep tails on long sequences, and the suite and the
documentation read 1% tails off 256 bins of amino-acid models correctly; a
warning that is usually wrong is one people learn to pass over. Python shows
a warning once per call site, so in a loop over thousands of models it
appears once and then nothing more is said, which is the silence that was
the complaint; a property is there on every object and can be asserted
where the decision is made. And the bracket carries the signal into the
answer: on a coarse grid `high` is not small, so the grid can make a
decision inconclusive and cannot make it wrong.

The Python suite: 1443 passed, 2 skipped. `verification/tests` and the
documentation's tests: 206 passed. The gate passes with nothing else
re-recorded. Each of seven deliberate breakages of the bracket and the rule
is caught.

Previous versions kept as `python_api.prebounds.txt` and
`pytest_cases.prebounds.txt`.

# Why the inventories were re-recorded for a source of lower order

Re-recorded 2026-11-29. Lists of names only: `pytest_cases.txt` (25 cases in
`test_cross_null_lower_order.py`) and `c_cases.txt`
(`test_a_source_of_lower_order_is_read_as_its_distribution`). No signature
moved and no value did.

## What changed

`model.calibrate_against(source)` took a source of the model's own
alphabet, order and max_length. The order may now be LOWER: an order-0, 1
or 2 background for an order-3 model. Nothing else is accepted that was not;
a source of higher order is refused as before.

A lower-order model is a higher-order one whose conditionals ignore the
extra context, and it is read as exactly that. The walk is over the scored
model's states. A state is the residues last emitted, newest in the lowest
digit, so the state a model of order k would be in is the low k digits,
`state % radix^k`; the source's own edge weights and its own tail are read
there, layer for layer. Along any path those are the terms the source's own
sweep adds for that sequence, each forward and backward term once, so the
mass a path carries is the source's probability of it. With the orders equal
the low digits are the whole state and the arithmetic is what it was.

It is exact in the sense the same-order null is: the total, the mean, and
the bracket `bounds=True` returns.

## What it is held to

**The same distribution, however it is written.** There is no way to write
an order-0 model out as an order-3 one to compare with, so the comparison is
with the definition: every sequence of a length is enumerated, its mass --
`source.log_pseq`, and nothing else of the source -- is placed on the grid
by the transport's own rule (one split per residue, one at the end), and
the masses are added. The Calibration agrees with that to 1e-10 for a model
of order 3 against sources of order 0, 1 and 2, order 2 against 0 and 1, and
order 1 against 0; sparse and dense, observed lengths, unequal expert
weights, given strengths. The same reference reproduces a source of the
model's OWN order and a model's own `calibrate()`, which is what shows the
reference is the transport's rule and not a guess at it.

**The bracket.** By enumeration, the true lower tail lies inside
`pvalue(..., tail="lower", bounds=True)` at every score tried, for sources
of order 0, 1 and 2, on grids of 64 and 1,024 bins.

**A sample.** The mean of the null is the mean of 60,000 draws from
`source.sample` scored with `model.log_pseq_batch`, within five standard
errors, for sources of order 0 and 1.

**Same order, unchanged.** 260 arrays -- survival and lower tail, orders 0
to 3, sparse and dense, two lengths settings, two grids -- were saved from
the build before this change and are identical to the bit after it.

Each of four deliberate breakages (the high digits for the low, one tail for
every state, the source's rows not built where they are read, the order
test reversed) is caught.

## The kernel is faster, to the same bits

The loop that moves a row's mass now tells the compiler its two rows never
overlap (`restrict`), and is compiled for AVX-512, AVX2 and the baseline,
the CPU choosing at load time, as the spectrum's own kernel is. Each bin is
still its own two products and two sums in the same order, and contraction
is off, so every copy gives the same bits: the 260 arrays above were
compared after this change too, and `test_cross_spectrum.c` holds the
kernel to the spectrum's.

One call, nucleotides, a 50-member order-3 model on observed lengths, one
thread, ms; the source's order does not change it, since the walk is over
the scored model's states:

                              length 21    length 51    length 361
    default grid, before         3.2          11.1         522     (512 / 816 / 5,776 bins)
    default grid, now            2.2           5.7         217
    16,384 bins, before         88.6         240.4
    16,384 bins, now            48.7         118.8

## What the grid has to be

The width of the bracket, as high / low, at the scores where the lower tail
is 1e-5, 1e-3 and 1e-2; families of 5 and of 50 members, an order-0 source:

                         length 21                       length 51
      bins     ms    5 members     50 members     ms    5 members     50 members
     2,048      5   3.5 5.2 4.0  10.2 4.2 2.9     13    59  23  13    105  33  16
     4,096     10   3.0 3.9 2.8   7.1 2.0 2.2     23   7.6 4.1 3.1    9.6 5.4 3.9
     8,192     21   3.0 3.4 1.9   3.7 1.3 1.4     51   2.7 2.3 2.0    3.2 2.4 2.0
    16,384     48   3.0 1.9 1.4   1.6 1.3 1.4    118   1.6 1.4 1.4    1.7 1.5 1.4
    32,768    105   3.0 1.9 1.1   1.6 1.3 1.1    268   1.2 1.3 1.3    1.3 1.2 1.2

At length 51 the tail is smooth there and 16,384 bins bring the bracket
inside a factor of two down to 1e-7 (1.7 to 1.9). At length 21 the deep end
of the tail is not a curve but a staircase: the best few sequences each
carry 1e-7 to 1e-5 of the background by themselves, the tail jumps by more
than a factor of two from one to the next, and a bracket around a score that
sits on a step has the step inside it. More bins do not change that -- the
3.0 in the first column is such a step -- and at 1e-7 the low end is zero on
every grid, there being nothing below the best sequence. The high end is
still a bound; at 16,384 bins it is 2.4 times the value read there.

`test_cross_spectrum` reports nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer with the invariants on, and
the race detector reports nothing over the 45 suites it runs.

`make test` and `make checked`: 556 tests, 556 passed. The Python suite: 1468
passed, 2 skipped. `verification/tests`: 138 passed. The gate passes with
nothing else re-recorded.

Previous versions kept as `pytest_cases.prelower.txt` and
`c_cases.prelower.txt`.

# Why the inventories were re-recorded for the lower tail of the cross-model null

Re-recorded 2026-11-29. Lists of names only: `python_api.txt`
(`BeamModel.lower_tail_against` added; `calibrate_against` gained the
keywords `max_surprisal=None` and `bound=None` after `bins`),
`pytest_cases.txt` (the 63 cases of `test_cross_null_capped.py`),
`c_cases.txt` (five tests in `test_cross_spectrum.c`) and `gil_regions.txt`
(`py_cross_lower_tail`, planned). The three lists kept by hand gained one
name each: `cross_lower_tail` in `cbeam_methods.txt` and
`beam_model_cross_lower_tail` in `c_public_symbols.txt` and `c_symbols.txt`.
One signature gained two keyword-only arguments whose defaults are the old
behaviour; no value moved.

## What changed

A caller of `calibrate_against` that reads the lower tail only, and never
above a known score, was paying for the whole grid. Three additions, each
opt-in:

- `max_surprisal=` keeps the grid up to a cap. A step never lowers a path's
  running surprisal, so what has risen past the last bin wanted is dropped
  where it leaves. The one step that can lower it is the last, which adds
  `ln Z - ln pi`; the walk keeps as many bins above the cap as the most
  negative last step is long.
- `bound="upper"` rounds every step down where the default splits it. A
  sequence's whole mass is then in one bin `k` with `k <= x < k + length + 1`,
  so the mass of bins `0..j` is never under the true lower tail at bin `j`:
  the read is itself the cautious end, `length + 1` bins from the truth at
  most where the split grid's bracket allows twice that.
- `lower_tail_against(source, length, scores)` is the two for one length,
  capped at the largest score.

Both keywords return a `LowerTailCalibration`, a `Calibration` that holds
the lower tail and refuses the rest. Without them `calibrate_against` runs
the code it ran before: the walk is one function with two entry points, and
`beam_model_cross_spectrum` calls it in the mode it always had.

Rounded down, a target's incoming edges are moved in one pass that reads
each source row once and writes the target once, where one pass per edge
reads and rewrites the target each time. The terms are added in the same
order, so the bins are the same to the bit (one hash over 540 calibrations, fused
and not), and it is 1.6 times faster.

## What is and is not equal to the uncapped call

The mass in every kept bin is the uncapped grid's to the bit:
`test_a_capped_grid_is_the_uncapped_one_below_the_cap` compares them with
`memcmp` for sources of order 0 to 3, dense and sparse, one thread and
three, and `test_a_last_step_that_moves_mass_down_is_still_exact` where the
last step is 2.6 nats down.

The probabilities read from them are equal to about 1e-15 and not to the
bit. The uncapped call divides by the sum of all its bins, which a capped
call never computes; the capped one divides by `exp` of the source's
`log_length_prior`, which that sum equals
(`test_the_bins_total_the_sources_prior_of_the_length`, to 1e-13). The
tests hold the reads to 1e-13.

## What it is held to

- By enumeration in C, for sources of order 0 to 3: the rounded-down running
  total is at least the true lower tail at every bin, and `length + 1` bins
  earlier at most it.
- By enumeration in Python, at every sequence's own score and beside it:
  the bound is at least the true tail and at most today's `high`.
- Capped and rounded down is the rounded-down grid below the cap, to the bit.
- `lower_tail_against` is `calibrate_against(..., bound="upper",
  max_surprisal=max(scores))` read at the scores, to the bit.
- Which bins a read takes is pinned on a grid made by hand, because the
  enumerated models never put a sequence within a bin of an edge.
- 260 arrays of `calibrate_against` saved before the change are identical
  after it.

Each of twenty-two deliberate breakages is caught: ten of the walk (no room for
the last step, one bin short of it, rounding up, a split where a round was
asked for in the walk and at the sink, the top kept bin dropped, the fused
pass a bin late, a margin skipped, a term summed twice, the unfused pass a
bin up) and twelve of the reads and the grid's size. Two of those twelve,
a read one bin over, passed every enumerated model and are what the grid
made by hand was added for.

## What it costs now

One call, nucleotides, an order-3 model with `alpha=1.0` on observed
lengths, an order-0 source, a cap of 1.75 nats per base, one thread, ms:

                               length 21        length 51        length 90
    members                    5       50       5       50       5       50
    16,384 bins, no cap      44.5    47.1     118     120      214     211
    96 bins per base          2.3     1.8     10.6     7.5     30.9    20.9
    192 bins per base         4.0     2.7     20.8    13.3     83.3    43.3

The bound over the true tail, at the scores where the tail is 1e-7 to 1e-2
(the true tail taken as the low end of a 262,144-bin bracket):

                               length 21        length 51        length 90
    96 bins per base          1.1 - 1.5        1.1 - 1.5        1.4 - 1.9
    192 bins per base         1.1 - 1.2        1.0 - 1.3        1.2 - 1.4

At length 21 these are for tails of 1e-4 and above: below that the tail is
a staircase of single sequences, as recorded for the lower-order source,
and at 1e-5 the bound is 3.4 to 8.2 times the tail at 96 bins per base
where 262,144 bins still leave 1.5 to 2.6.

What depends on the source alone is 0.015 to 0.06 ms of a call, 0.2% to
1.1%, so nothing is kept on the source model between calls.

Tried and taken out: dropping, per state and layer, the bins that can no
longer finish under the cap. It is exact (the same hash) and saved 2% to
16% at this cap, which did not pay for seventy lines in the walk.

`test_cross_spectrum` reports nothing under AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer with the invariants on, and
the race detector reports nothing over the 47 suites it runs.

`make test` and `make checked`: 561 tests, 561 passed. The Python suite: 1531
passed, 2 skipped. `verification/tests`: 138 passed; the documentation's
tests: 71 passed. The gate passes with nothing else re-recorded.

Previous versions kept as `python_api.precap.txt`, `pytest_cases.precap.txt`,
`c_cases.precap.txt` and `gil_regions.precap.txt`.

# Why the pytest inventory was re-recorded for the spectrum budget guard

Re-recorded 2026-12-12. The change and the account of it below were written
2026-11-16 and set aside; they land here on top of everything above, so the
inventory figures are today's and the rest is as it was written.

`beam_model_spectrum` and `beam_model_spectrum_pair` now guard their scratch.
One file moved, by one line, and it is an addition:

### `pytest_cases.txt`: 1533 -> 1534

- `tests/suites/analytics/test_spectrum.py::test_the_budget_refuses_at_every_spectrum_entry_point`

Previous version kept as `pytest_cases.prespectrumguard.txt`.

**No recorded NUMBER changed**, and the gate's own run says so in the same run
that failed this one line: `numeric` (78 keys), `math values` (58 quantities,
bit-identical), `saved-model bytes`, `thread independence` and all 416 `exact
against enumeration` quantities were OK. The guard refuses earlier on some
inputs; it computes nothing.

### Why the test was needed

`beam_model_spectra_by_length` computed `spectrum_bytes` and refused above the
budget. Its two siblings onto the same DP went from argument checks straight
into the allocation, so on the order-4 foundation at 16,384 bins the pair held
about 19 GiB under the 4 GB default while fig 2 panel F was refused at the same
budget -- one number meaning two things depending on which function was called.
`test_a_budget_below_one_sweep_is_refused` covered `spectra_by_length` alone,
which is how the three came to disagree.

### What the test does that the obvious version does not

Written first and watched to fail -- and the first version was WRONG in a way
worth recording. With a budget of 1 byte it passed immediately against the
unfixed code, because `spectrum` and `spectrum_pair` do carry a guard: it sizes
the OUTPUT array ("1024 bins needs 8192 bytes"), not the scratch behind it.
A 1-byte budget trips that and the real hole stays hidden.

So the budget is a WINDOW -- 1 MB admits the output and refuses the sweep --
and the assertion requires the refusal to name `scratch`, which the output
guard's message does not. It then fails on the unfixed code for all four
`spectrum`/`spectrum_pair` routes and passes on all five after.

The output guard is worth noting on its own: at 16,384 bins it checks 128 kB
against 19 GiB allocated, so it reads as a passed check while the real
requirement is five orders of magnitude larger.

### Where the guard went, and why not at the entry points

At the two allocation sites -- `spectrum_one`'s own-scratch branch and
`spectrum_pooled` before its shared pool -- because budget.h requires the
guard's figure to come from the same expression as the allocation it guards,
and `maxlive`, `nm` and `bins` are in hand there. At the public entry points it
would have missed `spectrum_pooled`'s shared allocation.

Known and deliberately not addressed here: `spectrum_bytes` accounts for 7 of
`spec_work_new`'s 15 allocations, and the row pool it charges at `2 * maxlive`
is about twice the measured peak (one layer). Both are known; completing the
figure moves it, and moving it changes what is refused, so it is its own piece
of work.

# Why the C test inventory was re-recorded for the shared cell terms

Re-recorded 2026-12-12, for a fit of the prior's strengths that computes a
cell's term of the evidence once per distinct cell and takes its working
arrays once per level (`src/native/model/finalize.c`).

### `c_cases.txt`: 561 -> 562

One test added, replacing nothing:

- `test_the_strengths_do_not_depend_on_sharing_a_cells_term`

`diff c_cases.precellterms.txt c_cases.txt` shows that line and no other.

**No recorded NUMBER changed.** In the run that failed on this one line,
`numeric` (78 keys), `math values` (58 quantities, bit-identical),
`saved-model bytes`, `thread independence` and all 416 `exact against
enumeration` quantities were OK. That is the requirement the change was made
under, not a by-product of it: the default build has to give the bytes it
gave before, and be faster.

### What changed, and why the bytes do not

The fit evaluates the evidence about ninety times per level. Each evaluation
used to allocate two arrays, enter two parallel regions and compute one
log-gamma difference per cell. On a repertoire that overhead is nothing. On a
clonal family of a few nucleotide sequences, which is what a clone-assignment
method builds by the thousand, it was most of the build: 69% of it at one
sequence.

- A cell's term depends on the cell only through its count and its parent's
  probability, and the pairs repeat, as the row totals already indexed do.
  The term is computed once per distinct pair and read back for each cell,
  **added in the cells' own order**. Multiplying a term by how often it
  occurs would be the same work saved and a different rounding; that form
  was measured to move the fitted strengths by up to 5e-5 relative, and is
  not what this does.
- The arrays an evaluation writes are the evidence's, taken once.
- Where there are fewer than 4,096 terms no team is formed. A region is
  entered through the runtime even at one thread, so the small case is a loop
  with no pragma on it. A term is the same function of the same two numbers
  on any thread, and the chunk sums are added in order either way.

The index is given up, past the first 4,096 cells, as soon as more than half
the cells seen were new, and dropped at the end unless it spares an eighth of
the terms; then every cell's term is computed where it is needed, as before.
Which of the two happened cannot show in the result.

### What the test holds

Three corpora are built with the index and without it (a switch for tests,
as the row totals have): a clonal family, and the two corpora the row-total
test uses. The strengths, the length prior, the partition functions and
every finalized row must be the same bytes. Bytes alone would pass on a
switch that did nothing, so the terms the fit computed are counted as well
and the family's must at least halve: 107,415 without the index, 29,388 with.

Written first and watched to fail on that count, against a stub of the
switch. Mutated against the real build afterwards: with pairs matched on the
count alone the strengths move (3.91 against 2.45 at one level of the family)
and the byte comparison fails for all three corpora; with the switch ignored
the bytes agree and the count fails. Restored, it passes.

Beside the gate, 46 models were recorded as hex floats before the change and
compared after it, at one thread and at eight: families of 1 to 250
sequences with whole, repeated and fractional weights, amino-acid corpora at
orders 2 to 4 in every length mode, dense tables, and a corpus large enough
that the evidence is summed in several chunks. Strengths, partition
functions, scores and entropy: all identical.

### What it bought

Nucleotides, order 3, one length of 48, one thread, strengths fitted:

| sequences | before | after |
|---|---|---|
| 1 | 1.80 ms | 0.72 ms |
| 5 | 2.55 ms | 1.14 ms |
| 15 | 4.73 ms | 2.48 ms |
| 100 | 11.61 ms | 7.43 ms |

A build with the strengths given is unchanged. What is left of the fit at
100 sequences is the evaluations themselves, about 31 ns a term; fewer
evaluations would be a different search and a different strength, which is
not something the default may do.

`make test`: 562 tests, 562 passed.

Previous version kept as `c_cases.precellterms.txt`.

# Why the C test inventory was re-recorded for the dictionary's scratch

Re-recorded 2026-12-12, for a dictionary pass that takes scratch for the
table it is packing rather than for the largest table the form allows
(`src/native/storage/packed_rows.c`).

### `c_cases.txt`: 562 -> 563

One test added, replacing nothing:

- `test_a_small_finalize_asks_for_scratch_its_own_size`

`diff c_cases.prepackscratch.txt c_cases.txt` shows that line and no other.

**No recorded NUMBER changed**: `numeric`, `math values`, `saved-model
bytes`, `thread independence` and `exact against enumeration` pass
unre-recorded.

### What changed, and why the bytes do not

Every finalized table is offered the dictionary form. The pass that learns
its distinct values sized its hash table and its dictionary for 65,536
values whatever the table held: half a megabyte cleared and half a megabyte
taken, eight times a finalize. A table cannot hold more distinct values than
it has cells, so the scratch is now sized for `min(cells, 65,536)`.

The dictionary is filled in order of first appearance and the indices are
read back from it, so the size of the hash table decides where a value is
looked for and nothing about what is found. The limit at which the form is
abandoned is the same number, reached by the same tables. Saved models are
the same bytes, which the gate checks.

### What the test holds

One re-finalize of a clonal family (24 nucleotide sequences, order 3, a model
of 28 kB) asked `malloc` for 5.0 MB before and 0.76 to 1.0 MB after, over the
thread plans tried. The bound is four worst-case dictionaries, half of what
the dictionaries alone came to; what is left is the model's own scratch.
Written first and watched to fail at 5,017,824 bytes.

### What it bought

Nucleotides, order 3, one length of 48, one thread, strengths given:

| sequences | before | after |
|---|---|---|
| 1 | 0.56 ms | 0.45 ms |
| 15 | 1.35 ms | 0.61 ms |
| 100 | 2.08 ms | 0.95 ms |

and the same saving in a build that fits its strengths: with the shared cell
terms before it, 1.80 -> 0.61 ms at one sequence and 11.61 -> 6.04 ms at a
hundred. The 46 models recorded as hex floats are identical, at one thread
and at eight.

`make test`: 563 tests, 563 passed.

Previous version kept as `c_cases.prepackscratch.txt`.

# Why the C test inventory was re-recorded for the walk's rows

Re-recorded 2026-12-12, for a cross-model walk that reads both models
through their rows' homes and exponentiates the source's weights once per
source state (`src/native/math/cross_spectrum.c`).

### `c_cases.txt`: 563 -> 564

One test added, replacing nothing:

- `test_the_walk_reads_both_models_through_their_homes`

`diff c_cases.prewalkhomes.txt c_cases.txt` shows that line and no other.

**No recorded NUMBER changed**: `numeric`, `math values`, `saved-model
bytes`, `thread independence` and `exact against enumeration` pass
unre-recorded.

### What changed, and why the bytes do not

Two things, both about work the walk repeated.

Every layer asks each model for the rows of the states it has reached. On a
sparse model a row nothing was observed at is found by walking to its nearest
observed ancestor, and the walk did that at every layer of every call, for
the source as well. It now reads both through `beam_rows_view`, as the
whole-model analytics do: the homes are resolved once and kept by each
model's cache, so a background that thousands of families are tested against
is resolved once. A home names the row the walk returns (`dp/row_home.c`,
and `test_row_home.c` holds that), so the weights are the same doubles.

An edge used to take `exp` of the source's weight for itself. Every state of
the scored model that agrees in the residues the source keeps has the same
source state and so the same number to exponentiate: 216 states over 36, or
over one, where a family is tested against a background of lower order. The
source's layer is now turned into factors once, in place. A dead cell is
marked -1, which no exponential is, so an edge is skipped exactly where it
was -- by its weight being -inf, not by a factor having underflowed to zero.
Above 4,096 cells the pass is shared by the team, since on a source of the
scored model's own order it is as many exponentials as before.

### What the test holds

The walk is run under a budget that leaves neither model's cache room for
the homes, where it reads the models as it always did, and again with room:
a capped tail split, a capped tail rounded down and a whole grid must be the
same bytes, and each run must have taken the path it stands for -- no homes
held after the first, both models' held after the second. Written first and
watched to fail on the second of those.

The factors have no test of their own: they are a rearrangement under tests
that already pin them. Mutated to check that they do -- an exponent off by
one part in ten million fails five tests of `test_cross_spectrum`.

Beside the gate, 28 cases were recorded as hex floats before the change and
compared after it, at one thread and at eight: families of 1 to 60 sequences
against backgrounds of order 0, 2 and 3 at three grid sizes, capped and
uncapped, the uncapped null in both tails, and amino-acid models sparse and
dense against a same-order and a lower-order source. All identical.

### What it bought

One thread, the walk alone, both models already read once:

| | before | after |
|---|---|---|
| a family of 15, nt order 3, against an order-2 background | 0.54 ms | 0.46 ms |
| nt order 6, length 45 | 371 ms | 271 ms |
| aa order 4 against order 2, length 15 | 2.50 s | 2.27 s |
| aa order 4 against order 4, length 15 | 2.86 s | 2.78 s |

A first call on models nothing has read is unchanged within the noise of the
measurement: it is dominated by what it already did.

`make test`: 564 tests, 564 passed.

Previous version kept as `c_cases.prewalkhomes.txt`.

# Why the C test inventory was re-recorded for the remembered extremes

Re-recorded 2026-12-12, for a model that remembers `accumulator_max` and
`surprisal_range` once it has swept for them (`src/native/math/extrema.c`,
`src/native/memory/live_cache.c`).

### `c_cases.txt`: 564 -> 569

Five tests added, all in the new `tests/native/test_extrema_memo.c`, none
replacing anything:

- `test_an_extreme_does_not_depend_on_the_threads`
- `test_a_remembered_extreme_is_answered_without_a_sweep`
- `test_a_refused_call_remembers_nothing`
- `test_a_changed_model_forgets_its_extremes`
- `test_forgetting_the_sweeps_forgets_the_extremes`

`diff c_cases.preextrema.txt c_cases.txt` shows those five lines and no
others.

**No recorded NUMBER changed**: `numeric`, `math values`, `saved-model
bytes`, `thread independence` and `exact against enumeration` pass
unre-recorded. A remembered extreme is the double the sweep returned.

### What changed

Two numbers size every grid laid over a model's surprisal, and each is a
max-plus sweep of every length. Every spectrum, histogram, calibration and
cross-model tail spaced automatically swept for them again, on the same
model, for the same number. They are now kept in the model's cache beside
the least cell, on the terms the jets are kept on: published only by a sweep
that succeeded, gone with the cache when the tables change, and forgotten by
`beam_live_cache_forget_sweeps`.

One thread, a cross-model tail asked a second time of the same pair:

| | before | after |
|---|---|---|
| aa order 4 against order 4, length 15 | 9.4 s | 2.8 s |
| aa order 3 against order 3, length 15 | 546 ms | 147 ms |
| nt order 6, length 45 | 2.74 s | 0.27 s |
| a family of 15, nt order 3 | 0.86 ms | 0.46 ms |

The first call is what it was.

### One existing test this would have emptied

`test_accumulator_max_ignores_an_earlier_threads_error` calls
`accumulator_max` twice on one model, planting a stale error code on every
worker in between, and requires the second call to succeed. Answered from
memory, the second call reaches no worker and the test passes whatever the
sweep does. It now forgets the sweeps before the second call.

Checked both ways against the defect it was written for, the per-sweep
`beam_clear_error()` in `accumulator_max_at` removed: with the forget it
fails ("a stale error on a worker was reported as this call's failure");
without it, it passes on the defect. This is the same hazard the jets
brought, and the reason every test here that means to compare two
computations of one model has to make the second one a computation.

The others were read and stand: the out-of-memory sweep test and
`test_rows_view.c` drop the cache before each call; `test_rescale.c`,
`test_check.c` and `test_mellin_many.c` ask each model once; the Python
budget tests drop the caches in a fixture before every test. Every way a
model's tables can change -- observing more, new strengths, add, subtract,
posterior, tempering -- was checked from Python to give the extremes of the
same model built without having been asked first.

### Mutated

A refusal's zero published: `test_a_refused_call_remembers_nothing` fails.
The forget leaving the extremes: `test_forgetting_the_sweeps_forgets_the_
extremes` fails. The range published with its ends swapped:
`test_a_remembered_extreme_is_answered_without_a_sweep` fails. Restored, all
five pass.

`make test`: 569 tests, 569 passed. The Python suite: 1532 passed, 2
skipped. The 46 models and 28 cross-model cases recorded as hex floats are
identical, at one thread and at eight.

Previous version kept as `c_cases.preextrema.txt`.

# Why the inventories were re-recorded for `BEAM.advanced`

Re-recorded 2026-12-12, for a module through which a caller hands a model a
value it would otherwise sweep for (`src/BEAM/advanced.py`).

Lists of names only. **No recorded NUMBER changed**: `numeric`, `math
values`, `saved-model bytes`, `thread independence` and `exact against
enumeration` pass unre-recorded, and nothing a model does changes for a
caller who does not import the module.

### `python_api.txt`: 401 -> 408

`advanced` joins `__all__`, and seven lines describe it:

    module advanced:
      class Known(value, source)
      class Mismatch(supplied, computed)
      QUANTITIES = ('accumulator_max',)
      def known(model: 'BeamModel') -> 'dict[str, Known]'
      def provide(model: 'BeamModel', **values: 'float') -> 'None'
      def verify(model: 'BeamModel') -> 'dict[str, Mismatch]'

No line of any class changed: `BeamModel` gained nothing, which is the point
of a module of its own.

`check.py` had to learn what a module is to write those lines. A module in
`__all__` fell through to the function case and was recorded as
`def advanced(?)`, its existence pinned and nothing it offers. It is now
recorded by what it exports. A class is recorded by the NAMES of what it is
made from and not by its signature: a NamedTuple's fields render as
`ForwardRef('float')` on 3.11 to 3.13 and as `float` on 3.14, which would
have pinned this file to the interpreter that wrote it -- the fault the
python-API section above was written about, by another road. The seven lines
were produced on 3.11, 3.12, 3.13 and 3.14 before recording and are
byte-identical on all four (sha256 3b398af4e40fc338 of the module's block as
rendered by a stand-in with the same declarations).

### `pytest_cases.txt`: 1534 -> 1561

The 27 cases of `tests/suites/model/test_advanced.py`, none replacing
anything.

### `c_cases.txt`: 569 -> 570

- `test_a_supplied_maximum_is_answered_and_marked`, in
  `tests/native/test_extrema_memo.c`.

### The three lists kept by hand

Three names each, all additions: `accumulator_max_forget`,
`accumulator_max_held` and `accumulator_max_supply` in `cbeam_methods.txt`;
`beam_model_forget_accumulator_max`, `beam_model_held_accumulator_max` and
`beam_model_supply_accumulator_max` in `c_public_symbols.txt` and
`c_symbols.txt`. None of the three bindings releases the GIL -- each is a few
loads under the cache's lock -- so `gil_regions.txt` did not move.

## What it is for

A pipeline that builds models by the thousand often knows a model's
`accumulator_max` already: it built the same model in an earlier pass. The
sweep that finds it costs about what the build does. `provide` hands the
number over, `known` says what a model holds and whether BEAM computed it or
it was supplied, and `verify` recomputes what was supplied and reports what
differs, to the bit.

A supplied value is used as given. It cannot be checked without the sweep it
is there to spare, so the design keeps a wrong one findable instead: it is
always marked as supplied; if the model has ALREADY computed the value,
`provide` compares for nothing and refuses a different number, naming both;
and it lives exactly as long as what the model remembers for itself, in the
same cache, dropped by the same calls.

## What it is held to

The Python tests were written first and failed at import. They hold that a
supplied value is answered under a budget no sweep fits in, while a model
handed nothing is refused under it; that a cross-model tail laid out from a
supplied value is the tail laid out from a computed one, to the bit; that
every way a model can change, and `drop_caches`, and `copy`, leaves nothing
supplied behind; that what cannot be a maximum, or is not a number, or is not
a quantity the module takes, is refused with the model undisturbed; that
`verify` finds nothing wrong with a right value, names a wrong one, and
leaves the model holding BEAM's own; and that none of the three names is on
`BeamModel`.

Mutated: `provide` overriding what BEAM computed, `verify` comparing without
recomputing, a non-number converted instead of refused, and the cache holding
a supplied value as computed. Each fails the test written for it (one, two,
two and one failures). Restored, all pass.

`make test` and `make checked`: 570 tests, 570 passed.

Previous versions kept as `python_api.preadvanced.txt`,
`pytest_cases.preadvanced.txt` and `c_cases.preadvanced.txt`.

# Why the inventories were re-recorded for the fast search for the strengths

Re-recorded 2026-12-12, for a second search for the prior's strengths that a
caller may choose model by model (`BEAM_FIT_FAST`; `BEAM.advanced.build`,
`set_fit`, `fit`).

Lists of names only. **No recorded NUMBER changed**: `numeric`, `math
values`, `saved-model bytes`, `thread independence` and `exact against
enumeration` pass unre-recorded. That is the requirement this was built
under, and the first thing its tests hold: a model nobody asked this of is
fitted by the standard search and is the bytes it always was.

### `python_api.txt`: 408 -> 412

Four lines in the `advanced` module's block, and none anywhere else:

    FITS = ('standard', 'fast')
    def build(sequences, *, fit: 'str', abundances=None, **config) -> 'BeamModel'
    def fit(model: 'BeamModel') -> 'str'
    def set_fit(model: 'BeamModel', fit: 'str') -> 'None'

`BeamModel` gained nothing: its constructor has the signature it had.

### `pytest_cases.txt`: 1561 -> 1573

Twelve cases in `tests/suites/model/test_advanced.py`.

### `c_cases.txt`: 570 -> 577

The seven tests of the new `tests/native/test_fast_fit.c`.

### `gil_regions.txt`: one line renamed

`model_bindings.c::py_build planned` is now `model_bindings.c::build_fitted
planned`. The constructor's build moved, whole, into a function that takes
the search as an argument, so that `build_fit` can set it before the first
fit; `py_build` calls it with the standard search. The region is the same
region, planned as it was.

### The three lists kept by hand

`build_fit`, `fit` and `set_fit` in `cbeam_methods.txt`; `beam_model_fit` and
`beam_model_set_fit` in `c_public_symbols.txt` and `c_symbols.txt`.

## What it is

After the changes above that left every value alone, what remained of a
small model's fit was its evaluations of the evidence -- about 370 a build --
and fewer of those is a different search and a slightly different strength.
So it is not the default, and never becomes it by accident: the standard
search, `evidence_argmax`, is not edited, and the fast one is a function
beside it that a model reaches only through a mode set on that model. The
mode is a runtime field, zero for standard, outside the configuration and
outside the file.

The fast search maximises the same quantity, evaluated by the same code: a
grid a decade apart (sixteen of the standard grid's own sixty-one points),
then Brent's method in the two cells around the best, to the standard
search's tolerance. Where the coarse values do not rise once and fall once it
hands the level to the standard search. It keeps nothing between fits.

## What it is held to

Written first, C and Python:

- a model is standard unless asked: the fast search is counted, and the count
  is zero over models built, grown and re-fitted the ordinary way;
- a standard model built before, between and after fast ones is the same
  bytes each time, and so is one switched to fast and back;
- a fast fit is the standard one to the fourth digit of a strength (within
  3e-4 in the log; 1.0e-4 is the worst seen) and within 1e-3 nats of a score
  (2e-5 the worst seen in the suite, 8e-5 on sixty families of a real
  repertoire);
- it evaluates the evidence at most two fifths as often: 1,059 against 3,255
  over the suite's families;
- it is a function of the counts: a family built in one step, grown in three
  and fitted by another team are the same bytes;
- more than one peak is the standard search, to the bit;
- the choice survives `copy`, is not in a saved file, and `build` takes
  everything the constructor takes.

On the strength bound. It was first written as 1e-4 and failed at 1.02e-4,
and the bound was moved only after measuring why: near its maximum the
evidence is so flat that moving a strength by 1e-4 in the log lowers the
objective by 1e-9 to 5e-7 nats out of a value in the thousands, below the
rounding of the sums being compared. Where either search stops inside that
stretch is its own accident; a strength is not defined more finely than that
by any search, and the model is as insensitive to it as the evidence is.

Mutated, each failing the test written for it: every model taking the fast
search (four failures); more than one peak not handed over; the search
starting where the last one ended, which is the cheaper search this
deliberately is not ("a family grown in steps is not the family built in
one"); a copy not given its original's search; `build` not setting the
search; `build` not telling the cost warning about its frame.

One gap found by use and not by the tests as first written: `build` was
first made on the streaming builder, which has no `lengths=`, and the first
real caller passes `lengths="observed"`. It is the constructor itself now,
told for one construction how its model searches, and
`test_build_takes_everything_the_constructor_takes` holds that.

`make test`: 577 tests, 577 passed.

Previous versions kept as `python_api.prefastfit.txt`,
`pytest_cases.prefastfit.txt`, `c_cases.prefastfit.txt` and
`gil_regions.prefastfit.txt`.

# Re-recorded 2026-12-13: a test that every public name has a docstring

The Python test inventory, 1573 -> 1574 lines. One line added, none removed:

    tests/suites/test_public_docstrings.py::test_every_public_name_has_a_docstring

## What it is

`help(model.pseq)` is the documentation most users read first. Eleven public
members answered it with a signature and nothing else: `BeamQuery.model`,
`Condition.length`, `Condition.alphabet`, `DepthMatchedProfiles.n_repertoires`
and `.n_orders`, `Histogram.total_mass`, `.normalized_weights`, `.variance` and
`.std`, and `piece` on `RepertoireLikelihood` and `PairLikelihood`. Each has
one now, and the test holds every name in `BEAM.__all__`, and every public
method and property of the classes among them, to having one. It failed on
exactly those eleven before they were written.

## What else changed, and why no number did

Comments and docstrings only. No function body, no signature and no recorded
value moved: the gate's other checks pass unchanged.

`header_file_refs_historical.txt` loses one entry of `grid.h`, and the
paragraph that explained the
category it was the only member of (a pointer into a different source tree).
The comment in `grid.h` that named the file is gone, so the exception is no
longer needed, and the gate fails on a recorded exception nobody uses.

Previous version kept as `pytest_cases.predocstrings.txt`.

# Re-recorded 2026-12-15: `BEAM.llms_txt()`, the API index for a language model

The public API, 412 -> 413 lines: `__all__` gains one name, and one line is
added,

    def llms_txt() -> str

The Python test inventory, 1574 -> 1577 lines. Three added, none removed:

    tests/suites/test_llms_txt.py::test_it_returns_the_index_that_shipped_with_the_package
    tests/suites/test_llms_txt.py::test_it_names_everything_the_package_exports
    tests/suites/test_llms_txt.py::test_the_opening_example_runs_as_written

## What it is

A language model asked to use BEAM has to learn what exists and how to call
it, and the documentation site is long. `src/BEAM/llms.txt` lists every public
class, method and function with its signature and the first paragraph of its
docstring, in the llms.txt convention. It ships in the wheel, where
`BEAM.llms_txt()` returns it without a network, and the site serves the same
file as `/llms-api.txt`.

It is generated by `docs/tools/build_llms_api.py` and committed, because the
site is built without a Python that could generate it. So it can fall behind
the code, and what holds it is `verification/tests/test_llms_api_is_current.py`,
which regenerates it and compares. That check runs on a different interpreter
from the one that wrote the file, so the generator renders signatures from
parameter names, kinds and plain defaults rather than from an interpreter's
own spelling: the file written on Python 3.14 was confirmed identical on 3.11.

## What it is held to

- it returns the packaged text, the same on every call;
- every name `import BEAM` exports is in it;
- the opening example in it runs as written, on a small model.

No existing function, signature or recorded number changed.

Previous versions kept as `python_api.prellmstxt.txt` and
`pytest_cases.prellmstxt.txt`.

## The public headers say what is true today (2026-12-15)

No recorded number changed. `header_file_refs_historical.txt` loses
`errors.h:model/prism.c`: the comment in `include/beam/errors.h` no longer
tells the story of a file that was removed, so the header names no file that
is absent from the tree. Three notes in `include/beam/model.h` that explained
the current design by two earlier ones were shortened the same way.

The dated records in this folder, this one included, now say "the earlier
build" and "the cluster node" where they named the code base BEAM came from
and the machines measurements were made on. Every number, checksum and date
is as it was.
