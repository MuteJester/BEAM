# BEAM C benchmarks

Measures BEAM's C functions directly, without Python in the way, and reports
where time and memory go at a stated workload. Every number in a report comes
from the harness; nothing is looked up from a table of expectations.

```
./benchmarks/run                         all benchmarks, aa K=4 L=27, 20k-sequence synthetic corpus
./benchmarks/run --suite math,mixture    some suites           (--filter, --exclude also take lists)
./benchmarks/run --corpus-file seqs.txt  fixtures trained on real sequences, one per line
./benchmarks/run --threads 1             one thread: stable to ~2% between processes
./benchmarks/run --check                 every benchmark once on a tiny workload; exit 1 on any error
./benchmarks/run --audit                 public functions no benchmark times; exit 1 if any
./benchmarks/run --inspect beam_model_entropy     locations, the benchmarks that time it, latest numbers
./benchmarks/run --sweep --filter dp:: --sweep-threads 1,4,16    scaling in L, K and threads
```

A run writes `runs/run_<id>.json` (raw per-call samples, environment, build
hashes), `runs/report_<id>.html` (offline, self-contained) and prints a
summary. `runs/latest.json` and `runs/latest_report.html` point at the newest.

## Testing a change (A/B)

```
./benchmarks/run --save-binary before         # on the baseline build
# ...edit BEAM...
./benchmarks/run --ab before --suite math     # builds the change, alternates before/after processes
```

The harness links `libbeam.a` statically, so a saved binary is a frozen copy of
the old library. `--ab` runs `--rounds` (default 4) processes per side,
alternating which side goes first, and calls a benchmark faster or slower only
when the exact two-sided Mann-Whitney test on the per-process medians gives
p <= 0.05 and the change is at least 1%.

Why processes and not samples: on the development machine (i7-10700F, 8 cores /
16 threads, intel_pstate dynamic clock with turbo) the same binary's median moved between
processes by up to 1.8x for a 3 ms multi-threaded kernel and 2.8x for a 20 ms
one, against about 2% at one thread. Samples inside one process do not see that
variation, so their confidence interval cannot support a verdict.
`--compare RUN.json` of two single runs therefore lists differences only.

What a verdict means: the two binaries differ in speed on that benchmark. For
nanosecond-scale benchmarks that includes code layout -- a test that changed
only the loop counts of three benchmarks also moved three untouched ones in the
same file by 5-12%. Treat a few-percent change on a function that runs in
nanoseconds as layout until a second, unrelated rebuild reproduces it.

## What one measurement is

Each benchmark is a C function: setup, exactly one `BEAM_TIMED_BLOCK`,
teardown. Per benchmark the harness runs:

| phase | what happens |
|---|---|
| cold | every fixture's caches are dropped, then one call, memory tracked: the first-call cost, live-cache construction included |
| warm-up | more calls until `--warmup-time` (0.2 s) has passed, and at least one whenever the cold call took under a second (a cold call slow only for building caches must not set the calibration) |
| calibrate | a call faster than `--target-window` (2 ms) is repeated inside one timing window (`reps`), so clock overhead is noise; benchmarks marked `BENCH_SINGLE_SHOT` (their body mutates state) are never batched |
| memory | one tracked call (the first sample, when `reps` = 1) |
| samples | at least `--min-samples` (3), then more until `--time-budget` (2 s) is spent or `--samples` (20) are taken; a cold call over `--slow-call` (30 s) gets one sample |

Every reported time is wall-clock **per call** of the timed body, from
`CLOCK_MONOTONIC_RAW`. Wall time because most analytics are OpenMP regions and
the caller waits for the whole region.

**Correctness is checked.** The harness clears BEAM's thread-local error before
the window and reads it after, and `BENCH_CHECK` records any non-OK return.
A failing benchmark is `ERROR` with BEAM's message, and its time is never
ranked. `BEAM_ERR_BUDGET` is reported as `REFUSED`: a real answer about the
workload (the message says how much memory the call wanted). A benchmark that
crashes the harness is `CRASHED`; the runner restarts the harness past it.

**Memory** is exact for every block BEAM allocates: `malloc`, `calloc`,
`realloc`, `aligned_alloc` and `free` are wrapped at link time. Each block
records the timing window it was allocated in, and a free counts only against
that window:

- peak heap: the most bytes allocated in the call and live at once
- left allocated: allocated in the call and still live at its end (results, caches)

## Workload

One corpus and the models built from it, for exactly the alphabet, order and
lengths asked for; a fixture that cannot be built fails the run rather than
being substituted. `--length L` is the per-length argument and also the
model's max_length unless `--max-length` is given. The synthetic corpus is
CDR3-like (V-side prefix, random junction, J-side suffix, about 15 residues;
codons for nt). The mixture, add, subtract and posterior benchmarks use a
second model trained on a different corpus.

Corpus size does not change trellis analytics: under the hierarchical prior
every string has support, so the trellis is full either way (a 30-sequence and
a 50,000-sequence model timed within 6%). It changes observe, finalize, add,
subtract, posterior and save/load.

## Reading a report

- **Slowest per call** ranks time per call at this workload. It does not know
  how often a function is called in practice.
- **First call** vs **median**: a large gap is first-use cost, usually the live
  cache; the observation says how much the first call left allocated.
- **Flags**: `noisy` (IQR > 10% of the median), `few samples` (< 5),
  `single sample`, `timer floor` (single-shot call within 50x the clock
  overhead: an upper bound), `retains memory` (a warm call leaves memory
  allocated), `contended` (see below).
- **Contended**: per benchmark the harness reads the CPU time of the whole
  machine (`/proc/stat`) and of itself (`/proc/self/stat`). When other
  processes used more than 0.5 CPU and the two together exceeded the physical
  cores, threads shared cores and the time may be inflated -- up to about 2x
  for short multi-threaded kernels on the development desktop, whose background
  alone is 0.3-2 CPUs. Contended results stay in rankings (marked `*`); run on a
  quiet machine, or use `--ab`, before treating them as exact.
- **Coverage** is read from the sources at report time: a public function is
  covered when some benchmark calls it inside its timed block.
- **Warnings** name what weakens a run: dynamic clock speed, background load, a library
  built from uncommitted files (then the commit does not identify the code;
  the libbeam sha256 does).

## Hardware counters

Not collected by the harness: with `perf_event_paranoid` above 2 an ordinary
user cannot read them, and per-thread counters would miss OpenMP workers
anyway. To profile one benchmark:

```
sudo sysctl kernel.perf_event_paranoid=1
perf stat -e cycles,instructions,cache-misses,branch-misses -- \
    ./build/benchmarks/beam_bench --filter math::entropy --samples 5
perf record -g -- ./build/benchmarks/beam_bench --filter math::entropy --samples 5
```

## Adding a benchmark

Write it in any file under `c/suites/` (new files are built automatically):

```c
BEAM_BENCHMARK(math, entropy, "Exact Shannon entropy of the model") {
    BENCH_MODEL(ctx, m);                  // the workload's model, or fail
    double h = 0.0;
    BEAM_TIMED_BLOCK(ctx) {
        BENCH_CHECK(ctx, beam_model_entropy(m, &h));
    }
    BENCH_KEEP(h);
}
```

- Size every output buffer from the header's contract (it usually depends on
  the model's max_length, not on L) and take it from `BENCH_SCRATCH`.
- A call that allocates a result frees it inside the block, or repeated calls leak.
- Mark it `BEAM_BENCHMARK_EX(..., BENCH_SINGLE_SHOT)` if a second call on the
  same state would do different work (observe, compact, subtract, temper).
- Run `./benchmarks/run --check` and `--audit`.

## Files

```
benchmarks/
  run                      entry point (python/runner.py)
  Makefile                 harness build; always consults the root Makefile for libbeam.a
  c/main.c                 harness: options, measurement protocol, JSON-lines output
  c/bench_framework.h      BEAM_BENCHMARK, BEAM_TIMED_BLOCK, BENCH_* helpers
  c/bench_memory.[ch]      allocator wrapping with per-window accounting
  c/bench_fixtures.[ch]    corpus and models for the requested workload
  c/suites/*.c             the benchmarks
  python/runner.py         build, provenance, crash recovery, run file, --ab
  python/analysis.py       statistics, flags, observations, rankings, comparisons
  python/bench_sources.py  locations and coverage, read from the sources
  python/sweep_runner.py   --sweep
  python/inspect_tool.py   --inspect
  python/audit_coverage.py --audit
  python/function_catalog.py  signatures and one-line purposes (reference only)
  python/dashboard/        terminal summary, HTML report
  runs/                    run files, reports, raw harness output, saved binaries (gitignored)
```
