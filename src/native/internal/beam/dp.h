/**
 * @file dp.h
 * @brief Dynamic-programming entry points shared across files.
 *
 * Internal to src/native/. Not a public header and not installed.
 * Included through beam/internal.h, which is the umbrella every
 * translation unit still uses; include this directly only once the
 * owning file has been narrowed to it.
 */
#ifndef BEAM_INTERNAL_DP_H
#define BEAM_INTERNAL_DP_H

#include "beam/model.h"
#include "beam/model_state.h"
#include "beam/table_access.h"
#include "beam/memory.h"

/* ── The per-layer rescale ───────────────────────────────────── */

/**
 * Crossings of the one invariant the linear sweeps depend on, since the last
 * reset. Zero at all times on every configuration measured; see rescale.c for
 * why that is checked rather than assumed, and for how little margin there is.
 *
 * A test hook, not a diagnostic for callers, and not thread-safe to read while
 * a sweep is running.
 */
unsigned long long beam_rescale_flushes(void);
void beam_rescale_flush_reset(void);
void beam_rescale_note_flush(void);

/**
 * Divide one accumulator by its layer's scale, noticing a value that vanishes.
 *
 * Bit-identical to `v / nmax`, which it has to be: these sweeps are pinned to
 * the last bit by `verification/check.py`, so a guard that computed the
 * quotient any other way -- multiplying by a reciprocal, say -- would move
 * every recorded number in the library and the guard would be indistinguishable
 * from a regression.
 *
 * Pass only accumulators that carry MASS. A jet's higher moments and the
 * expectation semiring's weighted sum can legitimately be zero or negative
 * without the state being dead, and flagging those would report a loss that
 * did not happen. Their companion mass vector is the one to guard.
 */
static inline double beam_rescale(double v, double nmax) {
    const double out = v / nmax;
    /* Predicted not-taken and never yet taken; the atomic is behind it. */
    if (out == 0.0 && v > 0.0) beam_rescale_note_flush();
    return out;
}

/* ── Cross-file helpers ──────────────────────────────────────── */

/**
 * Mixed log-weight of one residue in one direction, before the direction
 * weight is applied. `ctx_wide`, `ctx_mid` and `ctx_len` are pre-packed
 * context indices of order `order`, 3 and 2 respectively.
 */
double beam_mix(const BeamModel *m, BeamDir dir, uint32_t depth,
                    uint32_t ctx, uint32_t x);

/**
 * Edge weights of one DAG layer: `out[state * 20 + x]`, the full weight of
 * emitting `x` from `state` at position `i` of a length-`len` sequence.
 * Includes the forward term for the residue being emitted and the backward
 * term for the residue emitted `order` steps ago, which only now has its
 * complete right-hand context.
 *
 * `out` must hold `n_states * 20` doubles.
 *
 * `out_max`, if given, receives the largest weight in the layer. Every sweep
 * needs it to rescale, and computing it here costs nothing while the values
 * are still in register: computing it afterwards means a second pass over 31
 * MB per layer, which measured at a fifth of the sweep. A maximum is
 * order-independent, so the fused value is bit-identical to the separate one.
 * `-INFINITY` means the layer has no live edge at all.
 */
/** The layer's maximum edge weight, computed without building the layer. */
double beam_layer_max(const BeamModel *m, uint32_t i, uint32_t len);

void beam_layer_weights(const BeamModel *m, uint32_t i, uint32_t len,
                            double *out, double *out_max);

/**
 * As above, but skipping states `alive` marks dead. When `out_max == NULL`,
 * this is safe only where the caller provably never reads a dead row. When
 * `out_max != NULL`, the maximum is over the MARKED states only -- the rows it
 * builds -- not over the whole layer, in either storage form. That is the
 * right rescale for a caller that consumes only those rows, and the only one
 * that does not defeat the point of marking: under the hierarchical prior
 * every state is live, so an all-state maximum would build the whole layer.
 * `beam_layer_max` is the all-state maximum when that is what is wanted.
 */
void beam_layer_weights_live(const BeamModel *m, uint32_t i, uint32_t len,
                                 double *out, double *out_max,
                                 const uint8_t *alive);

/**
 * Weights of the 20 edges leaving ONE state, identical to the corresponding
 * row of `beam_layer_weights`.
 *
 * For a consumer that visits states in an unpredictable order — the
 * best-first search in `algorithms/top_k.c` is the only one — building the
 * whole layer to
 * read one row of it is 3.9 million wasted edges per visit.
 */
void beam_state_weights(const BeamModel *m, uint32_t i, uint32_t len,
                            uint32_t state, double *out);

/**
 * Sink weights: `out[state]`, settling the backward terms of the final
 * `min(order, len)` residues, which never get a full right-hand context
 * during the walk. `out` must hold `n_states` doubles.
 */
void beam_tail_weights(const BeamModel *m, uint32_t len, double *out);

/**
 * The largest `q * w` among the edges a tilted sweep will actually use.
 *
 * A tilted sweep rescales its layer by the maximum of the TILTED weights, and
 * for `q >= 0` that is `q * wmax`, since `q * w` rises with `w`. For `q < 0`
 * it rises as `w` FALLS, so the maximum sits at the smallest weight and
 * `q * wmax` is a minimum instead. Rescaling by it makes every
 * `exp(q * w - qmax)` an `exp` of a large positive number, and the layer
 * overflows to infinity.
 *
 * That is not a theoretical concern. Three sweeps did exactly this, and in the
 * open world of an earlier build, with backoff off, unobserved cells sat at
 * `ln(1e-300)`, so any `|q| > 1.03`
 * overflowed. `beam_model_log_mellin(-5)` returned `-inf` and
 * `beam_model_hill_number(-5)` returned `0.0`, both with BEAM_OK, where the
 * true values are finite; and at `q = -1.5` the answer came back finite and
 * WRONG, which is worse. `beam_betas_tilted` never had the defect because it
 * maximises the tilted quantity directly.
 *
 * Free when `q >= 0`, which is every quantity BEAM computes by default: the
 * caller has already found `wmax`, and this returns `q * wmax` without
 * looking at the layer. Only a negative tilt pays for the scan.
 *
 * `cur` restricts the scan to states the sweep has reached, whose edges are
 * the only ones that enter any sum. Returns `-INFINITY` when no reached state
 * has a live edge.
 */
static inline double beam_tilted_layer_max(const double *w, const double *cur,
                                           uint32_t n_states,
                                           uint32_t n_residues,
                                           double q, double wmax) {
    if (q >= 0.0) return q * wmax;
    double wmin = INFINITY;
    for (uint32_t s = 0; s < n_states; ++s) {
        if (cur && cur[s] == 0.0) continue;
        const double *row = w + (size_t)s * n_residues;
        for (uint32_t x = 0; x < n_residues; ++x)
            if (row[x] != -INFINITY && row[x] < wmin) wmin = row[x];
    }
    return wmin == INFINITY ? -INFINITY : q * wmin;
}

/** Compute `log_z[len]`. Returns BEAM_OK or an allocation error. */
/* `layer_logmass`, when non-NULL, receives `len` entries: the running log of
 * the trellis mass once residue i has been emitted, with the sink folded into
 * the last. Differencing it gives the per-layer factors log Z is a product of,
 * and the differences telescope to `*out` exactly. */
BeamError beam_compute_log_z(BeamModel *m, uint32_t len, double *out,
                             double *layer_logmass);

/**
 * Backward values of the trellis: `beta[i][state]`, the log of the total
 * weight of every completion from `state` at layer `i`. `beta` must be an
 * array of `len + 1` pointers, each to `n_states` doubles.
 */
/*
 * ALL THREE TAKE THE CALLER'S ACCOUNT, and that is the whole point of the
 * parameter. Each allocates a layer of edge weights -- `S * R` doubles, 31 MB
 * on an order-4 amino-acid model -- for the duration of the sweep, while the
 * caller is already holding a backward field it charged for separately. Two
 * checks against the same budget are not a budget: measured on an order-4
 * model, a 33.65 MB budget admitted a top-k search that held 46.87 MB, 39%
 * over, because the field passed one check and the layer passed the other.
 *
 * There is no null-account form. An optional account is what `positional.c`
 * had first, where the reader tested for null and the writer did not, and the
 * one caller that passed nothing dereferenced it.
 */
BeamError beam_betas(const BeamModel *m, uint32_t len, double **beta,
                     BeamMemAccount *acct);

/**
 * Backward values of the `q`-TILTED trellis, i.e. with every edge weight
 * scaled by `q` before exponentiating. `q = 1` reproduces `beam_betas`.
 *
 * Needed wherever a posterior under a tilted law is required, such as
 * attributing surprisal to depths at `q != 1`.
 */
BeamError beam_betas_tilted(const BeamModel *m, uint32_t len, double q,
                            double **beta, BeamMemAccount *acct);

/**
 * `best[i][s]`: the weight of the BEST completion from state `s` at layer `i`,
 * sink term included. Max-plus where the two above are log-sum-exp.
 *
 * Which one guides a top-k search is the difference between a second and a
 * minute. `acc + beta` bounds the best completion from above but not tightly
 * -- beta sums over every completion, so on a 194,481-state trellis it
 * overshoots by many nats and the frontier degenerates towards breadth-first,
 * expanding millions of prefixes that can never win. `acc + best` is the exact
 * weight of the best completion, so the pop order is the true order and every
 * expansion is one the answer needed.
 *
 * Exactness is unchanged and so is the reported probability: at the final
 * layer there is nothing left to choose, so `best[len]` IS the sink weight,
 * exactly as `beta[len]` is.
 *
 * It differs from its two siblings in three ways and each is deliberate: the
 * semiring, the absence of a tilt, and that it visits only the states the
 * forward frontier reached. That last one means `best[i][s]` is `-INFINITY`
 * for every unreached state, where `beta[i][s]` may be finite -- so the
 * relation between them is `best <= beta` and not equality outside the seed.
 *
 * `best` must hold `len + 1` rows of `n_states` doubles, which the caller
 * owns and budgets; this budgets only its own layer of edge weights.
 */
BeamError beam_best_completions(const BeamModel *m, uint32_t len,
                                double **best, BeamMemAccount *acct);

/**
 * Lengths the model actually generates.
 *
 * `finalize` zeroes the prior of any length whose trellis has no surviving
 * path, so a finite prior implies a finite partition function and this single
 * test is sufficient. Before that renormalisation the two could disagree, and
 * a length with prior mass but no support would poison every mean it entered.
 */
static inline bool beam_length_live(const BeamModel *m, uint32_t len) {
    return len >= 1 && len <= m->max_len && isfinite(m->log_pi[len]);
}


/* ── Moment jet ──────────────────────────────────────────────── */

/** Highest moment order the jet sweep carries. */
#define BEAM_MAX_MOMENT 16u

/**
 * One forward pass carrying `n_moments + 1` moments of the q-tilted law.
 *
 * The arithmetic here is a separate numerical path from `tilted_log_z` in
 * math/diversity.c even though both compute tilted quantities. They are not
 * to be consolidated on the grounds that they look alike: each has its own
 * regression value.
 */
/** Binomial coefficients up to `n`, for the moment recurrence. */
void beam_binomials(double c[][BEAM_MAX_MOMENT + 1], uint32_t n);

BeamError jet_sweep(const BeamModel *m, uint32_t len, double q,
                          uint32_t order, double *out_moments,
                          double *out_log_z);

/**
 * `jet_sweep` for every length in `work[0 .. nw)`, each written at its own
 * slot: the moments into `jets[L * (order + 1) ..]` and the log mass into
 * `lz[L]`. Slots of lengths not in `work` are left alone.
 *
 * The lengths the model already holds jets for at this tilt are copied out
 * of its cache (memory/live_cache.c) and only the rest are swept, as many at
 * once as the budget allows, and then remembered. A jet is a function of the
 * model, the length, the tilt and the order, so which of the two happened
 * does not show in a single bit of what is written.
 *
 * `what` names the sweep in a budget refusal and `failed` is the message
 * when a sweep fails, both as the caller worded them before this existed.
 */
BeamError beam_length_jets(const BeamModel *m, double q, uint32_t order,
                           const uint32_t *work, uint32_t nw,
                           const char *what, const char *failed,
                           double *jets, double *lz);

/**
 * The least log cell any row of `m`'s finalized tables holds: the smallest
 * value a lookup can return, whichever (depth, context, residue) it is for.
 *
 * `-INFINITY` as soon as one cell is dead, which is the question it exists
 * to answer -- see `beam_live_edges_all_finite`. A cell that is not a number
 * is passed over: it is not below anything.
 *
 * One pass over the stored rows -- every table of the hierarchy and the
 * uniform row, or the two dense tables -- and nothing is allocated.
 */
double beam_rows_least_cell(const BeamModel *m);

/**
 * Bytes `beam_row_home_install` allocates for `m`: one entry per top row,
 * per direction. 0 for a dense model, which has no rows to resolve.
 */
uint64_t beam_row_home_bytes(const BeamModel *m);

/**
 * Resolve every top row of both sparse tables once and install the answers
 * as `m->row_home`. Requires finalized tables. Returns false, installing
 * nothing, when the model is dense, the allocation fails or a table is too
 * large for the entry's slot field -- none of which is an error: lookups
 * simply keep walking the hierarchy, to the same rows.
 *
 * The caller answers for the budget (`beam_row_home_bytes`) and MUST call
 * `beam_row_home_drop` before anything changes or releases the tables.
 */
bool beam_row_home_install(BeamModel *m);

/** Release what `beam_row_home_install` installed. Safe when nothing was,
 * and when the homes are a view's, which are the cache's to free. */
void beam_row_home_drop(BeamModel *m);

/**
 * `m` as a reader should sweep it: a shallow copy in `*view` that carries the
 * rows' homes, held by the model's cache and built on the first call.
 *
 * Returns `view`, or `m` itself when there is nothing to carry -- a dense
 * model, one that already carries them, or a cache with no room. Either is
 * read the same way and gives the same rows. Nothing is released by the
 * caller: the homes live until the cache is dropped, which every change to
 * the tables does first. The view must not outlive the call that made it.
 *
 * For a reader that sweeps every length. The first call resolves every top
 * row, which one short query would not repay: on a nucleotide model at order
 * 6 and length 100 that is 0.2 s on one thread, and it saves a single
 * length's sweep 0.04 s.
 */
const BeamModel *beam_rows_view(const BeamModel *m, BeamModel *view);

/**
 * As `beam_rows_view`, but never the one that resolves them: the view if an
 * earlier reader left the homes in the cache, and `m` itself otherwise. For
 * a reader too short to repay them.
 */
const BeamModel *beam_rows_view_if_held(const BeamModel *m, BeamModel *view);

/**
 * Bytes `beam_row_lin_install` allocates for `m`: one double per cell of
 * every stored row, per direction -- every row of the table for a dense
 * model.
 */
uint64_t beam_row_lin_bytes(const BeamModel *m);

/**
 * Exponentiate every stored row once and install the result as `m->row_lin`.
 * Requires finalized tables, and for a sparse model the rows' homes
 * (`beam_row_home_install`), which are how a row finds its linear copy.
 * Returns false, installing nothing, when that is missing or the allocation
 * fails; a sweep then exponentiates the cells it reads, to the same weights.
 *
 * The caller answers for the budget and MUST call `beam_row_lin_drop` before
 * anything changes or releases the tables.
 */
bool beam_row_lin_install(BeamModel *m);

/** Release what `beam_row_lin_install` installed. Safe when nothing was. */
void beam_row_lin_drop(BeamModel *m);

/**
 * Whether the linear copy is worth making for ONE sweep of `length`.
 *
 * Installing it exponentiates every cell of every stored row; a sweep
 * without it exponentiates each edge it reads. The copy repays itself when
 * it has no more cells than the sweep has edges, and costs more than it
 * saves otherwise -- in memory as well: on the foundation model it is 852 MB
 * for a sweep that reads 58 million edges of a 107-million-cell copy. Either
 * way every factor comes from `beam_lin_cell`, so the result is the same.
 */
bool beam_row_lin_repays(const BeamModel *m, uint32_t length);

/**
 * Install as much of the two as fits the memory budget beside `beside` bytes
 * the caller is about to hold, and return what was installed, in bytes.
 * `beam_row_scratch_drop` releases both.
 */
uint64_t beam_row_scratch_install(BeamModel *m, uint64_t beside);
void beam_row_scratch_drop(BeamModel *m);

/**
 * Peak bytes one `beam_compute_log_z` sweep holds, from the same expression
 * it allocates from.
 *
 * Here rather than beside the allocation because there are now two callers
 * that must agree: the sweep, which refuses a length it cannot fit, and
 * `beam_model_finalize`, which divides the budget across the lengths it runs
 * concurrently. Two copies of this arithmetic would drift, and the direction
 * they would drift in is a driver that admits more lengths than the sweep
 * will accept.
 *
 * The layer of edge weights dominates: `S * R` doubles is 31 MB on an order-4
 * amino-acid model and grows with the alphabet's ceiling order, while the
 * state vectors and the frontier index arrays are linear in `S`.
 */
static inline uint64_t beam_logz_sweep_bytes(uint32_t n_states,
                                             uint32_t n_residues,
                                             uint32_t state_shift);

/**
 * The part of a sweep that is one LENGTH's: its two mass vectors, the two
 * frontier lists it swaps between, and the frontier regrouped by target,
 * which it keeps for as long as the frontier does not move.
 */
static inline uint64_t beam_logz_state_bytes(uint32_t n_states,
                                             uint32_t state_shift) {
    return 2ull * n_states * sizeof(double)
         + 2ull * n_states * sizeof(uint32_t)
         + (uint64_t)n_states * sizeof(uint32_t)      /* regrouped frontier */
         + (uint64_t)state_shift * sizeof(uint32_t)
         + ((uint64_t)state_shift + 1u) * sizeof(uint32_t);
}

/**
 * The part of a sweep that is one LAYER's, and so one thread's when lengths
 * share it: the layer of edge weights, the sink's weights, and the cursors
 * a regrouping writes through.
 */
static inline uint64_t beam_logz_scratch_bytes(uint32_t n_states,
                                               uint32_t n_residues,
                                               uint32_t state_shift) {
    return (uint64_t)n_states * n_residues * sizeof(double)
         + (uint64_t)n_states * sizeof(double)
         + (uint64_t)n_states * sizeof(uint8_t)       /* needed-row mask */
         + (uint64_t)state_shift * sizeof(uint32_t);
}

static inline uint64_t beam_logz_sweep_bytes(uint32_t n_states,
                                             uint32_t n_residues,
                                             uint32_t state_shift) {
    return beam_logz_state_bytes(n_states, state_shift)
         + beam_logz_scratch_bytes(n_states, n_residues, state_shift);
}

/**
 * `log_z` for several lengths, advanced one layer at a time so that they
 * share the rows each layer reads. `out[j]` receives what
 * `beam_compute_log_z(m, lens[j], ...)` would have written, bit for bit.
 *
 * `ring` is how many depths of backward weights are kept at once. Lengths
 * spanning at most `ring` consecutive values share all of them; a wider span
 * still computes the same numbers and shares less. 0 shares nothing. `conc`
 * is how many lengths advance concurrently within a layer.
 *
 * Holds every length's state at once, which is what `beam_logz_many_bytes`
 * counts and what this refuses on before it allocates.
 */
BeamError beam_compute_log_z_many(BeamModel *m, const uint32_t *lens,
                                  uint32_t n_lens, uint32_t ring,
                                  uint32_t conc, double *out);

/**
 * `ln Z_q(L)` for every live length of `m` into `lz[L]` (`n_len_slots`
 * entries; `-inf` elsewhere): the partition functions of the same tables
 * with both expert weights multiplied by `q`, which is `ln sum_s w(s)^q`
 * over the sequences of length `L`. `q` must be finite and not negative,
 * and is the caller's to keep within what the linear sweep carries
 * (`beam_tilt_span`). math/mellin.c.
 */
BeamError beam_tilted_log_zs(const BeamModel *m, double q, double *lz);

/**
 * How many nats below zero an edge's weight can lie at order `q`:
 * `q (w_f + w_b) |least cell|`, or infinity for a negative order or a table
 * with a dead cell. Up to 230 the order is summed as a partition function;
 * up to 700 no factor `exp(q w - max)` of a layer can underflow, which is
 * what a sweep that divides by the layer's largest needs to be exact.
 */
double beam_tilt_span(const BeamModel *m, double q);

/**
 * Whether order `q` of `m` is summed as a partition function: its span is
 * at most 230 and the top rows the corpus observed are, as doubles, no
 * larger than the limit (96 MiB; math/mellin.c says why).
 */
bool beam_tilt_is_partition(const BeamModel *m, double q);

/** That limit, in bytes. Process-wide and not synchronised: for tests. */
void beam_tilted_set_rows_limit(uint64_t bytes);
#define BEAM_TILT_LINEAR_SPAN 230.0   /* -ln 1e-100 */
#define BEAM_TILT_EXP_SPAN    700.0   /* under what exp can hold, 708 */

/**
 * Whether a positive real order takes those partition functions (the
 * default) or the sweep that exponentiates each edge, which it replaced.
 * The two agree to rounding, not to the bit; this exists so a test can ask
 * for both. Process-wide and not synchronised: for tests only.
 */
void beam_tilted_take_partition_route(bool take);
bool beam_tilted_takes_partition_route(void);

/**
 * `log_z[L]` for every length in `work` (longest first), by whichever of the
 * three routes the memory budget allows: rows as linear weights, lengths
 * advanced together, or each sweep exponentiating what it reads. One
 * arithmetic (`beam_lin_cell`), so the route does not show in the result.
 * Installs scratch on `m` and drops it; see dp/partition.c.
 */
BeamError beam_partition_functions(BeamModel *m, const uint32_t *work,
                                   uint32_t nw, double *log_z,
                                   const char *who);

/**
 * `beam_partition_functions` for `n` models over the same lengths, into
 * `log_z[j]` for model `j`: the same numbers, with every (model, length)
 * sweep in one loop where the models' linear rows fit the budget together.
 */
BeamError beam_partition_functions_together(BeamModel *const *ms, uint32_t n,
                                            const uint32_t *work, uint32_t nw,
                                            double *const *log_z,
                                            const char *who);

/** Peak bytes one `beam_compute_log_z_many` call holds. */
uint64_t beam_logz_many_bytes(uint32_t n_states, uint32_t n_residues,
                              uint32_t state_shift, uint32_t n_lens,
                              uint32_t ring, uint32_t conc);

/**
 * Peak bytes one TILTED forward sweep holds: a layer of edge weights,
 * `n_vec` state vectors, and one byte per state for the alive mask.
 *
 * `n_vec` is 4 for the tilted partition function and 6 for the min-plus /
 * max-plus range, which is the only thing that differs between the two
 * callers. The layer of edge weights dominates both.
 *
 * Here rather than beside either allocation because there are four callers in
 * two files -- each sweep's own guard and each driver's concurrency bound --
 * and they must agree. `math/diversity.c` and `math/extrema.c` each carried a
 * byte-identical private copy of this, each with a comment saying the figure
 * came from one expression "so what is refused and what is scheduled agree by
 * construction". Two copies is what that sentence rules out, and budget.h says
 * so directly: "A budget check computed from its own copy of the formula is
 * not a check."
 */
static inline uint64_t beam_tilted_sweep_bytes(uint32_t n_states,
                                               uint32_t n_residues,
                                               uint32_t n_vec) {
    return (uint64_t)n_states * n_residues * sizeof(double)
         + (uint64_t)n_vec * n_states * sizeof(double)
         + n_states;
}

/**
 * Peak bytes one `beam_model_path_count` sweep holds: the residue-mask bits
 * and three state vectors. No layer of edge weights, because path counting
 * never asks what an edge weighs -- which is why this is so much smaller than
 * every other sweep in the library.
 */
static inline uint64_t beam_path_count_bytes(uint32_t n_states) {
    return (uint64_t)n_states * sizeof(uint32_t)
         + 3ull * n_states * sizeof(double);
}

/**
 * Peak bytes one `jet_sweep` holds, from the same expression it allocates
 * from.
 *
 * Here rather than beside the allocation because four callers -- the Mellin
 * transform, the tilted cumulants and both moment entry points -- run these
 * sweeps concurrently over lengths and must divide the memory budget by one
 * sweep's size. A caller computing that from its own copy of the formula is
 * how a guard and the thing it guards drift apart.
 *
 * `n_moments` is `order + 1`, the width of the jet the sweep carries.
 */
static inline uint64_t beam_jet_sweep_bytes(uint32_t n_states,
                                            uint32_t n_residues,
                                            uint32_t n_moments) {
    const uint64_t S = n_states;
    return S * (uint64_t)n_residues * sizeof(double)     /* one layer   */
         + S * sizeof(double)                            /* the sink    */
         + 2ull * n_moments * S * sizeof(double)         /* cur, next   */
         + S;                                            /* alive       */
}

/**
 * `jet_sweep` at `order = 0` for `nq` tilts in ONE traversal of the
 * length-`len` trellis: `out_log_z[j * out_stride]` is bit-identical to the
 * `out_log_z` of `jet_sweep(m, len, qs[j], 0u, ...)`. The layer of edge
 * weights and the frontier are shared; every tilt keeps its own rescaling.
 * See the definition in dp/jet.c for why that is enough to keep the bits.
 */
BeamError jet_sweep_fan(const BeamModel *m, uint32_t len, const double *qs,
                        uint32_t nq, double *out_log_z, size_t out_stride);

/**
 * Peak bytes one `jet_sweep_fan` over `n_tilts` tilts holds, from the same
 * expressions it allocates from.
 *
 * `beam_jet_sweep_bytes` with one mass plane per TILT where that has one per
 * moment, plus seven scalars per tilt and the list of tilts still alive. The
 * mass planes are what grow: at 31 tilts on an order-4 amino-acid model they
 * are 97 MB of a 128 MB sweep, against 3 MB for one tilt.
 *
 * Two callers must agree on it -- the sweep's own guard and the driver in
 * math/mellin.c, which sizes both the fusion width and the concurrency from
 * it -- so it lives here and not beside either. OpenMP's private copies of the
 * per-tilt reductions are not counted: `n_tilts` doubles per thread, a few
 * hundred bytes against a sweep measured in megabytes.
 */
static inline uint64_t beam_jet_fan_bytes(uint32_t n_states,
                                          uint32_t n_residues,
                                          uint32_t n_tilts) {
    const uint64_t S = n_states;
    const uint64_t T = n_tilts;
    return S * (uint64_t)n_residues * sizeof(double)     /* one layer   */
         + S * sizeof(double)                            /* the sink    */
         + 2ull * T * S * sizeof(double)                 /* cur, next   */
         + S                                             /* alive       */
         + T * (7u * sizeof(double) + sizeof(uint32_t)); /* per tilt    */
}

/**
 * `jet_sweep_fan` at complex tilts `q_re[j] + i q_im[j]`: per length, the
 * log-modulus and the phase of `sum over paths of exp(q * raw)`. See the
 * definition in dp/jet.c for the rescaling and what cancellation costs.
 */
BeamError jet_sweep_cfan(const BeamModel *m, uint32_t len, const double *q_re,
                         const double *q_im, uint32_t nq, double *out_log_mod,
                         double *out_phase, size_t out_stride);

typedef struct BeamLineWork BeamLineWork;

/**
 * `jet_sweep_cfan` for `nq` orders `re + i (im0 + g dim)`, `g = k0 ..`, on one
 * vertical line: the modulus factor shared by the line, the rotations by
 * sixteen independent recurrences anchored directly every 128 orders, all
 * threads sharing out each layer's targets, in the workspace `wk`. `k0`
 * must be a multiple of BEAM_LINE_LANES. An order's bits depend on the line
 * and on g only. See dp/jet.c.
 */
BeamError jet_sweep_line(const BeamModel *m, BeamLineWork *wk, uint32_t len,
                         double re, double im0, double dim, uint64_t k0,
                         uint32_t nq, double *out_log_mod, double *out_phase,
                         size_t out_stride);

/**
 * A line sweep's planes and scratch for stretches up to `Wp` orders with
 * `n_threads` threads, `beam_jet_line_bytes` of them, made once per line and
 * reused by every (length, stretch): fresh planes each time had the system
 * clear 12.7 GB per length of a 2,048-order foundation line.
 */
BeamLineWork *beam_line_work_new(const BeamModel *m, uint32_t Wp,
                                 uint32_t n_threads);
void beam_line_work_free(BeamLineWork *wk);

/**
 * s[k] = sin x[k], c[k] = cos x[k], four at a time: within two ulp of 1 for
 * |x| up to about 8e5 (libm beyond), the same bits on every CPU and whatever
 * the call's size. See math/vtrig.c.
 */
void beam_sincos_many(const double *x, double *s, double *c, size_t n);

/**
 * y[k] = exp x[k], eight at a time, as the sweeps take it inline
 * (beam/vmath.h): within two ulp, exactly 1 at 0, 0 below the smallest
 * normal double. See math/vtrig.c.
 */
void beam_exp_many(const double *x, double *y, size_t n);

/**
 * out[i * nw + k] = ln Gamma(w[k]) - ln Gamma(w[k] + z_i), z_i = zre[i] +
 * i zim[i], for w >= 1 and Re(w + z) > 0: Stirling's series for the
 * difference, a few rounding units absolute of |z| ln(w + |z|), the imaginary
 * part modulo 2 pi. See math/lgamma_ratio.c.
 */
void beam_log_gamma_ratio(const double *w, size_t nw, const double *zre,
                          const double *zim, size_t nz, double *out_re,
                          double *out_im);

/** Most abundance bins a repertoire's profile may use. */
#define BEAM_ZTP_MAX_BINS 64u

/**
 * Tilted zero-truncated-Poisson bin moments of `n` sequences with Poisson
 * means `lam`, summed over sequences: log normaliser, bin probabilities,
 * E[count 1_bin], E[count], E[count^2] and the Gram matrix of
 * (bin probabilities, E[count]). `edges` are the bins' lower edges as reals
 * and `allowed` is non-zero for a bin that may hold sequences. `out` holds
 * 2 nb + 3 + (nb + 1)^2 doubles. See math/ztp_moments.c.
 */
void beam_ztp_bin_reduce(const double *lam, size_t n, const double *t_bins,
                         const double *edges, const double *allowed,
                         size_t nb, double tau, double *out);

/** E[sequences per abundance bin | the set seen, `total` reads]: `nb`
 *  doubles. See math/ztp_moments.c. */
void beam_ztp_bin_expect(const double *lam, size_t n, const double *edges,
                         size_t nb, double total, double *out_F);

/** E[F_k] and Var[F_k] for each requested count: how many sequences the
 *  model expects at exactly k reads, given the set seen. Exact sums over
 *  independent zero-truncated Poisson counts. See math/ztp_moments.c. */
void beam_ztp_count_spectrum(const double *lam, size_t n, const double *ks,
                             size_t nk, double *out_e, double *out_v);

/** A line's contour sums for the kernel exp(lg(z) + ln G(w) - ln G(w + z)),
 *  per parameter, without forming a matrix. See math/lgamma_ratio.c. */
void beam_beta_contour_sums(size_t nt, const double *zr, const double *zi,
                            const double *lgr, const double *lgi,
                            const double *lmr, const double *lmi,
                            const double *wt, const double *tt,
                            const double *dph, size_t nk, const double *w,
                            const double *lnns, double *out_val,
                            double *out_absi, double *out_absk);

/**
 * out[i * nd + k] = [ln G(w-d_k) - ln G(w-d_k+z_i)] - [ln G(w) - ln G(w+z_i)],
 * to a few rounding units of its size plus d |z| / (w - d), the imaginary
 * part modulo 2 pi; NaN where w - d < 15. See math/lgamma_ratio.c.
 */
void beam_log_gamma_ratio_shift(double w, const double *d, size_t nd,
                                const double *zre, const double *zim, size_t nz,
                                double *out_re, double *out_im);

/** A line's contour sums for the cohort private kernel
 *  -B(z) expm1(D(w, d_k, z)), given ln B at the nodes, per depth, without
 *  forming a matrix. See math/lgamma_ratio.c. */
void beam_cohort_private_sums(size_t nt, const double *zr, const double *zi,
                              const double *lbr, const double *lbi,
                              const double *lmr, const double *lmi,
                              const double *wt, const double *tt,
                              const double *dph, double w, size_t nk,
                              const double *d, const double *lnns,
                              double *out_val, double *out_absi,
                              double *out_absk);

/** The same kernel's tail bound beyond a line's reach, per parameter. */
void beam_beta_contour_tail(size_t nt, const double *zr, const double *zi,
                            const double *lgr, const double *ts, size_t nk,
                            const double *w, double *out);

/** Orders a line sweep advances at once; a stretch starts at a multiple. */
#define BEAM_LINE_LANES 16u
/** Orders between a line's directly taken rotations (its anchors). */
#define BEAM_LINE_BLOCK 128u
/** Orders a thread walks a group of targets through at a time. */
#define BEAM_LINE_TILE 256u
/** End states summed together before the sink's partial sums are added. */
#define BEAM_LINE_SINK_CHUNK 256u

/**
 * How `beam_model_log_mellin_line` splits `n_orders` orders: stretches of
 * `width` orders (the last may be shorter), `n_stretches` of them per length,
 * each swept by all `n_threads` threads in turn. A `width` of 0 means not even
 * one chain of orders fits the budget. See math/mellin.c.
 */
typedef struct {
    uint32_t width;
    uint32_t n_stretches;
} BeamLinePlan;

BeamLinePlan beam_line_plan(uint32_t n_states, uint32_t n_residues,
                            uint32_t n_alphabet, uint32_t n_orders,
                            uint32_t n_threads, uint64_t budget);

/**
 * A state's row in a line sweep's planes: the real parts of its `Wp` orders,
 * one cache line, the imaginary parts, one more line. Unpadded, a 2,048-order
 * row was 32 KB and its halves 16 KB apart, so a group's source rows and
 * both halves of each fell in the same cache sets: that width ran at 47.7 ms
 * an order on the foundation against 37.4 at 1,536.
 */
static inline size_t beam_line_im(uint32_t Wp) { return (size_t)Wp + 8u; }
static inline size_t beam_line_row(uint32_t Wp) { return 2u * (size_t)Wp + 16u; }

/** Doubles of one thread's scratch in a line sweep of `Wp` padded orders. */
static inline uint64_t beam_line_scratch_doubles(uint32_t Wp, uint32_t A,
                                                 uint32_t R) {
    const uint64_t AR = (uint64_t)A * R;
    const uint64_t E = AR > BEAM_LINE_SINK_CHUNK ? AR : BEAM_LINE_SINK_CHUNK;
    const uint64_t blocks = BEAM_LINE_TILE / BEAM_LINE_BLOCK + 1u;
    const uint64_t d = 2u * BEAM_LINE_TILE + Wp + 2u * E + 9u * E + 3u * blocks * E
                     + 2u * BEAM_LINE_LANES * E;
    const uint64_t u = E + A + 1u;                    /* uint32 slots */
    return (d + (u + 1u) / 2u + 7u) / 8u * 8u;        /* whole lines  */
}

/**
 * Peak bytes one `jet_sweep_line` over `Wp` padded orders holds with
 * `n_threads` threads: the layer's weights and the sink's, two planes of
 * complex accumulators, the group index, the per-order scalars, and each
 * thread's scratch.
 */
static inline uint64_t beam_jet_line_bytes(uint32_t n_states, uint32_t n_residues,
                                           uint32_t n_alphabet, uint32_t Wp,
                                           uint32_t n_threads) {
    const uint64_t S = n_states;
    return S * (uint64_t)n_residues * sizeof(double)     /* one layer   */
         + S * sizeof(double)                            /* the sink    */
         + 2ull * S * beam_line_row(Wp) * sizeof(double) /* cur, next   */
         + S + (S + 1u) * sizeof(uint32_t)               /* alive, groups */
         + (uint64_t)Wp * (5u * sizeof(double) + sizeof(int) + 1u)
         + (S + BEAM_LINE_SINK_CHUNK - 1u) / BEAM_LINE_SINK_CHUNK
         + (uint64_t)n_threads * sizeof(double)
           * beam_line_scratch_doubles(Wp, n_alphabet, n_residues);
}

/* ── Many real orders in one sweep ── */

/** Orders a real-order sweep takes at once, and pads to. */
#define BEAM_REAL_LANES 8u
/** Orders a thread walks a group of targets through at a time. */
#define BEAM_REAL_TILE 256u

/** A state's row in a real-order sweep's planes: its orders, then -- once a
 *  row is long enough for strides to alias (64 orders, 512 bytes) -- one
 *  cache line, so no two rows sit a power of two apart. A single order's row
 *  stays one line, so M(q) at one q costs no more memory than it must. */
static inline size_t beam_real_row(uint32_t Wp) {
    return (size_t)Wp + (Wp >= 64u ? 8u : 0u);
}

/** Doubles of one thread's scratch in a real-order sweep of `Wp` orders. */
static inline uint64_t beam_real_scratch_doubles(uint32_t Wp, uint32_t A,
                                                 uint32_t R) {
    const uint64_t AR = (uint64_t)A * R;
    const uint64_t E = AR > BEAM_LINE_SINK_CHUNK ? AR : BEAM_LINE_SINK_CHUNK;
    const uint64_t d = BEAM_REAL_TILE + 4u * (uint64_t)Wp + E;
    const uint64_t u = E + A + 1u;                    /* uint32 slots */
    return (d + (u + 1u) / 2u + 7u) / 8u * 8u;        /* whole lines  */
}

/**
 * Peak bytes one `jet_sweep_real` over `Wp` padded orders holds with
 * `n_threads` threads: the layer's weights and the sink's, two planes, the
 * group index, the per-order scalars, and each thread's scratch.
 */
static inline uint64_t beam_jet_real_bytes(uint32_t n_states, uint32_t n_residues,
                                           uint32_t n_alphabet, uint32_t Wp,
                                           uint32_t n_threads) {
    const uint64_t S = n_states;
    return S * (uint64_t)n_residues * sizeof(double)
         + S * sizeof(double)
         + 2ull * S * beam_real_row(Wp) * sizeof(double)
         + S + (S + 1u) * sizeof(uint32_t)
         + (uint64_t)Wp * (9u * sizeof(double) + sizeof(int) + 1u)
         + (S + BEAM_LINE_SINK_CHUNK - 1u) / BEAM_LINE_SINK_CHUNK
         + (uint64_t)n_threads * sizeof(double)
           * beam_real_scratch_doubles(Wp, n_alphabet, n_residues);
}

/**
 * How `beam_mellin_terms` and `beam_model_log_mellin_many` split `n_orders`
 * real orders: stretches of `width`, each swept by all threads in turn;
 * `width` 0 when not even one vector of orders fits. See math/mellin.c.
 */
BeamLinePlan beam_real_plan(uint32_t n_states, uint32_t n_residues,
                            uint32_t n_alphabet, uint32_t n_orders,
                            uint32_t n_threads, uint64_t budget);

typedef struct BeamRealWork BeamRealWork;

/** A real-order sweep's planes and scratch for up to `Wp` orders, made once
 *  per call and reused by every length. */
BeamRealWork *beam_real_work_new(const BeamModel *m, uint32_t Wp,
                                 uint32_t n_threads);
void beam_real_work_free(BeamRealWork *wk);

/**
 * `ln Z_q(L)` for the real orders qs[0 .. nq), into out_log_z[j * stride]:
 * what `jet_sweep_fan` computes, with every thread sharing out each layer's
 * targets, the edge factors exp(q w - qmax) taken eight orders at a time, and
 * each order's scale an exact power of two. An order's bits do not depend on
 * the other orders, the stretch, or the thread count. See dp/jet.c.
 */
BeamError jet_sweep_real(const BeamModel *m, BeamRealWork *wk, uint32_t len,
                         const double *qs, uint32_t nq, double *out_log_z,
                         size_t out_stride);

/**
 * Peak bytes one `jet_sweep_cfan` over `n_tilts` tilts holds: `beam_jet_fan_bytes`
 * with each mass plane twice as wide (re, im) and one more scalar per tilt.
 */
static inline uint64_t beam_jet_cfan_bytes(uint32_t n_states,
                                           uint32_t n_residues,
                                           uint32_t n_tilts) {
    const uint64_t S = n_states;
    const uint64_t T = n_tilts;
    return S * (uint64_t)n_residues * sizeof(double)     /* one layer   */
         + S * sizeof(double)                            /* the sink    */
         + 4ull * T * S * sizeof(double)                 /* cur, next   */
         + S                                             /* alive       */
         + T * (8u * sizeof(double) + sizeof(uint32_t)); /* per tilt    */
}

#endif /* BEAM_INTERNAL_DP_H */
