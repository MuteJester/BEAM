/**
 * @file expected_counts.c
 * @brief Exact expected usage of every table cell, under the model itself.
 *
 * ## The quantity
 *
 * The same per-layer edge posterior the marginals use,
 *
 *     gamma_i(s, x) = alpha_i(s) * w_i(s, x) * beta_{i+1}(s -> x) / Z(L)
 *
 * summed not over states but into the table cell each edge would have
 * incremented during training. That is the E step of an EM iteration written
 * out exactly: the model's expected sufficient statistics under its own
 * distribution, with no sampling anywhere in the derivation. `math/fb_sweep.c`
 * produces gamma; `math/positional.c` answers the other question about it.
 *
 * ## The answer is laid out before the sweep starts
 *
 * This used to accumulate into hash maps keyed by table row, on the reasoning
 * that which rows an answer has is a property of the corpus and is known only
 * once the sweep has found them. On the foundation model the maps measured
 * 896 MB against an 806 MB model and peaked at 1,566 MB while the answer was
 * copied out of them, and the two probes per edge were most of the run time.
 *
 * Under the hierarchical prior the premise is false. Every string up to
 * `max_length` has mass, so the sweep reaches every `(depth, context)` the
 * trellis can form, and which those are is a property of the model's SHAPE:
 * a context holds the `order` residues nearest the scored one, padded with
 * the sentinel past either end of the sequence, so at depth `d` there are
 * exactly `R^min(d, order)` of them, in both directions. That is the answer's
 * row count, known before the first layer is built.
 *
 * So the two blocks are allocated at that size, zeroed, and the sweep adds
 * straight into them: the rows of a depth are contiguous, and a context's
 * place among them is its real digits read in base `R` (`Shape`, below).
 * There is no map, no growth, no second copy and no sort, and the working set
 * is the answer plus one backward field, charged before anything is
 * allocated and reported in `BeamExpectedCounts::working_set_bytes`.
 *
 * ## Every cell receives its terms in one order
 *
 * A cell several lengths reach is a floating-point sum, so the order of its
 * terms is part of the answer. Within one length every cell an edge settles
 * receives exactly ONE edge: the forward cell `(i, state, x)` is that edge by
 * definition, and the backward cell it settles is `(depth, (rest of the
 * state, x), oldest residue of the state)`, which names the edge just as
 * uniquely. So those cells are sums over lengths only, the lengths are taken
 * in ascending order, and the edges of a layer can be added in any order --
 * which is what lets a layer be swept in parallel. The cells the SINK settles
 * are different: many final states share a suffix, so those are summed over
 * states, serially and ascending. `tests/native/test_expected_counts_cells.c`
 * holds every cell to the serial sweep's bits.
 */
#include "beam/internal.h"
#include "beam/math_internal.h"
#include "beam/fb_sweep.h"

#ifdef _OPENMP
#include <omp.h>
#endif


/* ── The shape of the answer ─────────────────────────────────── */

/**
 * Where a `(depth, context)` row sits among the rows the trellis can form.
 *
 * At depth `d` a context has `min(d, K)` real residues in its low digits and
 * the sentinel in every digit above them, in both directions: a forward
 * context runs off the start of the sequence and a backward one off its end.
 * Reading the real digits in base `R` numbers the rows of a depth `0 ..
 * R^min(d, K) - 1` in ascending context order, and the depths follow one
 * another, so ascending slot is ascending table row.
 */
typedef struct {
    uint32_t R;         /* residues: the stride of a row                 */
    uint32_t A;         /* radix of a context digit                      */
    uint32_t K;         /* digits in a context                           */
    uint32_t none;      /* the sentinel digit                            */
    uint32_t depths;    /* depths the answer covers                      */
    uint64_t pw[BEAM_MAX_ORDER + 1];      /* R^k                          */
    uint64_t before[BEAM_MAX_ORDER + 1];  /* rows at depths below k <= K  */
} Shape;

static void shape_init(Shape *sh, const BeamModel *m, uint32_t depths) {
    memset(sh, 0, sizeof(*sh));
    sh->R = m->n_residues;
    sh->A = m->n_alphabet;
    sh->K = m->state_order;
    sh->none = m->none_idx;
    sh->depths = depths;
    sh->pw[0] = 1u;
    sh->before[0] = 0u;
    for (uint32_t k = 1; k <= sh->K; ++k) {
        sh->pw[k] = sh->pw[k - 1u] * sh->R;
        sh->before[k] = sh->before[k - 1u] + sh->pw[k - 1u];
    }
}

/** Real digits in a context at depth `d`. */
static inline uint32_t shape_digits(const Shape *sh, uint32_t d) {
    return d < sh->K ? d : sh->K;
}

/** The slot of the first row at depth `d`; at `depths`, the row count. */
static inline uint64_t shape_first(const Shape *sh, uint32_t d) {
    return d <= sh->K ? sh->before[d]
                      : sh->before[sh->K] + (uint64_t)(d - sh->K) * sh->pw[sh->K];
}

/** One row's bytes in a block: its counts and its table row index. */
static uint64_t shape_row_bytes(const Shape *sh) {
    return (uint64_t)sh->R * sizeof(double) + sizeof(uint32_t);
}

/**
 * The answer being accumulated, [anchor] as BeamExpectedCounts is, with the
 * budget the whole call shares.
 *
 * One struct rather than arrays plus a pool passed beside them: the budget
 * and what it governs have to stay in step through every call site, and two
 * parameters that must agree are two chances for them not to.
 */
typedef struct {
    Shape   shape;
    double *counts[2];      /* [rows * R], zeroed: each becomes a block */
    BeamMemAccount pool;
} Accum;

/**
 * Take `bytes` from the shared account, or refuse and record why.
 *
 * REFUSE BEFORE ALLOCATING, as budget.h requires: callers charge the figure
 * they are about to hand the allocator, and allocate only if this returns
 * true.
 */
static bool account_charge(BeamMemAccount *p, uint64_t bytes) {
    if (!beam_account_take(p, bytes)) {
        /* The figure is the WHOLE call's -- the backward field shares this
         * account -- so the refusal names the working set. */
        p->err = beam_budget_refuse_bytes("the expected-count working set",
                                          p->held + bytes);
        return false;
    }
    return true;
}

static void accum_free(Accum *ac) {
    for (uint32_t d = 0; d < 2u; ++d) {
        free(ac->counts[d]);
        ac->counts[d] = NULL;
    }
}

/**
 * Both blocks at the size the shape gives them, zeroed.
 *
 * A row is charged with its table row index, which is allocated only when
 * the block is finished: the index array is part of the answer, and charging
 * it here is what makes this the one place the answer can be refused.
 */
static BeamError accum_init(Accum *ac, const BeamModel *m, uint32_t depths) {
    memset(ac, 0, sizeof(*ac));
    shape_init(&ac->shape, m, depths);
    const uint64_t rows = shape_first(&ac->shape, depths);
    if (rows == 0u) return BEAM_OK;
    for (uint32_t d = 0; d < 2u; ++d) {
        if (!account_charge(&ac->pool, rows * shape_row_bytes(&ac->shape))) {
            accum_free(ac);
            return ac->pool.err;
        }
        ac->counts[d] = (double *)calloc((size_t)rows * ac->shape.R,
                                         sizeof(double));
        if (!ac->counts[d]) {
            accum_free(ac);
            return BEAM_EALLOC("the expected-count blocks");
        }
    }
    return BEAM_OK;
}

/* ── Row addressing ──────────────────────────────────────────── */

/*
 * These have to be the same rows `observe_one_position` writes, or the
 * expected counts are not comparable with the observed ones and the whole
 * quantity means nothing. `beam/indexing.h` is the one definition of a row,
 * and `model/training.c` calls it.
 *
 * What is below is not a second definition of a row: it is where a row SITS
 * in a block, which is this file's own business, and every table row index
 * the answer carries is still produced by `beam_row` (see `slot_row`). But a
 * slot does have to mean the context `indexing.h` would have packed, and
 * nothing in the library would notice if it did not -- the table would be
 * well formed, would sum to the length, and would be addressed by the wrong
 * context. `tests/native/test_expected_counts_cells.c` is what notices: its
 * reference addresses every cell through `beam_row` and
 * `beam_ctx_backward_counts_from_state` and compares row for row.
 */

/**
 * The table row a slot at depth `d` stands for: the sentinel above, and the
 * slot's base-`R` digits below.
 */
static uint32_t slot_row(const BeamModel *m, const Shape *sh, uint32_t d,
                         uint64_t slot) {
    const uint32_t n = shape_digits(sh, d);
    uint32_t ctx = 0;
    for (uint32_t t = n; t < sh->K; ++t) ctx = ctx * sh->A + sh->none;
    for (uint32_t t = n; t >= 1u; --t)
        ctx = ctx * sh->A + (uint32_t)((slot / sh->pw[t - 1u]) % sh->R);
    return beam_row(m, d, ctx);
}

/**
 * Add one layer's edge posterior, scaled by `weight`, into both blocks.
 *
 * Which cells an edge touches is not a choice made here: it is read off
 * `observe_one_position` in training.c, so that the expected counts land in
 * exactly the cells an observed sequence would have incremented, and the two
 * are directly comparable. Concretely, emitting `x` from state `s` at layer
 * `i` of a length-`L` walk settles
 *
 *   - the N-anchored score of `x` itself, at depth `i`, whose context is the
 *     state;
 *   - the C-anchored score of the residue the state's oldest slot holds, which
 *     sits at position `i - K` and is only now complete on its right. Its
 *     depth from the C terminus is `L - 1 - (i - K)`, and its context is the
 *     rest of the state followed by `x`.
 *
 * ONE asymmetry has to be got right and is easy to get wrong. The finalized
 * C-anchored WIDE table is packed nearest-first for cache reasons, but the
 * COUNT table it is derived from keeps the common most-distant-first packing.
 * These are expected COUNTS, so the backward slot below is the
 * most-distant-first reading, `x` most significant and the state's
 * second-oldest slot least, as `beam_ctx_backward_counts_from_state` packs
 * it, and not the `_wide_` variant the edge-weight kernels use. Getting that
 * backwards produces a plausible table addressed by a reversed context.
 *
 * PARALLEL OVER THE STATE'S LOW DIGITS, and that choice is the whole design.
 * The states sharing their low `K - 1` digits `p` differ only in the oldest
 * residue `o`. Their forward rows are their own, and the backward rows they
 * settle -- `(p, x)` for each `x` -- are settled by no state outside the
 * group, one cell per `o`. So a thread that owns `p` owns every row it
 * writes, whole, and no two threads touch the same row, let alone the same
 * cell. Iterating states in index order instead would have different threads
 * writing neighbouring cells of one backward row.
 *
 * Returns false if a state carrying mass does not have the digits its layer
 * implies: sentinels above the `min(i, K)` residues read so far, residues
 * below. The trellis cannot produce one, and writing through a slot computed
 * from one would land outside the depth's rows, so it is checked rather than
 * assumed.
 */
static bool add_layer(const BeamModel *m, Accum *ac, const BeamFBWork *k,
                      uint32_t i, uint32_t len, double weight, double logz) {
    const Shape *sh = &ac->shape;
    const uint32_t A = sh->A, R = sh->R, K = sh->K, none = sh->none;
    const uint32_t SK = m->state_shift;
    const uint32_t n = shape_digits(sh, i);     /* residues the state holds */
    const bool settle_back = (i >= K);
    const uint64_t top = sh->pw[K - 1u];
    const double *cur = k->cur, *w = k->w, *bn = k->beta[i + 1];
    double *fwd = ac->counts[BEAM_FWD] + (size_t)shape_first(sh, i) * R;
    double *bwd = settle_back
        ? ac->counts[BEAM_BWD]
              + (size_t)shape_first(sh, len - 1u - (i - K)) * R
        : NULL;

    bool odd = false;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(||:odd) \
            num_threads(beam_threads())
#endif
    for (int64_t p64 = 0; p64 < (int64_t)SK; ++p64) {
        const uint32_t p = (uint32_t)p64;
        /* The state's slots below the oldest, oldest first: dig[1 .. K-1]. */
        uint32_t dig[BEAM_MAX_ORDER + 1];
        uint32_t q = p;
        for (uint32_t t = K - 1u; t >= 1u; --t) { dig[t] = q % A; q /= A; }

        /* The slots that must hold residues are the newest `n`; if that is
         * all `K`, the oldest slot is one of them and is handled per state. */
        bool fits = true;
        uint64_t f_low = 0, b_low = 0;
        for (uint32_t t = 1; t < K; ++t) {
            if (t + n >= K) {
                if (dig[t] >= R) fits = false;
                f_low = f_low * R + dig[t];
                b_low += dig[t] * sh->pw[t - 1u];
            } else if (dig[t] != none) {
                fits = false;
            }
        }
        const uint32_t base = p * A;

        for (uint32_t o = 0; o < A; ++o) {
            const uint32_t s = o * SK + p;
            if (cur[s] == -INFINITY) continue;
            if (!fits || (n == K ? o >= R : o != none)) { odd = true; continue; }
            const double la = cur[s] - logz;
            const double *row = w + (size_t)s * R;
            double *frow = fwd + (size_t)((n == K ? o * top : 0u) + f_low) * R;

            for (uint32_t x = 0; x < R; ++x) {
                if (row[x] == -INFINITY) continue;
                const double nb = bn[base + x];
                if (nb == -INFINITY) continue;
                const double g = weight * exp(la + row[x] + nb);
                if (g == 0.0) continue;
                frow[x] += g;
                if (bwd) bwd[(size_t)(x * top + b_low) * R + o] += g;
            }
        }
    }
    return !odd;
}

/**
 * Add the sink's posterior, `alpha_L(s) * tail(s) / Z`.
 *
 * The sink settles the C-anchored scores of the final `min(K, L)` residues,
 * which never get a full right-hand context during the walk. The contexts are
 * read off the final state exactly as `tail_weights` reads them: the residue
 * at distance `r` from the C terminus sits in slot `K-1-r`, and its
 * right-hand context runs off the end of the sequence after `r` residues, so
 * the remaining digits are sentinels and its slot is those `r` residues read
 * most-distant-first.
 *
 * SERIAL, and it has to be. Every final state with the same last `r + 1`
 * residues adds to the same cell, so unlike an edge's cells these are sums
 * over states, and the states are taken in ascending order so that the sum
 * is the same on every run. It is `K` additions per state per length, which
 * is nothing beside a layer.
 */
static bool add_sink(Accum *ac, const BeamFBWork *k, uint32_t S, uint32_t len,
                     double weight, double logz) {
    const Shape *sh = &ac->shape;
    const uint32_t A = sh->A, R = sh->R, K = sh->K;
    const uint32_t n_tail = (K < len) ? K : len;
    double *bwd = ac->counts[BEAM_BWD];
    for (uint32_t s = 0; s < S; ++s) {
        if (k->cur[s] == -INFINITY || k->tail[s] == -INFINITY) continue;
        const double g = weight * exp(k->cur[s] + k->tail[s] - logz);
        if (g == 0.0) continue;
        uint8_t slot[BEAM_MAX_ORDER + 1];
        uint32_t q = s;
        for (int32_t t = (int32_t)K - 1; t >= 0; --t) {
            slot[t] = (uint8_t)(q % A);
            q /= A;
        }
        uint64_t ctx = 0;       /* the residues to the right of the scored one */
        for (uint32_t rr = 0; rr < n_tail; ++rr) {
            const uint32_t pos = K - 1u - rr;
            const uint32_t scored = slot[pos];
            if (scored >= R) return false;       /* not a valid ending */
            bwd[(size_t)(shape_first(sh, rr) + ctx) * R + scored] += g;
            /* One step further from the terminus, every residue already
             * read is one place further from the scored one, and the one
             * just scored becomes the nearest: the least significant. */
            ctx = ctx * R + scored;
        }
    }
    return true;
}

/** One length's edge posterior, scaled by `weight`, into the blocks. */
static BeamError expected_one_length(const BeamModel *m, uint32_t len,
                                     double weight, Accum *ac) {
    const uint32_t R = m->n_residues;
    const uint32_t S = m->n_states;

    BeamFBWork k;
    BeamError err = beam_fb_alloc(m, len, &k, &ac->pool);
    if (err != BEAM_OK) return err;

    err = beam_fb_betas(m, len, NULL, k.beta, k.w);
    if (err != BEAM_OK) { beam_fb_free(&k); return err; }

    const double logz = k.beta[0][S - 1u];
    if (!isfinite(logz)) {           /* a live length always has one path */
        beam_fb_free(&k);
        return BEAM_ENOPATHS("the trellis carries no path at this length");
    }

    for (uint32_t s = 0; s < S; ++s) k.cur[s] = -INFINITY;
    k.cur[S - 1u] = 0.0;                            /* ln 1 */
    bool lost = false, sound = true;

    for (uint32_t i = 0; i < len && sound; ++i) {
        beam_layer_weights(m, i, len, k.w, NULL);
        sound = add_layer(m, ac, &k, i, len, weight, logz);
        if (!sound) break;
        if (!beam_fb_advance(m, k.w, k.cur, k.next, 0u, R)) { lost = true; break; }
        double *tmp = k.cur; k.cur = k.next; k.next = tmp;
    }
    if (sound && !lost) {
        beam_tail_weights(m, len, k.tail);
        sound = add_sink(ac, &k, S, len, weight, logz);
    }

    beam_fb_free(&k);
    if (!sound)
        return BEAM_FAIL(BEAM_ERR_INTERNAL,
                         "a state at length %u carries mass without holding "
                         "the residues its layer implies", (unsigned)len);
    if (lost)
        return BEAM_ENOPATHS("the forward sweep lost the trellis's mass to "
                            "underflow, so the expected counts would not sum "
                            "to the length");
    return BEAM_OK;
}

/**
 * Turn one accumulated block into the answer's: name its rows, and leave out
 * the ones no mass reached.
 *
 * A row no edge added a nonzero term to is not part of the answer -- the
 * posterior of every edge through it underflowed to exactly zero, which a
 * long improbable context can do. Every term is positive, so such a row is
 * exactly a row of zeros, and that is how it is recognised. It is rare
 * enough that the usual block is returned as it was accumulated, with no
 * copy; when there are any, the rows that remain are closed up in place and
 * the block is given back at its smaller size.
 */
static BeamError block_finish(const BeamModel *m, Accum *ac, uint32_t dir,
                              BeamCountBlock *b) {
    const Shape *sh = &ac->shape;
    const uint32_t R = sh->R;
    const uint64_t rows = shape_first(sh, sh->depths);
    double *counts = ac->counts[dir];
    b->n_rows = 0; b->rows = NULL; b->counts = NULL;
    if (rows == 0u) return BEAM_OK;

    uint64_t kept = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:kept) \
            num_threads(beam_threads())
#endif
    for (int64_t r = 0; r < (int64_t)rows; ++r) {
        const double *row = counts + (size_t)r * R;
        for (uint32_t x = 0; x < R; ++x)
            if (row[x] != 0.0) { ++kept; break; }
    }
    if (kept == 0u) {
        free(counts);
        ac->counts[dir] = NULL;
        beam_account_release(&ac->pool, rows * shape_row_bytes(sh));
        return BEAM_OK;
    }

    /* Already charged, with the counts: see `accum_init`. */
    uint32_t *ids = (uint32_t *)malloc((size_t)kept * sizeof(uint32_t));
    if (!ids) return BEAM_EALLOC("an expected-count block's row indices");

    uint64_t at = 0, slot = 0;
    for (uint32_t d = 0; d < sh->depths; ++d) {
        const uint64_t here = sh->pw[shape_digits(sh, d)];
        for (uint64_t c = 0; c < here; ++c, ++slot) {
            if (kept != rows) {
                const double *row = counts + (size_t)slot * R;
                bool any = false;
                for (uint32_t x = 0; x < R && !any; ++x) any = row[x] != 0.0;
                if (!any) continue;
                if (at != slot)
                    memmove(counts + (size_t)at * R, row,
                            (size_t)R * sizeof(double));
            }
            ids[at++] = slot_row(m, sh, d, c);
        }
    }
    if (kept != rows) {
        double *fit = (double *)realloc(counts,
                                        (size_t)kept * R * sizeof(double));
        if (fit) counts = fit;       /* a shrink that fails leaves it valid */
        beam_account_release(&ac->pool, (rows - kept) * shape_row_bytes(sh));
    }
    ac->counts[dir] = NULL;          /* the block owns it now */
    b->n_rows = (uint32_t)kept;
    b->rows = ids;
    b->counts = counts;
    return BEAM_OK;
}

BeamError beam_model_expected_counts(const BeamModel *m, uint32_t length,
                                     BeamExpectedCounts *out) {
    if (!m || !out) return BEAM_ENULL(!m ? "model" : "output struct");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (length != 0u && !beam_length_live(m, length))
        return BEAM_EBADLEN(m, length);
    BEAM_INVARIANT(m->n_ctx == m->n_states && m->state_order == m->order,
                   "a state holds exactly one context, so a state names its "
                   "forward row and an edge names its backward cell");

    memset(out, 0, sizeof(*out));
    out->n_residues = m->n_residues;

    /* The answer goes as deep as the longest length that contributes: a
     * walk of length L settles depths 0 .. L-1 in both directions. */
    uint32_t depths = length;
    if (length == 0u) {
        for (uint32_t L = 1; L <= m->max_len; ++L)
            if (beam_length_live(m, L) && exp(m->log_pi[L]) != 0.0) depths = L;
    }

    Accum ac;
    BeamError err = accum_init(&ac, m, depths);
    if (err != BEAM_OK) return err;

    double total = 0.0;
    if (length != 0u) {
        err = expected_one_length(m, length, 1.0, &ac);
        total = (double)length;
    } else {
        /* Ascending length, so a cell many lengths reach accumulates its
         * contributions in one fixed order. Each length is weighted by its own
         * share of the mixture, which makes the pooled answer the expected
         * usage per sequence drawn from the model rather than per sequence of
         * some particular length. */
        for (uint32_t L = 1; L <= m->max_len && err == BEAM_OK; ++L) {
            if (!beam_length_live(m, L)) continue;
            const double pi = exp(m->log_pi[L]);
            if (pi == 0.0) continue;
            err = expected_one_length(m, L, pi, &ac);
            total += pi * (double)L;
        }
    }

    for (uint32_t d = 0; d < 2u && err == BEAM_OK; ++d)
        err = block_finish(m, &ac, d, &out->block[d]);
    accum_free(&ac);                 /* whatever a block did not take */

    if (err != BEAM_OK) { beam_model_expected_counts_free(out); return err; }
    out->expected_length = total;
    out->working_set_bytes = ac.pool.peak;
    return BEAM_OK;
}

void beam_count_block_free(BeamCountBlock *b) {
    if (!b) return;
    free(b->rows);
    free(b->counts);
    memset(b, 0, sizeof(*b));
}

void beam_model_expected_counts_free(BeamExpectedCounts *ec) {
    if (!ec) return;
    for (uint32_t d = 0; d < 2u; ++d) beam_count_block_free(&ec->block[d]);
    memset(ec, 0, sizeof(*ec));
}
