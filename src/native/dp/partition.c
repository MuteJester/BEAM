/**
 * @file partition.c
 * @brief The forward partition function, log Z(L).
 */
#include "beam/internal.h"
#include "beam/mixing.h"

#ifdef _OPENMP
#include <omp.h>
#endif


/** One rest-group of the target-major transition. */
static inline double logz_accumulate_rest(
        uint32_t rest, uint32_t A, uint32_t R, uint32_t SK,
        const uint32_t *off, const uint32_t *by_rest,
        const double *w, const double *cur, double *next, double wmax) {
    const uint32_t lo = off[rest], hi = off[rest + 1u];
    double local_max = 0.0;
    for (uint32_t x = 0; x < R; ++x) {
        double acc = 0.0;
        for (uint32_t j = lo; j < hi; ++j) {
            const uint32_t s = by_rest[j] * SK + rest;
            const double wv = w[(size_t)s * R + x];
            if (wv == -INFINITY) continue;
            acc += cur[s] * exp(wv - wmax);
        }
        next[(size_t)rest * A + x] = acc;
        if (acc > local_max) local_max = acc;
    }
    return local_max;
}

/*
 * THE SUM IN THE LINEAR DOMAIN.
 *
 * The edge leaving state `s = (a, rest)` on residue `x` weighs, as a linear
 * factor,
 *
 *     fl * bl,   fl = exp(weight_forward  * log F(depth i)[s][x])
 *                bl = exp(weight_backward * log B(depth r)[rest, x][a])
 *
 * and `fl` alone before any residue is old enough to settle, or when the
 * oldest slot holds the sentinel. Each factor is in (0, 1], so the product
 * needs no shift to stay representable and the layer needs no maximum taken
 * over its weights first; what keeps the running mass in range is the
 * rescale by the layer's largest target, which `logz_layer` does either way.
 *
 * Two kernels, one arithmetic. Both form `fl * bl` from the same two doubles
 * (`beam_lin_cell`) and add `cur[s] * (fl * bl)` over the sources in
 * ascending order, so which of them ran cannot be told from the result.
 */

/**
 * One rest-group, reading the rows it needs where it stands.
 *
 * The forward row belongs to the source and serves every residue; the
 * backward row belongs to the TARGET -- its context is `(rest, x)` whatever
 * the oldest residue was -- and its cells are the sources. So a group of
 * `n` sources fetches `n + R` rows for its `n * R` edges, and only for
 * states the sweep has actually reached.
 */
static inline double logz_accumulate_rest_rows(
        const BeamModel *m, uint32_t i, uint32_t len, uint32_t rest,
        const uint32_t *off, const uint32_t *by_rest,
        const double *cur, double *next) {
    const uint32_t A  = m->n_alphabet, R = m->n_residues;
    const uint32_t SK = m->state_shift, K = m->state_order, nc = m->n_ctx;
    const bool settle = i >= K;
    const uint32_t r = settle ? len - 1u - (i - K) : 0u;
    const uint32_t lo = off[rest], n = off[rest + 1u] - lo;

    double fbuf[BEAM_MAX_RADIX][BEAM_MAX_RESIDUES], bbuf[BEAM_MAX_RESIDUES];
    const double *fl[BEAM_MAX_RADIX];
    for (uint32_t j = 0; j < n; ++j)
        fl[j] = beam_lin_row(m, BEAM_FWD, i,
                             (by_rest[lo + j] * SK + rest) % nc, fbuf[j]);

    double local_max = 0.0;
    for (uint32_t x = 0; x < R; ++x) {
        const double *bl = settle
            ? beam_lin_row(m, BEAM_BWD, r, rest * A + x, bbuf) : NULL;
        double acc = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t a = by_rest[lo + j];
            const double wv = (settle && a < R) ? fl[j][x] * bl[a] : fl[j][x];
            acc += cur[a * SK + rest] * wv;
        }
        next[(size_t)rest * A + x] = acc;
        if (acc > local_max) local_max = acc;
    }
    return local_max;
}

/**
 * One rest-group, from the two halves of the layer built ahead of it for
 * several lengths (`beam_compute_log_z_many`). Only for a layer that settles
 * a residue, which is the only kind that driver builds halves for.
 */
static inline double logz_accumulate_rest_blocks(
        uint32_t rest, uint32_t A, uint32_t R, uint32_t SK,
        const uint32_t *off, const uint32_t *by_rest,
        const double *fwd, const double *bwd,
        const double *cur, double *next) {
    const uint32_t lo = off[rest], hi = off[rest + 1u];
    double local_max = 0.0;
    for (uint32_t x = 0; x < R; ++x) {
        double acc = 0.0;
        for (uint32_t j = lo; j < hi; ++j) {
            const uint32_t a = by_rest[j];
            const uint32_t s = a * SK + rest;
            const size_t q = (size_t)s * R + x;
            const double wv = a < R ? fwd[q] * bwd[q] : fwd[q];
            acc += cur[s] * wv;
        }
        next[(size_t)rest * A + x] = acc;
        if (acc > local_max) local_max = acc;
    }
    return local_max;
}


/* ── Partition function ──────────────────────────────────────── */

/*
 * A sweep is split into what it KEEPS from layer to layer and what a layer
 * merely uses, because two drivers run it. `beam_compute_log_z` runs one
 * length start to finish. `beam_compute_log_z_many` advances many lengths one
 * layer at a time so that they can share the rows that layer reads; there
 * the kept part is per length and the used part is per thread.
 */

/** What one layer uses and does not keep. One per thread. */
typedef struct {
    double   *w;         /* [S * R] this layer's edge weights               */
    double   *tail;      /* [S]     the sink's weights                      */
    uint32_t *pos;       /* [SK]    write cursors while regrouping          */
    uint8_t  *needed;    /* [S]     rows a thin layer builds; zero at rest  */
} LogzScratch;

/** What one length's sweep carries from layer to layer. */
typedef struct {
    double   *cur, *next;    /* [S] each: rescaled mass by state            */
    /*
     * The frontier: which states the sweep has actually reached, not just how
     * many. `src` holds them ASCENDING; `by_rest` holds the same set regrouped
     * by `rest = s % SK`, which is the axis the accumulation runs along.
     *
     * See the accumulation loop for why the regrouping is what makes this
     * bit-identical rather than merely equivalent.
     */
    uint32_t *src, *nxt;     /* [S] each                                    */
    /*
     * The regrouping is the sweep's and not the layer's because the frontier
     * it is a function of mostly does not change. A sweep spreads for its
     * first `K` layers and from then on reaches the same states layer after
     * layer -- every one it can, on a model whose prior leaves no cell at
     * zero -- so the grouping is kept and `grouped` says whether it is still
     * the grouping of `src`. See `logz_regroup`.
     */
    uint32_t *by_rest;       /* [S]      the oldest residue `a` of each     */
    uint32_t *off;           /* [SK + 1] where each `rest` group starts     */
    uint32_t *rests;         /* [SK]     the `rest` values that have a group */
    uint32_t  nrest;
    bool      grouped;
    uint32_t  len;
    uint32_t  nsrc;
    /* How many states the sweep can currently reach, carried from the layer
     * that produced `cur` rather than recounted. Counting it costs one pass
     * over S per layer, which is the very thing the count is used to avoid. */
    uint32_t  reach;
    double    log_scale;
    double    out;           /* log Z(len), once `done`                     */
    bool      done;          /* no path survives, or the sink has been paid */
} LogzSweep;

static void logz_scratch_free(LogzScratch *k) {
    free(k->w); free(k->tail); free(k->pos); free(k->needed);
    memset(k, 0, sizeof *k);
}

static bool logz_scratch_alloc(LogzScratch *k, uint32_t S, uint32_t R,
                               uint32_t SK) {
    k->w       = (double *)malloc((size_t)S * R * sizeof(double));
    k->tail    = (double *)malloc((size_t)S * sizeof(double));
    k->pos     = (uint32_t *)malloc((size_t)SK * sizeof(uint32_t));
    k->needed  = (uint8_t *)calloc((size_t)S, sizeof(uint8_t));
    return k->w && k->tail && k->pos && k->needed;
}

static void logz_sweep_free(LogzSweep *z) {
    free(z->cur); free(z->next); free(z->src); free(z->nxt);
    free(z->by_rest); free(z->off); free(z->rests);
    memset(z, 0, sizeof *z);
}

static bool logz_sweep_alloc(LogzSweep *z, uint32_t S, uint32_t SK) {
    z->cur  = (double *)malloc((size_t)S * sizeof(double));
    z->next = (double *)malloc((size_t)S * sizeof(double));
    z->src  = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    z->nxt  = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    z->by_rest = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    z->off     = (uint32_t *)malloc(((size_t)SK + 1u) * sizeof(uint32_t));
    z->rests   = (uint32_t *)malloc((size_t)SK * sizeof(uint32_t));
    return z->cur && z->next && z->src && z->nxt
        && z->by_rest && z->off && z->rests;
}

/** The walk starts in the all-sentinel state. */
static void logz_begin(LogzSweep *z, uint32_t len, uint32_t S) {
    for (uint32_t s = 0; s < S; ++s) z->cur[s] = 0.0;
    z->cur[S - 1] = 1.0;
    z->len = len;
    z->log_scale = 0.0;
    z->nsrc = 1u;
    z->src[0] = S - 1u;
    z->reach = 1u;
    z->nrest = 0u;
    z->grouped = false;
    z->out = -INFINITY;
    z->done = false;
}

/*
 * THE FRONTIER, REGROUPED BY TARGET.
 *
 * Accumulate by TARGET rather than by source. The scatter
 * `next[(s % SK) * A + x] += ...` has 21 sources per target, so parallelising
 * over sources would race; inverting it makes each target the private
 * property of one thread.
 *
 * Which target a source feeds depends only on `rest = s % SK`: the twenty
 * targets of `rest` are `rest * A + x`, and the twenty-one candidate sources
 * of each are `a * SK + rest` for `a = 0..A-1`. So regrouping the frontier by
 * `rest` -- a counting sort, `nsrc + SK` work -- turns the sweep from one over
 * every possible target into one over the targets that can actually receive
 * anything.
 *
 * `by_rest` is filled by walking the ASCENDING frontier, so within one `rest`
 * group the `a` values come out ascending, and every kernel adds its sources
 * in that one order.
 *
 * The grouping is a function of the frontier and of nothing else, so a layer
 * that leaves the frontier as it found it leaves the grouping valid too, and
 * `logz_layer` calls this only for a frontier that moved. Done every layer
 * it was two divisions a state, and a sixth of finalizing a nucleotide model
 * of order 6 with lengths to 100: 1.63 s with it, 1.35 s without.
 */
static void logz_regroup(LogzSweep *z, uint32_t SK, uint32_t *pos) {
    const uint32_t *const src = z->src;
    uint32_t *const by_rest = z->by_rest, *const off = z->off;
    uint32_t *const rests = z->rests;
    const uint32_t nsrc = z->nsrc;

    for (uint32_t r = 0; r <= SK; ++r) off[r] = 0u;
    for (uint32_t j = 0; j < nsrc; ++j) off[(src[j] % SK) + 1u]++;
    uint32_t nrest = 0;
    for (uint32_t r = 0; r < SK; ++r) {
        if (off[r + 1u] != 0u) rests[nrest++] = r;
        off[r + 1u] += off[r];
    }
    for (uint32_t r = 0; r < SK; ++r) pos[r] = off[r];
    for (uint32_t j = 0; j < nsrc; ++j)
        by_rest[pos[src[j] % SK]++] = src[j] / SK;           /* store `a` */
    z->nrest = nrest;
    z->grouped = true;
}

/*
 * WHICH LAYERS BUILD WEIGHTS THINLY IS NOW A PER-LAYER QUESTION ONLY.
 *
 * It used to be gated on the model's occupancy as well, because the thin
 * path had to FIND the reached states by testing `cur[s] != 0` for all
 * 194,481 of them, and on a model dense enough that most rows were wanted
 * that scan cost more than it saved -- measured at 0.85x on a
 * 200,000-sequence model. The frontier names the reached states outright,
 * so the scan is gone and the gate with it.
 *
 * Removing it is worth 3.15x on a 101,373-sequence model, which failed the
 * old occupancy test and so paid the batched build for a trellis that was
 * 5% reached. Re-measured at the other end of the range: on the 927M
 * foundation, thin and batched are 4.77s and 4.84s, so the `reach` guard
 * below already falls back on its own where the batched build belongs.
 */
static inline bool logz_layer_is_thin(const BeamModel *m, const LogzSweep *z) {
    return m->cfg.sparse && (uint64_t)z->reach * 8u < (uint64_t)m->n_states;
}

/*
 * Below this, a layer summed in the linear domain is summed again in the log
 * domain.
 *
 * A linear factor underflows where its log weight is under -708, and the
 * layer's sum then loses whatever it carried. That is harmless while the
 * layer's largest target stands far above the loss: a term the product
 * flushed was below 1e-308, so against a largest target of 1e-200 or more it
 * was under 1e-108 of the layer, some ninety decimal digits beyond what a
 * double holds. Under the floor the argument is gone -- a model tempered
 * hard enough puts EVERY weight there -- and the log form, which subtracts
 * the layer's maximum before exponentiating, is used for that layer instead.
 *
 * The test is on the sum, which every path computes to the same bits, so
 * which form a layer was summed in does not depend on the path either.
 */
#define LOGZ_LINEAR_FLOOR 1e-200

/**
 * This layer's weights in the LOG domain, into `k->w`, and their maximum.
 *
 * The form every layer used to be summed in, kept for the layers the linear
 * one cannot carry (`LOGZ_LINEAR_FLOOR`).
 *
 * The maximum is the FRONTIER's, on a sparse model: only the rows the
 * accumulation consumes are built, and the rescale is by the largest of
 * them. It used to be the whole layer's wherever the layer was densely
 * reached, and that is exactly wrong for the layers that arrive here. A
 * state whose oldest slot is the sentinel settles nothing and weighs its
 * forward half alone, so on a model tempered a thousandfold it stands eight
 * hundred nats above every state the sweep can reach; rescaled by it, every
 * consumed term underflowed and the length was reported as having no path --
 * 8 lengths of 12 on the model `test_logz_many.c` builds for this. The
 * rescale cancels in the result, so any maximum is exact; only one taken
 * over what is consumed keeps what is consumed representable.
 */
static double logz_weigh_log(const BeamModel *m, const LogzSweep *z,
                             uint32_t i, LogzScratch *k) {
    double wmax = -INFINITY;
    if (m->cfg.sparse) {
        for (uint32_t j = 0; j < z->nsrc; ++j) k->needed[z->src[j]] = 1u;
        beam_layer_weights_live(m, i, z->len, k->w, &wmax, k->needed);
        for (uint32_t j = 0; j < z->nsrc; ++j) k->needed[z->src[j]] = 0u;
    } else {
        /* A dense model's kernel builds every state in one sequential scan
         * of the table and has no way to skip one. */
        beam_layer_weights(m, i, z->len, k->w, &wmax);
    }
    return wmax;
}

/**
 * Advance one sweep by layer `i`.
 *
 * `fwd` and `bwd`, when both are given, are the two halves of this layer's
 * linear weights already built -- see `beam_compute_log_z_many`, the only
 * caller that passes them. Without them the layer reads the rows it needs.
 * The same sum either way.
 */
/*
 * Whether the grouping `z` holds is the grouping of the frontier it holds:
 * what `logz_regroup` would write now. `seen` is `SK` words of scratch.
 *
 * The check on keeping a grouping across layers. A grouping kept across a
 * frontier that moved sums the wrong sources into the right targets, and
 * the total is a plausible number.
 */
static inline bool logz_grouping_is_current(const LogzSweep *z, uint32_t SK,
                                            uint32_t *seen) {
    uint32_t nrest = 0;
    for (uint32_t r = 0; r < SK; ++r) seen[r] = 0u;
    for (uint32_t j = 0; j < z->nsrc; ++j) {
        const uint32_t r = z->src[j] % SK;
        const uint32_t at = z->off[r] + seen[r]++;
        if (at >= z->off[r + 1u] || z->by_rest[at] != z->src[j] / SK)
            return false;
    }
    for (uint32_t r = 0; r < SK; ++r) {
        if (seen[r] != z->off[r + 1u] - z->off[r]) return false;
        if (seen[r] != 0u && (nrest >= z->nrest || z->rests[nrest++] != r))
            return false;
    }
    return nrest == z->nrest && z->off[SK] == z->nsrc;
}

static void logz_layer(const BeamModel *m, LogzSweep *z, uint32_t i,
                       LogzScratch *k, const double *fwd, const double *bwd,
                       double *layer_logmass) {
    const uint32_t A  = m->n_alphabet;
    const uint32_t R  = m->n_residues;
    const uint32_t SK = m->state_shift;
    const uint32_t len = z->len;
    double *cur = z->cur, *next = z->next;
    uint32_t *src = z->src, *nxt = z->nxt;
    const uint32_t nsrc = z->nsrc;

    if (!z->grouped) logz_regroup(z, SK, k->pos);
    BEAM_INVARIANT(logz_grouping_is_current(z, SK, k->pos),
                   "a sweep's grouping by target is the grouping of the "
                   "frontier it is about to read");
    const uint32_t *const by_rest = z->by_rest, *const off = z->off;
    const uint32_t *const rests = z->rests;
    const uint32_t nrest = z->nrest;

    /* A sweep run on its own spreads a layer's targets over the team; one
     * of several already running in parallel does not. */
#ifdef _OPENMP
    const bool spread = !omp_in_parallel() && nrest > 1u && beam_threads() > 1;
#else
    const bool spread = false;
#endif

    /* In the linear domain first: no `exp`, and no maximum to take. */
    double nmax = 0.0;
    if (fwd && bwd) {
        for (uint32_t q = 0; q < nrest; ++q) {
            const double v = logz_accumulate_rest_blocks(
                rests[q], A, R, SK, off, by_rest, fwd, bwd, cur, next);
            if (v > nmax) nmax = v;
        }
    } else if (spread) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(max:nmax) \
                num_threads(beam_threads())
#endif
        for (int64_t q = 0; q < (int64_t)nrest; ++q) {
            const double v = logz_accumulate_rest_rows(
                m, i, len, rests[q], off, by_rest, cur, next);
            if (v > nmax) nmax = v;
        }
    } else {
        for (uint32_t q = 0; q < nrest; ++q) {
            const double v = logz_accumulate_rest_rows(
                m, i, len, rests[q], off, by_rest, cur, next);
            if (v > nmax) nmax = v;
        }
    }

    if (!(nmax >= LOGZ_LINEAR_FLOOR)) {
        /* Too small to trust, or nothing at all: this layer in logs. */
        const double *const w = k->w;
        const double wmax = logz_weigh_log(m, z, i, k);
        if (wmax == -INFINITY) {           /* no live edge: no length-L path */
            z->out = -INFINITY;
            z->done = true;
            return;
        }
        nmax = 0.0;
        if (spread) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(max:nmax) \
                    num_threads(beam_threads())
#endif
            for (int64_t q = 0; q < (int64_t)nrest; ++q) {
                const double v = logz_accumulate_rest(
                    rests[q], A, R, SK, off, by_rest, w, cur, next, wmax);
                if (v > nmax) nmax = v;
            }
        } else {
            for (uint32_t q = 0; q < nrest; ++q) {
                const double v = logz_accumulate_rest(
                    rests[q], A, R, SK, off, by_rest, w, cur, next, wmax);
                if (v > nmax) nmax = v;
            }
        }
        z->log_scale += wmax;
        if (!(nmax > 0.0)) {
            z->out = -INFINITY;
            z->done = true;
            return;
        }
    }

    /* Rescale and collect the next frontier in one pass. Ascending in
     * `rest` and then in `x` is ascending in the target index, so the new
     * frontier comes out sorted without a sort. Targets outside it are
     * never read again: the next layer's accumulation reaches `cur` only
     * through `by_rest`, and the tail sweep only through `src`. */
    uint32_t nnew = 0;
    double layer_sum = 0.0;
    for (uint32_t q = 0; q < nrest; ++q) {
        const size_t base = (size_t)rests[q] * A;
        for (uint32_t x = 0; x < R; ++x) {
            const size_t t = base + x;
            if (next[t] == 0.0) continue;
            next[t] = beam_rescale(next[t], nmax);
            layer_sum += next[t];
            nxt[nnew++] = (uint32_t)t;
        }
    }
    z->log_scale += log(nmax);
    /* `layer_sum` is rescaled mass and `log_scale` is what it was divided
     * by, so their combination is the true running mass. One add inside a
     * pass that already rescales and collects every surviving state. */
    if (layer_logmass) layer_logmass[i] = log(layer_sum) + z->log_scale;

    /* The grouping stands for as long as the frontier does. Both lists are
     * ascending, so the same set is the same array. */
    z->grouped = nnew == nsrc
              && memcmp(nxt, src, (size_t)nnew * sizeof *nxt) == 0;

    z->cur = next; z->next = cur;
    z->src = nxt;  z->nxt = src;
    z->nsrc = nnew;
    z->reach = nnew;
}

/**
 * The sink. Only states the walk actually reached can carry mass, and the
 * frontier is ascending, so both sweeps below visit exactly the states the
 * dense `s = 0 .. S` loops visited non-trivially, in the same order.
 *
 * Returns false when no reached state can end here, leaving `out` at -inf.
 */
static bool logz_sink(const BeamModel *m, LogzSweep *z, LogzScratch *k) {
    const double *cur = z->cur, *tail = k->tail;
    const uint32_t *src = z->src;
    const uint32_t nsrc = z->nsrc;
    z->done = true;
    beam_tail_weights(m, z->len, k->tail);
    double tmax = -INFINITY;
    for (uint32_t j = 0; j < nsrc; ++j) {
        const uint32_t s = src[j];
        if (cur[s] > 0.0 && tail[s] > tmax) tmax = tail[s];
    }
    if (tmax == -INFINITY) {
        z->out = -INFINITY;
        return false;
    }
    double acc = 0.0;
    for (uint32_t j = 0; j < nsrc; ++j) {
        const uint32_t s = src[j];
        if (cur[s] == 0.0 || tail[s] == -INFINITY) continue;
        acc += cur[s] * exp(tail[s] - tmax);
    }
    z->out = z->log_scale + tmax + log(acc);
    return true;
}

/**
 * Forward sweep over the trellis, in linear space with per-layer rescaling.
 *
 * Log space would cost a `log` per target state and an `exp` per predecessor;
 * rescaling costs one `exp` per edge and one `log` per layer, which is an
 * order of magnitude cheaper on a 194k-state trellis. Underflow within a layer
 * is harmless: a path 700 nats below the layer's best contributes less than
 * 1e-300 of the total.
 */
BeamError beam_compute_log_z(BeamModel *m, uint32_t len, double *out,
                             double *layer_logmass) {
    const uint32_t R  = m->n_residues;
    const uint32_t S  = m->n_states;
    const uint32_t SK = m->state_shift;

    /* Refused before allocating, from the sizing function `beam_model_finalize`
     * also divides the budget by, so the two cannot disagree about what a
     * length costs. */
    const uint64_t need = beam_logz_sweep_bytes(S, R, SK);
    BEAM_BUDGET_OR_REFUSE("the partition-function trellis", len, need);

    LogzScratch k;
    LogzSweep z;
    memset(&k, 0, sizeof k);
    memset(&z, 0, sizeof z);
    const bool ok_k = logz_scratch_alloc(&k, S, R, SK);
    const bool ok_z = logz_sweep_alloc(&z, S, SK);
    if (!ok_k || !ok_z) {
        logz_scratch_free(&k);
        logz_sweep_free(&z);
        return BEAM_EALLOC("the partition-function trellis buffers");
    }

    /* `layer_logmass[i]` is the running log of the trellis mass once residue
     * i has been emitted, so the caller differences it to get the per-layer
     * factor that `log Z` is a product of. It telescopes: the last entry IS
     * `*out`, and the differences sum to it exactly. NULL to skip. */
    if (layer_logmass)
        for (uint32_t i = 0; i < len; ++i) layer_logmass[i] = -INFINITY;

    logz_begin(&z, len, S);
    for (uint32_t i = 0; i < len && !z.done; ++i)
        logz_layer(m, &z, i, &k, NULL, NULL, layer_logmass);

    /* The sink settles the backward scores of the final min(order, len)
     * residues, which never got a full right-hand context during the walk.
     * It is attributed to the LAST layer, the same convention
     * `beam_model_explain` uses for `by_depth[-1]`, which is what makes the
     * last entry equal `*out` and the differences telescope to it. */
    if (!z.done && logz_sink(m, &z, &k) && layer_logmass && len > 0u)
        layer_logmass[len - 1u] = z.out;
    *out = z.out;
    logz_scratch_free(&k);
    logz_sweep_free(&z);
    return BEAM_OK;
}


/* ── Many lengths at once ────────────────────────────────────── */

/*
 * THE TWO HALVES OF A LAYER'S WEIGHTS, BUILT ONCE AND SHARED.
 *
 * The edge leaving state `s` on residue `x` at layer `i` of the length-`len`
 * sweep weighs, as linear factors,
 *
 *     exp(weight_forward  * log F(depth i)[s][x])
 *   * exp(weight_backward * log B(depth r)[rest(s), x][oldest(s)]),
 *                                                     r = len-1-(i-K)
 *
 * and neither factor knows the length. The forward one is a function of the
 * layer alone, so every length that reaches layer `i` wants the same block
 * of them. The backward one is a function of `r` alone, and a sweep's `r`
 * falls by one each layer, so lengths that are consecutive want consecutive
 * depths and want all but one of them again on the next layer.
 *
 * WHEN THIS IS WORTH DOING. A sweep that can read the rows' linear copy
 * (row_home.c) has nothing to share: it reads the two rows an edge needs and
 * multiplies, and `beam_model_finalize` runs the lengths independently. This
 * driver is for the model whose stored rows do not fit the budget as
 * doubles. There each sweep would have to exponentiate the cells it reads,
 * two per edge, and what several lengths can share is that work: here a
 * layer's cells are exponentiated once for the whole group.
 *
 * So lengths are advanced TOGETHER, one layer at a time. Per layer the
 * forward half is built once, and the backward halves live in a ring of
 * `ring` blocks indexed by depth, of which a group of consecutive lengths
 * replaces exactly one per layer. A sweep then multiplies two blocks -- the
 * same product of the same two doubles a sweep reading rows forms, so the
 * result is the same bits; see `logz_layer`.
 *
 * Thin layers do not take part: they read only the rows their frontier
 * needs. Nor do the layers before `K`, which have no residue old enough to
 * settle and so no backward half at all.
 */
typedef struct {
    double   *fwd;        /* [S * R] forward half of the current layer      */
    double   *bwd;        /* [ring][S * R] backward halves, by depth        */
    uint32_t *bwd_depth;  /* [ring] the depth each slot holds, or none      */
    uint32_t  ring;
} LogzHalves;

#define LOGZ_NO_DEPTH UINT32_MAX

/* exp(weight_forward * log F(depth)[s][x]) for every state. */
static void logz_build_forward(const BeamModel *m, uint32_t depth,
                               double *out) {
    const uint32_t R = m->n_residues, nc = m->n_ctx;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t s64 = 0; s64 < (int64_t)m->n_states; ++s64) {
        const uint32_t s = (uint32_t)s64;
        double *row = out + (size_t)s * R;
        double buf[BEAM_MAX_RESIDUES];
        const double *fl = beam_lin_row(m, BEAM_FWD, depth, s % nc, buf);
        for (uint32_t x = 0; x < R; ++x) row[x] = fl[x];
    }
}

/*
 * exp(weight_backward * log B(depth)[rest, x][oldest]) for every state whose
 * oldest slot holds a residue.
 *
 * The row for `(rest, x)` is one row whatever the oldest residue is, and its
 * R cells are the R states `oldest * SK + rest`. So each row is fetched once
 * here and scattered.
 *
 * States whose oldest slot is the sentinel are left unwritten; the
 * accumulation never reads them.
 */
static void logz_build_backward(const BeamModel *m, uint32_t depth,
                                double *out) {
    const uint32_t R = m->n_residues, A = m->n_alphabet;
    const uint32_t SK = m->state_shift;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t t64 = 0; t64 < (int64_t)SK; ++t64) {
        const uint32_t rest = (uint32_t)t64;
        for (uint32_t x = 0; x < R; ++x) {
            double buf[BEAM_MAX_RESIDUES];
            const double *bl = beam_lin_row(m, BEAM_BWD, depth, rest * A + x,
                                            buf);
            for (uint32_t a = 0; a < R; ++a)
                out[((size_t)a * SK + rest) * R + x] = bl[a];
        }
    }
}

uint64_t beam_logz_many_bytes(uint32_t n_states, uint32_t n_residues,
                              uint32_t state_shift, uint32_t n_lens,
                              uint32_t ring, uint32_t conc) {
    const uint64_t block = (uint64_t)n_states * n_residues * sizeof(double);
    return (uint64_t)n_lens * beam_logz_state_bytes(n_states, state_shift)
         + (uint64_t)conc * beam_logz_scratch_bytes(n_states, n_residues,
                                                    state_shift)
         + (ring ? ((uint64_t)ring + 1u) * block : 0u)
         + (uint64_t)ring * sizeof(uint32_t)
         + (uint64_t)n_lens * (sizeof(LogzSweep) + sizeof(uint32_t)
                               + sizeof(double *))
         + (uint64_t)conc * sizeof(LogzScratch);
}

BeamError beam_compute_log_z_many(BeamModel *m, const uint32_t *lens,
                                  uint32_t n_lens, uint32_t ring,
                                  uint32_t conc, double *out) {
    const uint32_t R  = m->n_residues;
    const uint32_t S  = m->n_states;
    const uint32_t SK = m->state_shift;
    const uint32_t K  = m->state_order;
    if (!n_lens) return BEAM_OK;
    if (conc > n_lens) conc = n_lens;
    if (!conc) conc = 1u;
    /* A dense model stores every row outright and has its own batched
     * kernel; the halves are for the sparse tables. */
    if (!m->cfg.sparse) ring = 0u;

    uint32_t longest = 0;
    for (uint32_t j = 0; j < n_lens; ++j)
        if (lens[j] > longest) longest = lens[j];

    const uint64_t need = beam_logz_many_bytes(S, R, SK, n_lens, ring, conc);
    BEAM_BUDGET_OR_REFUSE("the partition-function trellis", longest, need);

    const size_t block = (size_t)S * R;
    LogzSweep *z = (LogzSweep *)calloc(n_lens, sizeof *z);
    LogzScratch *k = (LogzScratch *)calloc(conc, sizeof *k);
    uint32_t *act = (uint32_t *)malloc((size_t)n_lens * sizeof(uint32_t));
    const double **half = (const double **)malloc((size_t)n_lens
                                                  * sizeof(double *));
    LogzHalves h;
    memset(&h, 0, sizeof h);
    bool ok = z && k && act && half;
    for (uint32_t j = 0; j < n_lens && ok; ++j) ok = logz_sweep_alloc(&z[j], S, SK);
    for (uint32_t t = 0; t < conc && ok; ++t)
        ok = logz_scratch_alloc(&k[t], S, R, SK);
    if (ok && ring) {
        h.ring = ring;
        h.fwd = (double *)malloc(block * sizeof(double));
        h.bwd = (double *)malloc((size_t)ring * block * sizeof(double));
        h.bwd_depth = (uint32_t *)malloc((size_t)ring * sizeof(uint32_t));
        ok = h.fwd && h.bwd && h.bwd_depth;
        for (uint32_t q = 0; q < ring && ok; ++q)
            h.bwd_depth[q] = LOGZ_NO_DEPTH;
    }

    BeamError err = ok ? BEAM_OK
                       : BEAM_EALLOC("the partition-function trellis buffers");
    if (ok) {
        for (uint32_t j = 0; j < n_lens; ++j) logz_begin(&z[j], lens[j], S);

        for (uint32_t i = 0; i < longest; ++i) {
            /* Who is still walking, and which of them will add halves. */
            uint32_t n_act = 0;
            bool any = false;
            for (uint32_t j = 0; j < n_lens; ++j) {
                if (z[j].done || z[j].len <= i) continue;
                act[n_act++] = j;
                half[j] = NULL;
                if (!ring || i < K || logz_layer_is_thin(m, &z[j])) continue;
                const uint32_t r = z[j].len - 1u - (i - K);
                const uint32_t slot = r % ring;
                if (h.bwd_depth[slot] != r) {
                    logz_build_backward(m, r, h.bwd + (size_t)slot * block);
                    h.bwd_depth[slot] = r;
                }
                any = true;
            }
            if (!n_act) break;
            /*
             * Chosen only once every block is in place. Lengths that span
             * more than `ring` depths want two depths in one slot, and the
             * later request evicts the earlier; a sweep whose block is gone
             * builds this layer from the tables instead, as it would alone.
             * The caller sizes the ring so that this does not happen, and
             * nothing here depends on its having done so.
             */
            if (any) {
                logz_build_forward(m, i, h.fwd);
                for (uint32_t a = 0; a < n_act; ++a) {
                    const uint32_t j = act[a];
                    if (i < K || logz_layer_is_thin(m, &z[j])) continue;
                    const uint32_t r = z[j].len - 1u - (i - K);
                    const uint32_t slot = r % ring;
                    if (h.bwd_depth[slot] == r)
                        half[j] = h.bwd + (size_t)slot * block;
                }
            }

#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) \
                    num_threads(conc ? (int)conc : 1)
#endif
            for (int64_t a = 0; a < (int64_t)n_act; ++a) {
                const uint32_t j = act[a];
#ifdef _OPENMP
                LogzScratch *mine = &k[omp_get_thread_num()];
#else
                LogzScratch *mine = &k[0];
#endif
                logz_layer(m, &z[j], i, mine, half[j] ? h.fwd : NULL, half[j],
                           NULL);
            }
        }

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) \
                num_threads(conc ? (int)conc : 1)
#endif
        for (int64_t j = 0; j < (int64_t)n_lens; ++j) {
#ifdef _OPENMP
            LogzScratch *mine = &k[omp_get_thread_num()];
#else
            LogzScratch *mine = &k[0];
#endif
            if (!z[j].done) (void)logz_sink(m, &z[j], mine);
            out[j] = z[j].out;
        }
    }

    if (z) for (uint32_t j = 0; j < n_lens; ++j) logz_sweep_free(&z[j]);
    if (k) for (uint32_t t = 0; t < conc; ++t) logz_scratch_free(&k[t]);
    free(z); free(k); free(act); free(half);
    free(h.fwd); free(h.bwd); free(h.bwd_depth);
    return err;
}


/* ── Every length of a model ─────────────────────────────────── */

/**
 * `ln Z(L)` for each length in `work`, which runs longest first, into
 * `log_z[L]`. `m` is written: the rows' homes and linear weights are
 * installed on it for the sweeps and dropped again, so a reader passes a
 * view of its own (a shallow copy), never a model others can see. `who`
 * names the caller in a failure.
 *
 * This was the tail of `beam_model_finalize`, moved here unchanged so that
 * a caller wanting the partition functions of the same tables under other
 * weights takes the same three routes to the same numbers.
 */
BeamError beam_partition_functions(BeamModel *m, const uint32_t *work,
                                   uint32_t nw, double *log_z,
                                   const char *who) {
    /*
     * Lengths that run at once divide the budget, like every other
     * by-length driver in the library. This one did not, and ran at
     * `beam_threads()` regardless: sixteen concurrent sweeps of 31 MB
     * apiece is 294 MB of scratch that the budget never saw and that
     * finalize did not need -- measured, eight threads finalize the
     * foundation in 5.26 s against 5.34 s at sixteen.
     *
     * Refused HERE rather than inside the loop, for the reason the budget
     * header gives: `beam_set_error` is thread-local, so the refusal a
     * worker raises reaches this function as a bare code with its message
     * -- the one naming the figure and the way out -- already lost.
     */
    const uint64_t per_len = beam_logz_sweep_bytes(m->n_states,
                                                   m->n_residues,
                                                   m->state_shift);
    uint32_t conc = beam_budget_concurrency(per_len, nw ? nw : 1u);
    if (nw && conc == 0u)
        return beam_budget_refuse("the partition-function trellis", work[0],
                                  per_len);

    /*
     * Every one of these sweeps reads the same rows: a row depends on
     * its depth and context, not on the length being summed. So two
     * things are worked out once, before any of them starts, and held
     * for the loop (row_home.c):
     *
     *   - where each row lives. On a small corpus nearly all are
     *     unobserved, and each read walked the hierarchy to its
     *     ancestor again -- 80% of a finalize on a one-sequence
     *     nucleotide model, four billion walks to nine million answers;
     *   - each stored row as linear weights, so that a sweep multiplies
     *     two of them per edge where it called `exp` on their sum.
     *
     * Both are scratch and come out of the budget before the sweeps
     * divide the rest. Whatever does not fit beside at least one sweep
     * is skipped rather than refused: without the homes a read walks to
     * the same row, and without the linear copy a sweep exponentiates
     * the cells it reads, to the same weights.
     */
    uint64_t held = 0u;
    if (nw) {
        held = beam_row_scratch_install(m, per_len);
        const uint64_t room = beam_model_memory_budget() - held;
        if (per_len && room / per_len < conc)
            conc = (uint32_t)(room / per_len);
    }

    /*
     * With the linear copy in place the lengths run independently: a
     * sweep reads the rows its reached states need and multiplies, and
     * there is nothing left for lengths to share. Measured on one
     * thread and sixteen, against the sweep that called `exp` per edge:
     *
     *     nt order 6, one sequence     5.07 -> 1.70 s    1.31 -> 0.29 s
     *     aa order 4, 5,000 sequences  17.2 -> 4.79 s    4.38 -> 2.16 s
     *
     * WITHOUT it -- a model whose stored rows do not fit the budget as
     * doubles -- a sweep has to exponentiate what it reads, two cells
     * per edge. Then the lengths are advanced together instead
     * (`beam_compute_log_z_many`), sixteen at a time or one per thread
     * where the team is wider, so that each layer's cells are
     * exponentiated once for the group: 16.4 -> 7.40 s and 3.29 ->
     * 2.72 s on that amino-acid model with the copy withheld. The group
     * holds a block of weights per length, out of the budget like
     * everything else here; where not even that fits, the lengths run
     * independently and exponentiate as they go.
     *
     * Three routes, one arithmetic (`beam_lin_cell`): the partition
     * functions do not depend on which was taken.
     */
    uint32_t group = 0u;
    if (m->cfg.sparse && nw >= 2u && !m->row_lin_store[BEAM_FWD]) {
        const uint64_t budget = beam_model_memory_budget();
        uint32_t want = conc > 16u ? conc : 16u;
        if (want > nw) want = nw;
        const uint32_t least = conc > 2u ? conc : 2u;
        for (uint32_t g = want; g >= least; --g) {
            const uint64_t need = beam_logz_many_bytes(
                m->n_states, m->n_residues, m->state_shift, g, g,
                conc < g ? conc : g);
            if (held < budget && need <= budget - held) { group = g; break; }
        }
    }

    BeamWorst failed = BEAM_OK;
    if (group) {
        /* `work` is descending, so a group is a run of it spanning fewer
         * than `group` values: the span a ring of `group` depths shares
         * completely. */
        double *z = (double *)malloc((size_t)group * sizeof(double));
        if (!z) failed = BEAM_EALLOC("the per-group partition "
                                     "functions");
        for (uint32_t a = 0; a < nw && failed == BEAM_OK; ) {
            uint32_t b = a + 1u;
            while (b < nw && work[a] - work[b] < group) ++b;
            const BeamError e = beam_compute_log_z_many(
                m, work + a, b - a, group, conc, z);
            if (e != BEAM_OK) { failed = e; break; }
            for (uint32_t k = a; k < b; ++k) log_z[work[k]] = z[k - a];
            a = b;
        }
        free(z);
    } else {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) \
                reduction(max:failed) num_threads(conc ? (int)conc : 1)
#endif
        for (int64_t k = 0; k < (int64_t)nw; ++k) {
            double z = 0.0;
            const BeamError e = beam_compute_log_z(m, work[k], &z, NULL);
            if (e != BEAM_OK) failed = beam_worst_of(failed, e);
            else log_z[work[k]] = z;
        }
    }
    beam_row_scratch_drop(m);
    if (failed != BEAM_OK)
        return BEAM_FAIL(beam_worst_error(failed),
                        "%s: a partition function could not be computed", who);
    return BEAM_OK;
}

/**
 * The same for several models over the same lengths -- the same tables
 * under different weights, which is what the orders of one Mellin call are
 * -- into `log_z[j][L]` for model `j`.
 *
 * One model at a time, each waits for its longest length: a sweep is one
 * thread's, so a team wider than the lengths has nothing to do, and ten
 * orders cost ten times one. Here a few models are equipped together and
 * every one of their (model, length) sweeps goes into ONE loop, longest
 * lengths first.
 *
 * A FEW, and not as many as the budget holds (`BEAM_LOGZ_TOGETHER`). Each
 * model's sweeps read that model's linear rows, and thirty-one copies in
 * flight is thirty-one times the rows for the caches to hold. Measured on a
 * 293,000-sequence repertoire whose rows are 107 MB, thirty-one orders on
 * eight threads and on twenty-four: one at a time 11.2 s and 6.7 s, two at
 * a time 10.7 s and 4.7 s, four 10.7 s and 4.7 s, all thirty-one 24.2 s and
 * 23.2 s.
 *
 * A sweep is `beam_compute_log_z` on a model carrying its linear rows, as it
 * is in `beam_partition_functions`, so each number is the one that function
 * returns for that model alone. A model whose rows do not fit beside the
 * others' is handed to that function by itself, which has two more routes
 * to the same number.
 */
#define BEAM_LOGZ_TOGETHER 4u

BeamError beam_partition_functions_together(BeamModel *const *ms, uint32_t n,
                                            const uint32_t *work, uint32_t nw,
                                            double *const *log_z,
                                            const char *who) {
    uint32_t done = 0;
    while (done < n) {
        const BeamModel *first = ms[done];
        const uint64_t per_len = beam_logz_sweep_bytes(first->n_states,
                                                       first->n_residues,
                                                       first->state_shift);
        /* How many of the models left can be equipped at once, beside a
         * sweep. One alone is `beam_partition_functions`'s to equip. */
        uint32_t k = 0;
        uint64_t held = 0u;
        while (nw && n - done > 1u && done + k < n && k < BEAM_LOGZ_TOGETHER) {
            BeamModel *m = ms[done + k];
            const uint64_t got = beam_row_scratch_install(m, per_len + held);
            if (!m->row_lin_store[BEAM_FWD]) {
                beam_row_scratch_drop(m);
                break;
            }
            held += got;
            ++k;
        }
        if (k == 0u) {
            const BeamError e = beam_partition_functions(ms[done], work, nw,
                                                         log_z[done], who);
            if (e != BEAM_OK) return e;
            ++done;
            continue;
        }

        uint32_t conc = beam_budget_concurrency(per_len, k * nw);
        const uint64_t room = beam_model_memory_budget() - held;
        if (per_len && room / per_len < conc) conc = (uint32_t)(room / per_len);
        BeamWorst failed = BEAM_OK;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) \
                reduction(max:failed) num_threads(conc ? (int)conc : 1)
#endif
        for (int64_t i = 0; i < (int64_t)k * nw; ++i) {
            /* Every model's longest length before anyone's next. */
            const uint32_t len = work[(uint32_t)i / k];
            const uint32_t j = done + (uint32_t)i % k;
            double z = 0.0;
            const BeamError e = beam_compute_log_z(ms[j], len, &z, NULL);
            if (e != BEAM_OK) failed = beam_worst_of(failed, e);
            else log_z[j][len] = z;
        }
        for (uint32_t j = 0; j < k; ++j) beam_row_scratch_drop(ms[done + j]);
        if (failed != BEAM_OK)
            return BEAM_FAIL(beam_worst_error(failed),
                            "%s: a partition function could not be computed",
                            who);
        done += k;
    }
    return BEAM_OK;
}
