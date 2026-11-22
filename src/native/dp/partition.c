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

/**
 * `logz_accumulate_rest` for a layer whose weights were never written down:
 * each one is formed here, as `fwd + bwd`, from the two halves it would have
 * been the sum of.
 *
 * The same additions in the same order, on the same numbers -- only the
 * buffer between forming a weight and using it is gone. A source whose
 * oldest slot is the sentinel has no backward half and reads `fwd` alone.
 */
static inline double logz_accumulate_rest_halves(
        uint32_t rest, uint32_t A, uint32_t R, uint32_t SK,
        const uint32_t *off, const uint32_t *by_rest,
        const double *fwd, const double *bwd,
        const double *cur, double *next, double wmax) {
    const uint32_t lo = off[rest], hi = off[rest + 1u];
    double local_max = 0.0;
    for (uint32_t x = 0; x < R; ++x) {
        double acc = 0.0;
        for (uint32_t j = lo; j < hi; ++j) {
            const uint32_t a = by_rest[j];
            const uint32_t s = a * SK + rest;
            const size_t q = (size_t)s * R + x;
            const double wv = a < R ? fwd[q] + bwd[q] : fwd[q];
            if (wv == -INFINITY) continue;
            acc += cur[s] * exp(wv - wmax);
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
    uint32_t *by_rest;   /* [S]     the frontier regrouped by `s % SK`      */
    uint32_t *off;       /* [SK + 1]                                        */
    uint32_t *pos;       /* [SK]                                            */
    uint32_t *rests;     /* [SK]                                            */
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
    free(k->w); free(k->tail); free(k->by_rest); free(k->off); free(k->pos);
    free(k->rests); free(k->needed);
    memset(k, 0, sizeof *k);
}

static bool logz_scratch_alloc(LogzScratch *k, uint32_t S, uint32_t R,
                               uint32_t SK) {
    k->w       = (double *)malloc((size_t)S * R * sizeof(double));
    k->tail    = (double *)malloc((size_t)S * sizeof(double));
    k->by_rest = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    k->off     = (uint32_t *)malloc(((size_t)SK + 1u) * sizeof(uint32_t));
    k->pos     = (uint32_t *)malloc((size_t)SK * sizeof(uint32_t));
    k->rests   = (uint32_t *)malloc((size_t)SK * sizeof(uint32_t));
    k->needed  = (uint8_t *)calloc((size_t)S, sizeof(uint8_t));
    return k->w && k->tail && k->by_rest && k->off && k->pos && k->rests
        && k->needed;
}

static void logz_sweep_free(LogzSweep *z) {
    free(z->cur); free(z->next); free(z->src); free(z->nxt);
    memset(z, 0, sizeof *z);
}

static bool logz_sweep_alloc(LogzSweep *z, uint32_t S) {
    z->cur  = (double *)malloc((size_t)S * sizeof(double));
    z->next = (double *)malloc((size_t)S * sizeof(double));
    z->src  = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    z->nxt  = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    return z->cur && z->next && z->src && z->nxt;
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
    z->out = -INFINITY;
    z->done = false;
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

/**
 * Advance one sweep by layer `i`.
 *
 * `fwd` and `bwd`, when both are given, are the two halves of this layer's
 * edge weights already built -- see `beam_compute_log_z_many`, the only
 * caller that passes them -- and a densely reached layer adds them instead of
 * building its weights from the tables. They are ignored on a thin layer,
 * which builds only the rows its frontier consumes.
 */
static void logz_layer(const BeamModel *m, LogzSweep *z, uint32_t i,
                       LogzScratch *k, const double *fwd, const double *bwd,
                       double *layer_logmass) {
    const uint32_t A  = m->n_alphabet;
    const uint32_t R  = m->n_residues;
    const uint32_t S  = m->n_states;
    const uint32_t SK = m->state_shift;
    const uint32_t len = z->len;
    double *const w = k->w;
    double *cur = z->cur, *next = z->next;
    uint32_t *src = z->src, *nxt = z->nxt;
    uint32_t *const by_rest = k->by_rest, *const off = k->off;
    uint32_t *const pos = k->pos, *const rests = k->rests;
    uint8_t *const needed = k->needed;
    const uint32_t nsrc = z->nsrc;

    /*
     * Rescale by a maximum over the weights this layer will actually
     * consume. A thinly reached layer builds only the frontier's rows and
     * takes their maximum; a densely reached one uses the batched
     * full-layer build and its fused maximum. The rescale cancels in the
     * result, so either choice is exact; it only has to keep the consumed
     * terms representable, which the frontier's own maximum does.
     *
     * This sweep is the partition function, run once per live length at
     * the end of finalize, and it was the 1.6s floor on every build -- and
     * on every load, since the file stores counts and loading refinalizes.
     */
    double wmax;
    bool summed = true;      /* `w` holds this layer's weights */
    if (logz_layer_is_thin(m, z)) {
        /*
         * Thinly reached: mark only the rows the accumulation consumes,
         * and rescale by their maximum. Each frontier state is scored
         * once, for the transition and the maximum together.
         */
        for (uint32_t j = 0; j < nsrc; ++j) {
            const uint32_t s = src[j];
            needed[s] = 1u;
        }
        wmax = -INFINITY;
        beam_layer_weights_live(m, i, len, w, &wmax, needed);
        for (uint32_t j = 0; j < nsrc; ++j) needed[src[j]] = 0u;
    } else if (fwd && bwd) {
        /*
         * Densely reached, with both halves already built: the edge leaving
         * state `s` on residue `x` weighs `fwd[s][x] + bwd[s][x]`, which is
         * the sum the kernel forms -- its `row[x] + weight_backward * b`,
         * with the product taken when the half was built rather than here.
         * A state whose oldest slot is the sentinel has no residue to
         * settle and keeps its forward half alone; those are the states
         * from `R * SK` up, the kernel's `scored >= R`.
         *
         * The maximum is over every state, as the batched build's is.
         *
         * Only the maximum is taken here. The sums are formed again inside
         * the accumulation rather than written to `w` in between, because
         * with every thread streaming its own layer-sized `w` the sweep was
         * bound by memory traffic and stopped scaling at four threads:
         * written down, 4.85 s on one thread and 1.32 s on eight; formed
         * twice, 4.94 s and 0.98 s. An addition is cheaper than the cache
         * miss it replaces, and the same two numbers add to the same bits
         * both times.
         */
        const size_t settled = (size_t)R * SK * R, all = (size_t)S * R;
        double hi = -INFINITY;
        for (size_t q = 0; q < settled; ++q) {
            const double v = fwd[q] + bwd[q];
            if (v > hi) hi = v;
        }
        for (size_t q = settled; q < all; ++q)
            if (fwd[q] > hi) hi = fwd[q];
        wmax = hi;
        summed = false;
    } else {
        /* Densely reached, or a dense model: the batched build wins. Its
         * loop order turns the wide table into one sequential scan rather
         * than millions of scattered lookups -- worth 2-3x -- and that
         * beats skipping rows once most of them are wanted. `reach * 8 < S`
         * is where the two cross; on the foundation the late layers land
         * here and the early ones do not. */
        wmax = -INFINITY;
        beam_layer_weights(m, i, len, w, &wmax);
    }
    if (wmax == -INFINITY) {               /* no live edge: no length-L path */
        z->out = -INFINITY;
        z->done = true;
        return;
    }

    /*
     * Accumulate by TARGET rather than by source. The scatter
     * `next[(s % SK) * A + x] += ...` has 21 sources per target, so
     * parallelising over sources would race; inverting it makes each
     * target the private property of one thread.
     *
     * Which target a source feeds depends only on `rest = s % SK`: the
     * twenty targets of `rest` are `rest * A + x`, and the twenty-one
     * candidate sources of each are `a * SK + rest` for `a = 0..A-1`. So
     * regrouping the frontier by `rest` -- a counting sort, `nsrc + SK`
     * work -- turns the sweep from one over every possible target into one
     * over the targets that can actually receive anything.
     *
     * BIT-IDENTICAL, not merely equivalent, and that is the whole reason
     * for the regroup. `by_rest` is filled by walking the ASCENDING
     * frontier, so within one `rest` group the `a` values come out
     * ascending -- the exact order the dense loop added them in. The only
     * terms dropped are those with `cur[src] == 0`, which the dense loop
     * already skipped and which contribute exactly zero anyway.
     */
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

    double nmax = 0.0;
#ifdef _OPENMP
    if (summed && !omp_in_parallel() && nrest > 1u && beam_threads() > 1) {
        #pragma omp parallel for schedule(static) reduction(max:nmax) \
                num_threads(beam_threads())
        for (int64_t q = 0; q < (int64_t)nrest; ++q) {
            const double v = logz_accumulate_rest(
                rests[q], A, R, SK, off, by_rest, w, cur, next, wmax);
            if (v > nmax) nmax = v;
        }
    } else
#endif
    if (summed) {
        for (uint32_t q = 0; q < nrest; ++q) {
            const double v = logz_accumulate_rest(
                rests[q], A, R, SK, off, by_rest, w, cur, next, wmax);
            if (v > nmax) nmax = v;
        }
    } else {
        for (uint32_t q = 0; q < nrest; ++q) {
            const double v = logz_accumulate_rest_halves(
                rests[q], A, R, SK, off, by_rest, fwd, bwd, cur, next, wmax);
            if (v > nmax) nmax = v;
        }
    }
    z->log_scale += wmax;

    if (!(nmax > 0.0)) {
        z->out = -INFINITY;
        z->done = true;
        return;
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
    const bool ok_z = logz_sweep_alloc(&z, S);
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
 * sweep weighs
 *
 *     weight_forward  * F(depth i)[s][x]
 *   + weight_backward * B(depth r)[rest(s), x][oldest(s)],   r = len-1-(i-K)
 *
 * and neither half knows the length. The forward half is a function of the
 * layer alone, so every length that reaches layer `i` wants the same one.
 * The backward half is a function of `r` alone, and a sweep's `r` falls by
 * one each layer, so lengths that are consecutive want consecutive depths
 * and want all but one of them again on the next layer.
 *
 * A sweep run on its own cannot use either fact: it rebuilds both halves for
 * every layer, fetching and unpacking six stored rows per state to do it.
 * After the rows' homes were resolved once (row_home.c) that was two thirds
 * of what remained of a finalize.
 *
 * So lengths are advanced TOGETHER, one layer at a time. Per layer the
 * forward half is built once, and the backward halves live in a ring of
 * `ring` blocks indexed by depth, of which a group of consecutive lengths
 * replaces exactly one per layer. A sweep then forms its weights by adding
 * two blocks -- the same sum of the same two numbers the kernel forms, so the
 * result is the same bits; see `logz_layer`.
 *
 * Thin layers do not take part. They build only the rows their frontier
 * needs, straight from the tables, as before; so do the layers before `K`,
 * which have no residue old enough to settle.
 */
typedef struct {
    double   *fwd;        /* [S * R] forward half of the current layer      */
    double   *bwd;        /* [ring][S * R] backward halves, by depth        */
    uint32_t *bwd_depth;  /* [ring] the depth each slot holds, or none      */
    uint32_t  ring;
} LogzHalves;

#define LOGZ_NO_DEPTH UINT32_MAX

/* weight_forward * F(depth)[s][x] for every state: the forward half the
 * kernel writes into `row` before it settles anything. */
static void logz_build_forward(const BeamModel *m, uint32_t depth,
                               double *out) {
    const uint32_t R = m->n_residues, nc = m->n_ctx;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t s64 = 0; s64 < (int64_t)m->n_states; ++s64) {
        const uint32_t s = (uint32_t)s64;
        double *row = out + (size_t)s * R;
        const BeamLogRow fw = beam_lp_row(m, BEAM_FWD, depth, s % nc);
        if (!fw.present) {
            for (uint32_t x = 0; x < R; ++x) row[x] = -INFINITY;
            continue;
        }
        double v[BEAM_MAX_RESIDUES];
        beam_log_row_into(&fw, R, v);
        for (uint32_t x = 0; x < R; ++x)
            row[x] = (v[x] == -INFINITY) ? -INFINITY
                                         : m->cfg.weight_forward * v[x];
    }
}

/*
 * weight_backward * B(depth)[rest, x][oldest] for every state whose oldest
 * slot holds a residue.
 *
 * The kernel reads one CELL from each of R rows per state. Turned around,
 * the row for `(rest, x)` is one row whatever the oldest residue is, and its
 * R cells are the R states `oldest * SK + rest`. So each row is fetched and
 * unpacked once here and scattered, where the kernel fetched it R times.
 *
 * States whose oldest slot is the sentinel are left unwritten; `logz_layer`
 * never reads them.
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
            const BeamLogRow bw = beam_lp_row(m, BEAM_BWD, depth,
                                              rest * A + x);
            double v[BEAM_MAX_RESIDUES];
            if (bw.present) beam_log_row_into(&bw, R, v);
            else for (uint32_t a = 0; a < R; ++a) v[a] = -INFINITY;
            for (uint32_t a = 0; a < R; ++a)
                out[((size_t)a * SK + rest) * R + x] =
                    (v[a] == -INFINITY) ? -INFINITY
                                        : m->cfg.weight_backward * v[a];
        }
    }
}

uint64_t beam_logz_many_bytes(uint32_t n_states, uint32_t n_residues,
                              uint32_t state_shift, uint32_t n_lens,
                              uint32_t ring, uint32_t conc) {
    const uint64_t block = (uint64_t)n_states * n_residues * sizeof(double);
    return (uint64_t)n_lens * beam_logz_state_bytes(n_states)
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
    for (uint32_t j = 0; j < n_lens && ok; ++j) ok = logz_sweep_alloc(&z[j], S);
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
