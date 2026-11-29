/**
 * @file mellin.c
 * @brief The Mellin transform and its per-length terms.
 */
#include "beam/internal.h"
#include "beam/math_internal.h"
#include "beam/modulus.h"



/* ── Mellin transform ────────────────────────────────────────── */

/**
 * `ln sum_s P(s)^q`, assembled from the per-length tilted partition functions.
 *
 * `sum over length-L sequences of P^q = exp(q * c_L) * Z_q(L)` with
 * `c_L = ln pi(L) - ln Z(L)`, so the lengths combine as a log-sum-exp. Doing
 * that in the log domain rather than by summing exponentials is what keeps a
 * long tail of rare lengths from underflowing out of the total.
 */
/**
 * The widest stretch of real orders, a whole number of vectors, whose sweep
 * fits the budget -- all of them wherever they fit. Each stretch is swept by
 * every thread, so there is nothing to balance and no reason to cut a line
 * of orders that fits.
 */
BeamLinePlan beam_real_plan(uint32_t S, uint32_t R, uint32_t A, uint32_t N,
                            uint32_t nth, uint64_t budget) {
    BeamLinePlan p = {0u, 0u};
    if (N == 0u) return p;
    if (nth == 0u) nth = 1u;
    const uint32_t V = BEAM_REAL_LANES;
    const uint32_t whole = (N + V - 1u) / V * V;
    if (beam_jet_real_bytes(S, R, A, whole, nth) <= budget) {
        p.width = N;
        p.n_stretches = 1u;
        return p;
    }
    uint32_t lo = 0u, hi = whole / V;             /* in vectors; hi does not fit */
    while (hi - lo > 1u) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (beam_jet_real_bytes(S, R, A, mid * V, nth) <= budget) lo = mid;
        else hi = mid;
    }
    const uint32_t fit = lo * V;
    if (fit == 0u) return p;                       /* nothing fits */
    const uint32_t nb = (N + fit - 1u) / fit;
    uint32_t w = (N + nb - 1u) / nb;
    w = (w + V - 1u) / V * V;                      /* within fit: a whole vector count */
    p.width = w;
    p.n_stretches = (N + w - 1u) / w;
    return p;
}

/* Whether a positive order takes the partition-function route. Test hook. */
static bool tilted_partition_route = true;

void beam_tilted_take_partition_route(bool take) {
    tilted_partition_route = take;
}

bool beam_tilted_takes_partition_route(void) { return tilted_partition_route; }

/*
 * A REAL ORDER'S SUM IS A PARTITION FUNCTION.
 *
 * `sum_s w(s)^q` over the sequences of one length, where `w(s)` is the
 * product of the edge weights along `s`, and an edge weighs
 * `exp(weight_forward * log F + weight_backward * log B)`. Raising it to `q`
 * multiplies the two weights by `q` and changes nothing else: the sum is
 * `Z` of the same tables under `q * weight_forward` and
 * `q * weight_backward`.
 *
 * The sweep that used to compute it (`jet_sweep_real`) forms each edge's
 * factor as `exp(q * w - max)`, once per edge per layer per length.
 * `beam_model_finalize` stopped computing `Z` that way: it exponentiates
 * each stored row once and a sweep multiplies two of them per edge
 * (dp/partition.c, dp/row_home.c). On a 23,000-sequence amino-acid model at
 * order 4, every length on one thread: 1.5 s that way against 12.9 s for a
 * Hill number and 52.7 s for a transform.
 *
 * So an order is handed to the same driver, through a copy of the
 * model that differs in its two weights. A copy, because the driver
 * installs the rows' linear weights on what it is given and a reader may
 * not write to the model; shallow, because the tables are the same. The
 * rows' homes do not depend on the weights and are borrowed from the cache
 * where it holds them.
 *
 * NOT THE OLD BITS. A product of two exponentials is not the exponential of
 * a sum: both round, in different places. The two routes agree to about
 * 1e-15 relative in `ln Z_q` (tests/native/test_tilted_logz.c).
 *
 * NOT LARGE ORDERS, AND NOT NEGATIVE ONES (`tilt_fits_linear`). The linear
 * sweep multiplies factors as they are, where `jet_sweep_real` divides each
 * layer's by the largest before it exponentiates. So the linear sweep is
 * exact to rounding only while no factor is small enough to cost a term
 * that matters, and it is wrong, not slow, past that: with every weight a
 * thousand times its size it reports `-inf` for lengths that have paths, or
 * a `ln Z` several per cent off (measured against an enumeration; the
 * driver's `LOGZ_LINEAR_FLOOR` catches a layer that underflows whole, not
 * one that underflows in part).
 *
 * The measure is the SPAN of an order (`beam_tilt_span`): the most nats an
 * edge's tilted weight can lie below zero, `q (w_f + w_b) |least cell|`. An
 * order is taken this way while its span is at most 230, so that no edge
 * factor is under 1e-100 and a term has to be 1e-208 of its layer's largest
 * to fall under a double. What a state can still gain on the others in the
 * layers it has left is bounded, because a row sums to one and so has a
 * cell of at least 1 / R: nowhere near 1e192. At the default weights and a
 * least cell of -23 that is every order up to 10.
 *
 * A larger order keeps `jet_sweep_real`, and so does a negative one, which
 * makes the largest factors of the smallest cells. Order zero is taken:
 * every factor is exactly one there, in either sweep.
 */
double beam_tilt_span(const BeamModel *m, double q) {
    if (!(q >= 0.0) || !isfinite(q)) return INFINITY;
    const double wf = m->cfg.weight_forward, wb = m->cfg.weight_backward;
    if (!(wf >= 0.0 && wb >= 0.0)) return INFINITY;
    double least;
    if (!beam_live_cache_least_cell(m, &least)) {
        least = beam_rows_least_cell(m);
        beam_live_cache_least_cell_publish(m, least);
    }
    /* A dead cell, a cell above zero or a NaN: no span to speak of. */
    if (!(least <= 0.0) || least == -INFINITY) return INFINITY;
    return q * (wf + wb) * -least;
}

/*
 * AND NOT ON A LARGE MODEL. The linear rows are a copy per order, and a
 * sweep reads them wherever its states' rows happen to lie. While they are
 * small that costs nothing; on the foundation model they are 867 MB, and
 * though one order is still summed five times faster this way, thirty-one
 * in one call are not: `jet_sweep_real` carries eight orders through one
 * traversal, and took 6.1 s for them on twenty-four threads against 9.0 s
 * at best. An order's bits may not depend on its company, so the choice is
 * the model's, for every order.
 *
 * Nor may they depend on whether the tables are sparse or dense, so the
 * measure is not what is stored but what was observed: the top rows the
 * corpus reached (`top_rows`), as doubles. Up to 96 MiB of them take this
 * road. Thirty-one orders measure faster than before at 20 MB (a
 * 23,000-sequence repertoire) and at 86 MB (293,000 sequences), on eight
 * threads and on twenty-four; at 813 MB (the foundation) they do not. A
 * model past the limit keeps `jet_sweep_real` for every order, and every
 * bit it had.
 */
static uint64_t tilted_rows_limit = (uint64_t)96u << 20;

void beam_tilted_set_rows_limit(uint64_t bytes) { tilted_rows_limit = bytes; }

bool beam_tilt_is_partition(const BeamModel *m, double q) {
    const uint64_t observed = (m->top_rows[BEAM_FWD] + m->top_rows[BEAM_BWD])
                            * m->n_residues * sizeof(double);
    return beam_tilt_span(m, q) <= BEAM_TILT_LINEAR_SPAN
        && observed <= tilted_rows_limit;
}

static bool tilt_fits_linear(const BeamModel *m, double q) {
    return beam_tilt_is_partition(m, q);
}

/** `held` with both weights multiplied by `q`, for the driver to equip. */
static void tilted_copy(const BeamModel *held, double q, BeamModel *tilted) {
    *tilted = *held;
    tilted->cfg.weight_forward = q * held->cfg.weight_forward;
    tilted->cfg.weight_backward = q * held->cfg.weight_backward;
    /* Whatever the copy carries is somebody else's: homes are the cache's
     * or the model's, never the copy's to free, and linear weights would be
     * another order's. The driver installs what is missing and drops it. */
    tilted->row_home_borrowed = tilted->row_home[BEAM_FWD] != NULL
                             || tilted->row_home[BEAM_BWD] != NULL;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        tilted->row_lin_store[d] = NULL;
        memset(tilted->row_lin[d], 0, sizeof tilted->row_lin[d]);
    }
}

BeamError beam_tilted_log_zs(const BeamModel *m, double q, double *lz) {
    if (!m || !lz) return BEAM_ENULL(!m ? "model" : "output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (!(q >= 0.0) || !isfinite(q))
        return BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,
                        "a tilt taken as a partition function must be finite "
                        "and not negative, got %g", q);
    const uint32_t n = m->n_len_slots;
    for (uint32_t L = 0; L < n; ++L) lz[L] = -INFINITY;
    uint32_t *work = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!work) return BEAM_EALLOC("the per-length work list");
    const uint32_t nw = beam_live_lengths_desc(m, work);

    BeamModel rows, tilted;
    tilted_copy(beam_rows_view(m, &rows), q, &tilted);
    const BeamError e = beam_partition_functions(&tilted, work, nw, lz,
                                                 "a tilted sum");
    free(work);
    return e;
}

/**
 * `ln Z_q(L)` for the real orders qs[0 .. nq): `lzs[j * n_len_slots + L]`,
 * `-inf` for a length that carries no tilted mass. One routine for one order
 * and for many, so the two agree to the bit: an order's value depends on q
 * alone (see jet_sweep_real).
 *
 * One (length, stretch) at a time, each swept by every thread, in one
 * workspace; every length's live frontier is built first, in parallel.
 */
static BeamError real_lzs_swept(const BeamModel *m, const double *qs,
                                uint32_t nq, double *lzs);

static BeamError real_lzs(const BeamModel *m, const double *qs, uint32_t nq,
                          double *lzs) {
    const uint32_t n = m->n_len_slots;
    if (nq == 0u) return BEAM_OK;
    if (!tilted_partition_route) return real_lzs_swept(m, qs, nq, lzs);

    /* The orders the linear sweep can carry as partition functions, their
     * (order, length) sweeps in one loop; the rest together, as before,
     * each other's only company. Either way an order's value is a function
     * of the order alone. */
    uint32_t n_lin = 0;
    for (uint32_t j = 0; j < nq; ++j) n_lin += tilt_fits_linear(m, qs[j]) ? 1u : 0u;
    const uint32_t n_rest = nq - n_lin;
    if (n_lin) {
        BeamModel *copy = (BeamModel *)malloc((size_t)n_lin * sizeof(BeamModel));
        BeamModel **ms = (BeamModel **)malloc((size_t)n_lin * sizeof(BeamModel *));
        double **out = (double **)malloc((size_t)n_lin * sizeof(double *));
        uint32_t *work = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        if (!copy || !ms || !out || !work) {
            free(copy); free(ms); free(out); free(work);
            return BEAM_EALLOC("the per-length Mellin work list");
        }
        const uint32_t nw = beam_live_lengths_desc(m, work);
        BeamModel rows;
        const BeamModel *held = beam_rows_view(m, &rows);
        uint32_t k = 0;
        for (uint32_t j = 0; j < nq; ++j) {
            if (!tilt_fits_linear(m, qs[j])) continue;
            double *lz = lzs + (size_t)j * n;
            for (uint32_t L = 0; L < n; ++L) lz[L] = -INFINITY;
            tilted_copy(held, qs[j], &copy[k]);
            ms[k] = &copy[k];
            out[k++] = lz;
        }
        const BeamError e = beam_partition_functions_together(
            ms, n_lin, work, nw, out, "a tilted sum");
        free(copy); free(ms); free(out); free(work);
        if (e != BEAM_OK) return e;
    }
    if (n_rest == 0u) return BEAM_OK;
    if (n_rest == nq) return real_lzs_swept(m, qs, nq, lzs);
    double *rq = (double *)malloc((size_t)n_rest * sizeof(double));
    double *rl = (double *)malloc((size_t)n_rest * n * sizeof(double));
    if (!rq || !rl) {
        free(rq); free(rl);
        return BEAM_EALLOC("the per-length Mellin work list");
    }
    uint32_t k = 0;
    for (uint32_t j = 0; j < nq; ++j)
        if (!tilt_fits_linear(m, qs[j])) rq[k++] = qs[j];
    const BeamError e = real_lzs_swept(m, rq, n_rest, rl);
    k = 0;
    for (uint32_t j = 0; j < nq && e == BEAM_OK; ++j)
        if (!tilt_fits_linear(m, qs[j]))
            memcpy(lzs + (size_t)j * n, rl + (size_t)(k++) * n,
                   (size_t)n * sizeof(double));
    free(rq); free(rl);
    return e;
}

/* The sweep that exponentiates each edge: every order it is given, in
 * vectors of eight. What every real order took before, and what an order at
 * or below zero still takes. */
static BeamError real_lzs_swept(const BeamModel *m, const double *qs,
                                uint32_t nq, double *lzs) {
    const uint32_t n = m->n_len_slots;
    if (nq == 0u) return BEAM_OK;

    uint32_t *work = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!work) return BEAM_EALLOC("the per-length Mellin work list");
    for (size_t k = 0; k < (size_t)nq * n; ++k) lzs[k] = -INFINITY;
    const uint32_t nw = beam_live_lengths_desc(m, work);
    /*
     * TWO counts, and the difference between them is the whole of this.
     * `team` is the plan: how many threads the regions below actually run
     * with, which falls as the machine fills. `widest` is the widest team
     * this process could ever plan, and every GEOMETRY and every figure
     * quoted to the caller comes from it.
     *
     * Deriving the geometry from the plan made it follow the weather. Two
     * identical calls a second apart quoted "about 2.81 MB of scratch" and
     * "about 2.82 MB", and at a low enough budget the same drift decided
     * whether the call was REFUSED. A refusal the caller has to act on
     * cannot depend on how busy the box happens to be.
     *
     * The workspace keeps the TEAM, because `jet_sweep_real` takes its own
     * `num_threads` from `wk->nth`: built for `widest` it would run a wide
     * team on a busy machine, which is the cost this policy exists to avoid.
     * That leaves the guard's figure ABOVE what it guards, by the one term
     * `beam_jet_real_bytes` scales by the thread count -- the safe direction,
     * and the documented exception to budget.h's rule that a guard's figure
     * comes from the same expression as its allocation. It is why the figure
     * reads as a worst case and not as the exact allocation: the alternative
     * is a refusal that moves.
     */
    const int th = beam_threads();
    const uint32_t team = th > 0 ? (uint32_t)th : 1u;
    const uint32_t widest = (uint32_t)beam_layout_threads();
    const BeamLinePlan plan = beam_real_plan(m->n_states, m->n_residues,
                                             m->n_alphabet, nq, widest,
                                             beam_model_memory_budget());
    if (nw && plan.width == 0u) {
        const uint32_t at = work[0];
        free(work);
        return beam_budget_refuse("a tilted per-length sweep", at,
                                  beam_jet_real_bytes(m->n_states, m->n_residues,
                                                      m->n_alphabet,
                                                      BEAM_REAL_LANES, widest));
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads((int)team)
#endif
    for (int64_t k = 0; k < (int64_t)nw; ++k) {
        LiveHandle h;
        if (beam_live_acquire(m, work[k], &h) == BEAM_OK) beam_live_release(&h);
    }
    BeamError failed = BEAM_OK;
    const uint32_t width = plan.width, nb = plan.n_stretches;
    const uint64_t items = (uint64_t)nw * nb;
    BeamRealWork *wk = NULL;
    if (items) {
        const uint64_t need = beam_jet_real_bytes(m->n_states, m->n_residues,
                                                  m->n_alphabet, width, widest);
        if (!beam_budget_fits(need)) {
            const uint32_t at = work[0];
            free(work);
            return beam_budget_refuse("a tilted per-length sweep", at, need);
        }
        wk = beam_real_work_new(m, width, team);
        if (!wk) {
            free(work);
            return BEAM_EALLOC("the real-order sweep workspace");
        }
    }
    for (uint64_t k = 0; k < items && failed == BEAM_OK; ++k) {
        const uint32_t L  = work[k / nb];
        const uint32_t q0 = (uint32_t)(k % nb) * width;
        const uint32_t wq = nq - q0 < width ? nq - q0 : width;
        const BeamError e = jet_sweep_real(m, wk, L, qs + q0, wq,
                                           lzs + (size_t)q0 * n + L, n);
        if (e != BEAM_OK) failed = e;
    }
    beam_real_work_free(wk);
    free(work);
    if (failed != BEAM_OK)
        return BEAM_FAIL(failed,
                        "a per-length tilted sweep could not be computed");
    return BEAM_OK;
}

/**
 * The same, combined per order into `terms[j * n_len_slots + L] = q c_L +
 * ln Z_q(L)` and its maximum over the lengths, `out_max[j]`.
 *
 * The orders the model already holds length weights for are read from its
 * cache (memory/live_cache.c) and only the rest are swept, together, and
 * then remembered. That an order swept in different company comes out the
 * same to the bit is `real_lzs`'s own property, the one that makes one
 * order and many agree, so which of the two happened does not show.
 */
static BeamError real_terms(const BeamModel *m, const double *qs, uint32_t nq,
                            double *terms, double *out_max) {
    const uint32_t n = m->n_len_slots;
    for (size_t k = 0; k < (size_t)nq * n; ++k) terms[k] = -INFINITY;
    for (uint32_t j = 0; j < nq; ++j) out_max[j] = -INFINITY;
    if (nq == 0u) return BEAM_OK;

    double *lzs = (double *)malloc((size_t)nq * n * sizeof(double));
    double *todo_q = (double *)malloc((size_t)nq * sizeof(double));
    uint32_t *todo = (uint32_t *)malloc((size_t)nq * sizeof(uint32_t));
    if (!lzs || !todo_q || !todo) {
        free(lzs); free(todo_q); free(todo);
        return BEAM_EALLOC("the per-length Mellin work list");
    }
    uint32_t nt = 0;
    for (uint32_t j = 0; j < nq; ++j) {
        if (beam_live_cache_mellin(m, qs[j], lzs + (size_t)j * n)) continue;
        todo_q[nt] = qs[j];
        todo[nt++] = j;
    }
    if (nt) {
        /* Swept into a block of their own, so that the orders not held are
         * each other's only company, then put where the caller asked. */
        double *swept = nt == nq
            ? lzs : (double *)malloc((size_t)nt * n * sizeof(double));
        BeamError e = swept ? real_lzs(m, todo_q, nt, swept)
                            : BEAM_EALLOC("the per-length Mellin work list");
        for (uint32_t k = 0; k < nt && e == BEAM_OK; ++k) {
            const double *lz = swept + (size_t)k * n;
            if (swept != lzs)
                memcpy(lzs + (size_t)todo[k] * n, lz, (size_t)n * sizeof(double));
            beam_live_cache_mellin_publish(m, todo_q[k], lz);
        }
        if (swept != lzs) free(swept);
        if (e != BEAM_OK) {
            free(lzs); free(todo_q); free(todo);
            return e;
        }
    }
    free(todo_q); free(todo);

    /* Per order, scanned in ascending length. */
    for (uint32_t j = 0; j < nq; ++j) {
        const double q = qs[j];
        const double *lz = lzs + (size_t)j * n;
        double *tj = terms + (size_t)j * n;
        double mx = -INFINITY;
        for (uint32_t L = 1; L < n; ++L) {
            if (!beam_length_live(m, L) || lz[L] == -INFINITY) continue;
            tj[L] = q * (m->log_pi[L] - m->log_z[L]) + lz[L];
            if (tj[L] > mx) mx = tj[L];
        }
        out_max[j] = mx;
    }
    free(lzs);
    return BEAM_OK;
}


BeamError beam_mellin_terms(const BeamModel *m, double q, double *terms,
                             double *out_max) {
    return real_terms(m, &q, 1u, terms, out_max);
}

BeamError beam_model_log_mellin(const BeamModel *m, double q, double *out) {
    if (!m || !out) return BEAM_ENULL(!m ? "model" : "output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    /* Every sweep below reads the same rows; see `beam_rows_view`. */
    BeamModel rows;
    m = beam_rows_view(m, &rows);

    double *terms = (double *)malloc(m->n_len_slots * sizeof(double));
    if (!terms) return BEAM_EALLOC("the per-length Mellin terms");
    double mx = 0.0;
    BeamError e = beam_mellin_terms(m, q, terms, &mx);
    if (e != BEAM_OK) { free(terms); return e; }
    if (mx == -INFINITY) { free(terms); *out = -INFINITY; return BEAM_OK; }

    double acc = 0.0;
    for (uint32_t L = 0; L < m->n_len_slots; ++L)
        if (terms[L] != -INFINITY) acc += exp(terms[L] - mx);
    free(terms);
    *out = mx + log(acc);
    return BEAM_OK;
}


/* ── Many orders in one pass ─────────────────────────────────── */

/**
 * `beam_mellin_terms` at `nq` orders from one sweep of each length: the same
 * routine, so `terms[j * n_len_slots + L]` and `out_max[j]` are bit-identical
 * to what `beam_mellin_terms(m, qs[j], ...)` writes, whatever the budget, the
 * thread count, or the company `qs[j]` keeps.
 */
static BeamError mellin_terms_many(const BeamModel *m, const double *qs,
                                   uint32_t nq, double *terms,
                                   double *out_max) {
    return real_terms(m, qs, nq, terms, out_max);
}

BeamError beam_model_log_mellin_many(const BeamModel *m, const double *qs,
                                     size_t nq, double *out) {
    if (!m) return BEAM_ENULL("model");
    if (nq && (!qs || !out)) return BEAM_ENULL(!qs ? "orders" : "output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (nq == 0u) return BEAM_OK;
    if (nq > UINT32_MAX)
        return BEAM_ERANGE("%s: %zu orders in one call; the limit is %u",
                           __func__, nq, (unsigned)UINT32_MAX);
    /* Every sweep below reads the same rows; see `beam_rows_view`. */
    BeamModel rows;
    m = beam_rows_view(m, &rows);

    const uint32_t n = m->n_len_slots;
    double *terms = (double *)malloc(nq * n * sizeof(double));
    double *mx = (double *)malloc(nq * sizeof(double));
    if (!terms || !mx) {
        free(terms); free(mx);
        return BEAM_EALLOC("the per-length many-order Mellin terms");
    }
    const BeamError e = mellin_terms_many(m, qs, (uint32_t)nq, terms, mx);
    if (e != BEAM_OK) { free(terms); free(mx); return e; }

    /* `beam_model_log_mellin`'s tail, per order. */
    for (size_t j = 0; j < nq; ++j) {
        if (mx[j] == -INFINITY) { out[j] = -INFINITY; continue; }
        const double *tj = terms + j * n;
        double acc = 0.0;
        for (uint32_t L = 0; L < n; ++L)
            if (tj[L] != -INFINITY) acc += exp(tj[L] - mx[j]);
        out[j] = mx[j] + log(acc);
    }
    free(terms); free(mx);
    return BEAM_OK;
}


/* ── Complex orders ──────────────────────────────────────────── */

BeamError beam_model_log_mellin_complex(const BeamModel *m, const double *q_re,
                                        const double *q_im, size_t nq,
                                        double *out_re, double *out_im) {
    if (!m) return BEAM_ENULL("model");
    if (nq && (!q_re || !q_im || !out_re || !out_im))
        return BEAM_ENULL(!q_re ? "real parts" : !q_im ? "imaginary parts"
                                               : "output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (nq == 0u) return BEAM_OK;
    if (nq > UINT32_MAX)
        return BEAM_ERANGE("%s: %zu orders in one call; the limit is %u",
                           __func__, nq, (unsigned)UINT32_MAX);
    /* Every sweep below reads the same rows; see `beam_rows_view`. */
    BeamModel rows;
    m = beam_rows_view(m, &rows);
    for (size_t j = 0; j < nq; ++j)
        if (!isfinite(q_re[j]) || !isfinite(q_im[j]))
            return BEAM_ERANGE("%s: order %zu is %g%+gi; orders must be finite",
                               __func__, j, q_re[j], q_im[j]);

    const uint32_t n = m->n_len_slots;
    const uint32_t N = (uint32_t)nq;
    uint32_t *work = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *lmod = (double *)malloc((size_t)N * n * sizeof(double));
    double *lph  = (double *)malloc((size_t)N * n * sizeof(double));
    if (!work || !lmod || !lph) {
        free(work); free(lmod); free(lph);
        return BEAM_EALLOC("the per-length complex Mellin terms");
    }
    for (size_t k = 0; k < (size_t)N * n; ++k) { lmod[k] = -INFINITY; lph[k] = 0.0; }
    const uint32_t nw = beam_live_lengths_desc(m, work);

    /* Budgeted exactly as `mellin_terms_many`: the widest fusion that leaves
     * room for one sweep per thread, equal blocks when the orders do not fit
     * one sweep, and a refusal only when a single order does not fit. */
    const uint32_t S = m->n_states, R = m->n_residues;
    const uint64_t base = beam_jet_cfan_bytes(S, R, 0u);
    const uint64_t per_tilt = beam_jet_cfan_bytes(S, R, 1u) - base;
    /*
     * The widest team this process could ever plan, NOT the plan. The budget
     * is divided by this count just below and the stretch width and count
     * derived from the result, so a plan that moves with the machine's load
     * would move the figure in the refusal below with it. The team that
     * actually runs is `conc`, which `beam_budget_concurrency` caps by the
     * plan -- so the geometry is fixed and the parallelism still adapts.
     */
    uint32_t want = (uint32_t)beam_layout_threads();
    if (nw && want > nw) want = nw;
    const uint64_t room = beam_model_memory_budget() / want;
    const uint64_t fit = room > base ? (room - base) / per_tilt : 0u;
    uint32_t width = fit >= N ? N : (fit > 0u ? (uint32_t)fit : 1u);
    const uint32_t nb = (N + width - 1u) / width;
    width = (N + nb - 1u) / nb;

    const uint64_t items = (uint64_t)nw * nb;
    const uint64_t need = beam_jet_cfan_bytes(S, R, width);
    const uint32_t conc = beam_budget_concurrency(
        need, items == 0u ? 1u : (items > UINT32_MAX ? UINT32_MAX
                                                     : (uint32_t)items));
    if (items && conc == 0u) {
        const uint32_t at = work[0];
        free(work); free(lmod); free(lph);
        return beam_budget_refuse("a complex tilted per-length sweep", at, need);
    }

    BeamWorst failed = BEAM_OK;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(max:failed) \
            num_threads((int)conc)
#endif
    for (int64_t k = 0; k < (int64_t)items; ++k) {
        const uint32_t L  = work[(uint64_t)k / nb];
        const uint32_t q0 = (uint32_t)((uint64_t)k % nb) * width;
        const uint32_t wq = N - q0 < width ? N - q0 : width;
        const BeamError e = jet_sweep_cfan(m, L, q_re + q0, q_im + q0, wq,
                                           lmod + (size_t)q0 * n + L,
                                           lph + (size_t)q0 * n + L, n);
        if (e != BEAM_OK) failed = beam_worst_of(failed, e);
    }
    free(work);
    if (failed != BEAM_OK) {
        free(lmod); free(lph);
        return BEAM_FAIL(beam_worst_error(failed),
                        "a complex per-length tilted sweep could not be computed");
    }

    /*
     * Combine the lengths. Length L contributes
     *     exp(q c_L) Z_q(L),   c_L = ln pi(L) - ln Z(L),
     * whose log-modulus is `re(q) c_L + lmod[L]` and whose phase is
     * `im(q) c_L + lph[L]`. Summed in ascending length after shifting by the
     * largest log-modulus, as the real transform's log-sum-exp is.
     */
    for (uint32_t j = 0; j < N; ++j) {
        const double *lm = lmod + (size_t)j * n;
        const double *lp = lph + (size_t)j * n;
        double mx = -INFINITY;
        for (uint32_t L = 1; L < n; ++L) {
            if (!beam_length_live(m, L) || lm[L] == -INFINITY) continue;
            const double t = q_re[j] * (m->log_pi[L] - m->log_z[L]) + lm[L];
            if (t > mx) mx = t;
        }
        if (mx == -INFINITY) { out_re[j] = -INFINITY; out_im[j] = 0.0; continue; }
        double ar = 0.0, ai = 0.0;
        for (uint32_t L = 1; L < n; ++L) {
            if (!beam_length_live(m, L) || lm[L] == -INFINITY) continue;
            const double c = m->log_pi[L] - m->log_z[L];
            const double mod = exp(q_re[j] * c + lm[L] - mx);
            const double ph = q_im[j] * c + lp[L];
            ar += mod * cos(ph);
            ai += mod * sin(ph);
        }
        const double a = beam_modulus(ar, ai);
        if (!(a > 0.0)) { out_re[j] = -INFINITY; out_im[j] = 0.0; continue; }
        out_re[j] = mx + log(a);
        out_im[j] = atan2(ai, ar);
    }
    free(lmod); free(lph);
    return BEAM_OK;
}


/* ── A vertical line ─────────────────────────────────────────── */

/* The narrowest stretch the balance above will make; see there. */
/* Budgeted as the line sweep itself. Where the orders are split into
 * stretches does not change any order's bits (see jet_sweep_line), so the
 * width is chosen for speed within the memory budget.
 *
 * AS WIDE AS THE BUDGET ALLOWS. Each stretch of each length is swept by all
 * the threads at once, which share out a layer's targets, so a stretch needs
 * no company to keep them busy and every extra stretch only repeats work that
 * is per edge rather than per order: the layer's weights, each edge's modulus
 * and fixed rotations. The line is therefore one stretch wherever it fits,
 * and otherwise the fewest stretches of whole blocks that do.
 *
 * It used to be the other way round -- many narrow stretches, one thread
 * each -- which left threads idle whenever there were fewer stretches than
 * threads: a 128-order line on the 27-length foundation ran 13 of 40. */
BeamLinePlan beam_line_plan(uint32_t S, uint32_t R, uint32_t A, uint32_t N,
                            uint32_t nth, uint64_t budget) {
    BeamLinePlan p = {0u, 0u};
    if (N == 0u) return p;
    if (nth == 0u) nth = 1u;
    const uint32_t L = BEAM_LINE_LANES;
    const uint32_t whole = (N + L - 1u) / L * L;
    if (beam_jet_line_bytes(S, R, A, whole, nth) <= budget) {
        p.width = N;
        p.n_stretches = 1u;
        return p;
    }
    /* The widest whole number of chains that fits, by bisection: the bytes
     * grow with the width. */
    uint32_t lo = 0u, hi = whole / L;              /* in chains; hi does not fit */
    while (hi - lo > 1u) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (beam_jet_line_bytes(S, R, A, mid * L, nth) <= budget) lo = mid;
        else hi = mid;
    }
    uint32_t fit = lo * L;
    if (fit == 0u) return p;                        /* nothing fits */
    const uint32_t grain = fit >= BEAM_LINE_BLOCK ? BEAM_LINE_BLOCK : L;
    fit -= fit % grain;
    /* Even the stretches out, in whole grains: still within `fit`, which is
     * a whole number of them. */
    uint32_t nb = (N + fit - 1u) / fit;
    uint32_t w = (N + nb - 1u) / nb;
    w = (w + grain - 1u) / grain * grain;
    p.width = w;
    p.n_stretches = (N + w - 1u) / w;
    return p;
}

BeamError beam_model_log_mellin_line(const BeamModel *m, double re, double im0,
                                     double dim, size_t nq, double *out_re,
                                     double *out_im) {
    if (!m) return BEAM_ENULL("model");
    if (nq && (!out_re || !out_im)) return BEAM_ENULL("output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (!isfinite(re) || !isfinite(im0) || !isfinite(dim))
        return BEAM_ERANGE("%s: the line %g + i(%g + k %g) must be finite",
                           __func__, re, im0, dim);
    if (nq == 0u) return BEAM_OK;
    if (nq > UINT32_MAX)
        return BEAM_ERANGE("%s: %zu orders in one call; the limit is %u",
                           __func__, nq, (unsigned)UINT32_MAX);
    /* Every sweep below reads the same rows; see `beam_rows_view`. */
    BeamModel rows;
    m = beam_rows_view(m, &rows);

    const uint32_t n = m->n_len_slots;
    const uint32_t N = (uint32_t)nq;
    uint32_t *work = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *lmod = (double *)malloc((size_t)N * n * sizeof(double));
    double *lph  = (double *)malloc((size_t)N * n * sizeof(double));
    if (!work || !lmod || !lph) {
        free(work); free(lmod); free(lph);
        return BEAM_EALLOC("the per-length line Mellin terms");
    }
    for (size_t k = 0; k < (size_t)N * n; ++k) { lmod[k] = -INFINITY; lph[k] = 0.0; }
    const uint32_t nw = beam_live_lengths_desc(m, work);
    /*
     * TWO counts, and the difference between them is the whole of this.
     * `team` is the plan: how many threads the regions below actually run
     * with, which falls as the machine fills. `widest` is the widest team
     * this process could ever plan, and every GEOMETRY and every figure
     * quoted to the caller comes from it.
     *
     * Deriving the geometry from the plan made it follow the weather. Two
     * identical calls a second apart quoted "about 2.81 MB of scratch" and
     * "about 2.82 MB", and at a low enough budget the same drift decided
     * whether the call was REFUSED. A refusal the caller has to act on
     * cannot depend on how busy the box happens to be.
     *
     * The workspace keeps the TEAM, because `jet_sweep_line` takes its own
     * `num_threads` from `wk->nth`: built for `widest` it would run a wide
     * team on a busy machine, which is the cost this policy exists to avoid.
     * That leaves the guard's figure ABOVE what it guards, by the one term
     * `beam_jet_line_bytes` scales by the thread count -- the safe direction,
     * and the documented exception to budget.h's rule that a guard's figure
     * comes from the same expression as its allocation. It is why the figure
     * reads as a worst case and not as the exact allocation: the alternative
     * is a refusal that moves.
     */
    const int th = beam_threads();
    const uint32_t team = th > 0 ? (uint32_t)th : 1u;
    const uint32_t widest = (uint32_t)beam_layout_threads();
    const BeamLinePlan plan = beam_line_plan(m->n_states, m->n_residues,
                                             m->n_alphabet, N, widest,
                                             beam_model_memory_budget());
    const uint32_t width = plan.width, nb = plan.n_stretches;
    if (nw && width == 0u) {
        const uint32_t at = work[0];
        free(work); free(lmod); free(lph);
        return beam_budget_refuse("a complex tilted line sweep", at,
                                  beam_jet_line_bytes(m->n_states, m->n_residues,
                                                      m->n_alphabet,
                                                      BEAM_LINE_LANES, widest));
    }

    /* One (length, stretch) at a time; each uses every thread, and all of
     * them one workspace. */
    BeamError failed = BEAM_OK;
    const uint64_t items = (uint64_t)nw * nb;
    BeamLineWork *wk = NULL;
    /* Each length's live frontier first, all at once, into the model's
     * cache: the sweeps below take one length at a time, so a frontier they
     * built for themselves would be built with every other thread waiting --
     * 11.7 s of a 20.7 s first line on the foundation. Where the cache cannot
     * hold them this builds nothing lasting and the sweeps build their own. */
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads((int)team)
#endif
    for (int64_t k = 0; k < (int64_t)nw; ++k) {
        LiveHandle h;
        if (beam_live_acquire(m, work[k], &h) == BEAM_OK) beam_live_release(&h);
    }
    if (items) {
        const uint64_t need = beam_jet_line_bytes(m->n_states, m->n_residues,
                                                  m->n_alphabet, width, widest);
        if (!beam_budget_fits(need)) {
            const uint32_t at = work[0];
            free(work); free(lmod); free(lph);
            return beam_budget_refuse("a complex tilted line sweep", at, need);
        }
        wk = beam_line_work_new(m, width, team);
        if (!wk) {
            free(work); free(lmod); free(lph);
            return BEAM_EALLOC("the complex line-sweep workspace");
        }
    }
    for (uint64_t k = 0; k < items && failed == BEAM_OK; ++k) {
        const uint32_t L  = work[k / nb];
        const uint32_t q0 = (uint32_t)(k % nb) * width;
        const uint32_t wq = N - q0 < width ? N - q0 : width;
        const BeamError e = jet_sweep_line(m, wk, L, re, im0, dim, q0, wq,
                                           lmod + (size_t)q0 * n + L,
                                           lph + (size_t)q0 * n + L, n);
        if (e != BEAM_OK) failed = e;
    }
    beam_line_work_free(wk);
    free(work);
    if (failed != BEAM_OK) {
        free(lmod); free(lph);
        return BEAM_FAIL(failed,
                        "a complex per-length line sweep could not be computed");
    }

    /* The lengths combined exactly as in `beam_model_log_mellin_complex`. */
    for (uint32_t j = 0; j < N; ++j) {
        const double qi = im0 + (double)j * dim;
        const double *lm = lmod + (size_t)j * n;
        const double *lp = lph + (size_t)j * n;
        double mx = -INFINITY;
        for (uint32_t L = 1; L < n; ++L) {
            if (!beam_length_live(m, L) || lm[L] == -INFINITY) continue;
            const double t = re * (m->log_pi[L] - m->log_z[L]) + lm[L];
            if (t > mx) mx = t;
        }
        if (mx == -INFINITY) { out_re[j] = -INFINITY; out_im[j] = 0.0; continue; }
        double ar = 0.0, ai = 0.0;
        for (uint32_t L = 1; L < n; ++L) {
            if (!beam_length_live(m, L) || lm[L] == -INFINITY) continue;
            const double c = m->log_pi[L] - m->log_z[L];
            const double mod = exp(re * c + lm[L] - mx);
            const double ph = qi * c + lp[L];
            ar += mod * cos(ph);
            ai += mod * sin(ph);
        }
        const double a = beam_modulus(ar, ai);
        if (!(a > 0.0)) { out_re[j] = -INFINITY; out_im[j] = 0.0; continue; }
        out_re[j] = mx + log(a);
        out_im[j] = atan2(ai, ar);
    }
    free(lmod); free(lph);
    return BEAM_OK;
}
