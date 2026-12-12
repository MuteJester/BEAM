/**
 * @file cross_spectrum.c
 * @brief One model's surprisal spectrum under another model's draws.
 *
 * `beam_model_spectrum` transports a model's own probability over a grid of
 * its own surprisal. Here the two roles are two models: the SOURCE supplies
 * the probability a path carries and the SCORED model supplies the surprisal
 * it accumulates. They must agree on alphabet and max_length, and the
 * source's order must not exceed the scored model's, so one walk over the
 * scored model's states serves both.
 *
 * A SOURCE OF LOWER ORDER. A state is the residues last emitted, newest in
 * the lowest digit, so the state a model of lower order k would be in is the
 * low k digits: `state % radix^k`. The source's own edge weights and its own
 * tail are read there, layer for layer. Along any path they are the terms
 * the source's own sweep adds for that sequence -- each of its forward and
 * backward terms once -- so the mass a path carries is the source's
 * probability of it, exactly as if the source had been written out at the
 * higher order with conditionals that ignore the extra context. With the
 * orders equal the low digits are the whole state and nothing is changed.
 *
 * The arithmetic of a bin is `beam_model_spectrum`'s, term for term and in
 * its order: a target's sources ascending, each giving bin `d` the share `f`
 * of its bin `d - k - 1` and then the share `g` of its bin `d - k`. With the
 * source and the scored model the same model the result is that function's,
 * to the bit; `test_cross_spectrum.c` holds it to that.
 *
 * What is different is the storage. The spectrum keeps a histogram per LIVE
 * state of its one model, because on a foundation model the live set is a
 * seventeenth of the state space. Here a histogram is kept per state: the
 * models this is for are small, and the states that carry mass are the
 * source's, which no cache of the scored model's frontier describes. The
 * grids are charged to the memory budget and refused when they do not fit.
 *
 * THE LOWER TAIL ONLY (`beam_model_cross_lower_tail`). A caller that reads
 * the lower tail up to a known score needs the first bins of the grid and
 * nothing else, and that is far less work: a step never lowers a path's
 * running surprisal, so what has risen past the last bin wanted cannot come
 * back, and it is dropped where it leaves. The bins kept are the full
 * grid's, to the bit -- each is the same products added in the same order,
 * because a bin is only ever written from bins at or below it.
 *
 * The one step that CAN lower the running value is the last: it adds the
 * length's constant `ln Z - ln pi`, of either sign. So the walk keeps as
 * many bins above the last one wanted as the most negative last step is
 * long, and the output is cut after it.
 *
 * ROUNDING DOWN. The split puts a path's mass in the bin its running value
 * falls in and the one above. Rounding every step down instead puts the
 * whole of it in ONE bin `k`, the sum of the whole parts of its `length + 1`
 * steps, so `k <= x < k + length + 1` for a path whose surprisal is at `x`
 * bins. The mass of bins `0..j` is then at least the true mass at or below
 * `j` -- an upper bound on the lower tail from a single read, and half as
 * far from the truth in bins as the bound the split allows.
 */
#include <string.h>

#include "beam/internal.h"
#include "beam/budget.h"
#include "beam/math_internal.h"

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { uint32_t lo, hi; } CrossRange;

/* As spectrum.c does for its own kernel: the CPU picks, at load time, a
 * copy compiled for AVX-512, for AVX2 or for the baseline. Contraction is
 * off, so no copy fuses a multiply into an add and the copies agree to the
 * bit; `test_cross_spectrum.c` holds this kernel to the spectrum's. */
#if defined(__x86_64__) && defined(__ELF__) && defined(__GNUC__) && !BEAM_TSAN
#define CROSS_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define CROSS_CLONES
#endif

/* dst[d] += one edge's share of src for d in [p0, p1): the body of
 * spectrum.c's `spec_move`, one bin at a time.
 *
 * `restrict`: a source row and the row it is moved into are never the same
 * memory (they are different layers' buffers, or a layer and the output),
 * and saying so is what lets the compiler work on several bins at once.
 * Each bin is still its own two products and two sums, in this order, so
 * the result is the same to the bit. */
CROSS_CLONES
static void cross_move(double *restrict dst, const double *restrict src,
                              int64_t k, double f, double g, double fac,
                              uint32_t slo, uint32_t shi, int64_t p0,
                              int64_t p1) {
    const int64_t first = (int64_t)slo + k;
    const int64_t last  = (int64_t)shi + k;
    if (first >= p0 && first < p1) dst[first] += src[slo] * g * fac;
    int64_t d = first + 1 > p0 ? first + 1 : p0;
    const int64_t end = last < p1 ? last : p1;
    for (; d < end; ++d)
        dst[d] = (dst[d] + src[d - k - 1] * f * fac) + src[d - k] * g * fac;
    if (last >= p0 && last < p1) dst[last] += src[shi - 1u] * f * fac;
}

/* dst[d] += the whole of one edge's share of src, `k` bins up, for d in
 * [p0, p1): the step rounded down. */
CROSS_CLONES
static void cross_shift(double *restrict dst, const double *restrict src,
                        int64_t k, double fac, uint32_t slo, uint32_t shi,
                        int64_t p0, int64_t p1) {
    int64_t d = (int64_t)slo + k > p0 ? (int64_t)slo + k : p0;
    const int64_t end = (int64_t)shi + k < p1 ? (int64_t)shi + k : p1;
    for (; d < end; ++d) dst[d] += src[d - k] * fac;
}

/* One target's incoming edge, rounded down: `src` moved `k` bins up, scaled
 * by `fac`, landing in bins [lo, hi). */
typedef struct {
    const double *src;
    int64_t k;
    double fac;
    int64_t lo, hi;
} CrossEdge;

/* The most edges one pass takes: every residue of the nucleotide radix.
 * A wider alphabet moves its edges one at a time. */
#define CROSS_FUSE_MAX 6u
/* Fewer of the source's cells than this are exponentiated without a team. */
#define CROSS_TEAM_CELLS 4096u

/* dst[d] = the sum of every edge's share, for d in [p0, p1) where ALL the
 * edges land: one pass that reads each source once and writes the target
 * once, where one `cross_shift` per edge reads and rewrites the target each
 * time. The terms are added in the edges' order, which is the order the
 * separate passes add them in, so the bin is the same to the bit. */
#define CROSS_TERM(i) (e[i].src[d - e[i].k] * e[i].fac)
#define CROSS_FUSE(n, sum)                                                  \
    CROSS_CLONES                                                            \
    static void cross_fuse##n(double *restrict dst, const CrossEdge *e,     \
                              int64_t p0, int64_t p1) {                     \
        for (int64_t d = p0; d < p1; ++d) dst[d] = (sum);                   \
    }
CROSS_FUSE(2, CROSS_TERM(0) + CROSS_TERM(1))
CROSS_FUSE(3, (CROSS_TERM(0) + CROSS_TERM(1)) + CROSS_TERM(2))
CROSS_FUSE(4, ((CROSS_TERM(0) + CROSS_TERM(1)) + CROSS_TERM(2)) + CROSS_TERM(3))
CROSS_FUSE(5, (((CROSS_TERM(0) + CROSS_TERM(1)) + CROSS_TERM(2))
               + CROSS_TERM(3)) + CROSS_TERM(4))
CROSS_FUSE(6, ((((CROSS_TERM(0) + CROSS_TERM(1)) + CROSS_TERM(2))
                + CROSS_TERM(3)) + CROSS_TERM(4)) + CROSS_TERM(5))

/* Every edge of one target, rounded down, into a row that holds zeros
 * wherever an edge lands. Where they all land, one fused pass; either side
 * of that, each edge by itself. */
static void cross_gather(double *restrict dst, const CrossEdge *e, uint32_t n) {
    int64_t c0 = e[0].lo, c1 = e[0].hi;
    for (uint32_t j = 1; j < n; ++j) {
        if (e[j].lo > c0) c0 = e[j].lo;
        if (e[j].hi < c1) c1 = e[j].hi;
    }
    if (n < 2u || c0 >= c1) { c0 = 0; c1 = 0; }
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t slo = (uint32_t)(e[j].lo - e[j].k);
        const uint32_t shi = (uint32_t)(e[j].hi - e[j].k);
        if (c0 >= c1) {
            cross_shift(dst, e[j].src, e[j].k, e[j].fac, slo, shi, e[j].lo, e[j].hi);
            continue;
        }
        if (e[j].lo < c0)
            cross_shift(dst, e[j].src, e[j].k, e[j].fac, slo, shi, e[j].lo, c0);
        if (c1 < e[j].hi)
            cross_shift(dst, e[j].src, e[j].k, e[j].fac, slo, shi, c1, e[j].hi);
    }
    if (c0 >= c1) return;
    switch (n) {
    case 2: cross_fuse2(dst, e, c0, c1); break;
    case 3: cross_fuse3(dst, e, c0, c1); break;
    case 4: cross_fuse4(dst, e, c0, c1); break;
    case 5: cross_fuse5(dst, e, c0, c1); break;
    default: cross_fuse6(dst, e, c0, c1); break;
    }
}

static BeamError cross_check(const BeamModel *m, const BeamModel *source,
                             const double *weights, const char *who) {
    if (!m || !source || !weights)
        return BEAM_ENULL(!m ? "model" : (!source ? "source model"
                                                  : "weights buffer"));
    if (!m->finalized || !source->finalized) return BEAM_ENOTBUILT();
    if (m->cfg.alphabet != source->cfg.alphabet || m->order < source->order
        || m->max_len != source->max_len)
        return BEAM_FAIL(BEAM_ERR_VARIANT_MISMATCH,
                         "%s: the two models must have the same alphabet and "
                         "max_length, and the source's order must not exceed "
                         "the scored model's; the scored one is %s order %u "
                         "max_length %u and the source is %s order %u "
                         "max_length %u", who, m->alpha->name,
                         (unsigned)m->order, (unsigned)m->max_len,
                         source->alpha->name, (unsigned)source->order,
                         (unsigned)source->max_len);
    return BEAM_OK;
}

/* The walk. `whole` is `beam_model_cross_spectrum`: every one of `keep` bins
 * is kept through the walk and the unspellable mass is carried beside them.
 * Otherwise only the first `keep` bins are wanted: the histograms are that
 * wide plus what the last step can bring back down, nothing is carried
 * beside them, and `one_way` rounds each step down where it would split. */
static BeamError cross_run(const BeamModel *m, const BeamModel *source,
                           uint32_t length, double ds, uint32_t keep,
                           bool whole, bool one_way, double *weights,
                           double *out_unspellable);

BeamError beam_model_cross_spectrum(const BeamModel *m, const BeamModel *source,
                                    uint32_t length, uint32_t bins,
                                    double spacing, double *weights,
                                    double *out_unspellable,
                                    double *out_spacing) {
    BeamError err = cross_check(m, source, weights, __func__);
    if (err != BEAM_OK) return err;
    double ds = 0.0;
    err = beam_spectrum_spacing(m, bins, spacing, &ds);
    if (err != BEAM_OK) return err;
    if (out_spacing) *out_spacing = ds;
    if (out_unspellable) *out_unspellable = 0.0;
    memset(weights, 0, (size_t)bins * sizeof(double));
    if (!beam_length_live(m, length)) return BEAM_EBADLEN(m, length);
    if (!beam_length_live(source, length)) return BEAM_EBADLEN(source, length);
    return cross_run(m, source, length, ds, bins, true, false, weights,
                     out_unspellable);
}

BeamError beam_model_cross_lower_tail(const BeamModel *m, const BeamModel *source,
                                      uint32_t length, double spacing,
                                      uint32_t keep, bool round_down,
                                      double *weights) {
    BeamError err = cross_check(m, source, weights, __func__);
    if (err != BEAM_OK) return err;
    if (keep == 0u)
        return BEAM_ERANGE("%s: there must be at least one bin to keep",
                           __func__);
    if (!(spacing > 0.0) || !isfinite(spacing))
        return BEAM_ERANGE("%s: the spacing must be a positive number of "
                           "nats, got %g", __func__, spacing);
    memset(weights, 0, (size_t)keep * sizeof(double));
    if (!beam_length_live(m, length)) return BEAM_EBADLEN(m, length);
    if (!beam_length_live(source, length)) return BEAM_EBADLEN(source, length);
    return cross_run(m, source, length, spacing, keep, false, round_down,
                     weights, NULL);
}

static BeamError cross_run(const BeamModel *m, const BeamModel *source,
                           uint32_t length, double ds, uint32_t keep,
                           bool whole, bool one_way, double *weights,
                           double *out_unspellable) {
    /* Both models as a reader sweeps them: every layer below asks each for
     * the rows of the states it has reached, and through its view a row is
     * one load where it was a walk to its nearest observed ancestor. The
     * homes are the models' caches' to keep, so the source's are resolved
     * once for every family it is the background of. The same rows either
     * way (dp/row_home.c). */
    BeamModel view_m, view_source;
    m = beam_rows_view(m, &view_m);
    source = beam_rows_view(source, &view_source);
    const uint32_t A = m->n_alphabet, R = m->n_residues, S = m->n_states;
    const uint32_t SK = m->state_shift;
    /* The source's states: the low digits of the scored model's. */
    const uint32_t SB = source->n_states;
    const double off_a = m->log_z[length] - m->log_pi[length];
    const double off_b = source->log_z[length] - source->log_pi[length];

    /* How wide a state's histogram is. All of the grid; or the bins wanted
     * and, above them, as many as the last step can move mass DOWN by. */
    uint32_t bins = keep;
    if (!whole) {
        double *tail = (double *)malloc((size_t)S * sizeof(double));
        if (!tail) return BEAM_EALLOC("the cross-model tail weights");
        beam_tail_weights(m, length, tail);
        double down = 0.0;
        for (uint32_t s = 0; s < S; ++s) {
            if (tail[s] == -INFINITY) continue;
            const double k = floor((-tail[s] + off_a) / ds);
            if (k < down) down = k;
        }
        free(tail);
        if (!(-down <= (double)(UINT32_MAX - keep)))
            return BEAM_ERANGE("%s: at a spacing of %g nats the last step "
                               "spans more bins than a grid can have",
                               __func__, ds);
        bins = keep + (uint32_t)(-down);
    }
    const uint64_t need = 2ull * S * bins * sizeof(double)
                        + ((uint64_t)S + SB) * R * sizeof(double)
                        + (uint64_t)S * (3u * sizeof(double) + 2u * sizeof(CrossRange) + 1u)
                        + (uint64_t)SB * (sizeof(double) + 1u);
    if (!beam_budget_fits(need))
        return beam_budget_refuse("the cross-model spectrum", length, need);

    double *cur = (double *)calloc((size_t)S * bins, sizeof(double));
    double *nxt = (double *)calloc((size_t)S * bins, sizeof(double));
    double *wa = (double *)malloc((size_t)S * R * sizeof(double));
    double *wb = (double *)malloc((size_t)SB * R * sizeof(double));
    double *ta = (double *)malloc((size_t)S * sizeof(double));
    double *tb = (double *)malloc((size_t)SB * sizeof(double));
    /* Mass that already met a transition the scored model cannot spell: its
     * surprisal is infinite whatever follows, so it is carried as one number
     * per state beside the grid and never enters it. Only the whole grid
     * reports it; below a cap it is one more thing above the cap. */
    double *ic = (double *)calloc(S, sizeof(double));
    double *in = (double *)calloc(S, sizeof(double));
    CrossRange *rc = (CrossRange *)malloc((size_t)S * sizeof(CrossRange));
    CrossRange *rn = (CrossRange *)malloc((size_t)S * sizeof(CrossRange));
    uint8_t *av = (uint8_t *)malloc(S);
    uint8_t *avb = (uint8_t *)malloc(SB);
    if (!cur || !nxt || !wa || !wb || !ta || !tb || !ic || !in || !rc || !rn
        || !av || !avb) {
        free(cur); free(nxt); free(wa); free(wb); free(ta); free(tb);
        free(ic); free(in); free(rc); free(rn); free(av); free(avb);
        return BEAM_EALLOC("the cross-model spectrum's histograms");
    }
    for (uint32_t s = 0; s < S; ++s) { rc[s].lo = bins; rc[s].hi = 0; }
    {
        const uint32_t root = S - 1u;
        cur[(size_t)root * bins] = 1.0;
        rc[root].lo = 0; rc[root].hi = 1;
    }

    /* A step that lowered the running value would bring back mass a capped
     * walk has already dropped. No step does -- an edge's weight is a sum of
     * log probabilities -- and a walk that met one says so. */
    int fell = 0;
    /* Rounded down, a target's edges are gathered and moved in one pass. */
    const bool fuse = one_way && A <= CROSS_FUSE_MAX;
    for (uint32_t i = 0; i < length; ++i) {
        memset(avb, 0, SB);
        for (uint32_t s = 0; s < S; ++s) {
            av[s] = (rc[s].lo < rc[s].hi || ic[s] > 0.0) ? 1 : 0;
            if (av[s]) avb[s % SB] = 1;
        }
        beam_layer_weights_live(m, i, length, wa, NULL, av);
        beam_layer_weights_live(source, i, length, wb, NULL, avb);
        /*
         * The source's weights as the factors the walk multiplies by, once
         * per source state. An edge used to exponentiate its own, and every
         * state of the scored model that shares a source state -- all of them
         * that agree in the residues the source keeps -- took the exponential
         * of the same number: 216 states over 36, or over one, where a
         * family is tested against a background of lower order. The same
         * `exp` of the same double, so the same factor.
         *
         * In place, and a dead cell is marked -1, which no exponential is:
         * the edge it belongs to is skipped exactly where it was, by the
         * weight's being -inf and not by a factor's having underflowed.
         */
#ifdef _OPENMP
        const bool wide = beam_threads() > 1
                       && (uint64_t)SB * R >= CROSS_TEAM_CELLS;
#else
        const bool wide = false;
#endif
        if (wide) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
            for (int64_t sb = 0; sb < (int64_t)SB; ++sb) {
                if (!avb[sb]) continue;
                double *row = wb + (size_t)sb * R;
                for (uint32_t x = 0; x < R; ++x)
                    row[x] = row[x] == -INFINITY ? -1.0 : exp(row[x]);
            }
        } else {
            for (uint32_t sb = 0; sb < SB; ++sb) {
                if (!avb[sb]) continue;
                double *row = wb + (size_t)sb * R;
                for (uint32_t x = 0; x < R; ++x)
                    row[x] = row[x] == -INFINITY ? -1.0 : exp(row[x]);
            }
        }
        /* By the residues a target shares with its sources: every target of
         * one `rest` reads the same A source rows, and each target's row is
         * written by one thread only. */
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(|:fell) \
                num_threads(beam_threads())
#endif
        for (int64_t rest64 = 0; rest64 < (int64_t)SK; ++rest64) {
            const uint32_t rest = (uint32_t)rest64;
            for (uint32_t x = 0; x < A; ++x) {
                const uint32_t t = rest * A + x;
                rn[t].lo = bins; rn[t].hi = 0;
                in[t] = 0.0;
                if (x >= R) continue;
                double *dst = nxt + (size_t)t * bins;
                double lost = 0.0;
                CrossEdge edge[CROSS_FUSE_MAX];
                uint32_t n_edge = 0;
                for (uint32_t a = 0; a < A; ++a) {
                    const uint32_t s = a * SK + rest;
                    if (!av[s]) continue;
                    const double fac = wb[(size_t)(s % SB) * R + x];
                    if (fac < 0.0) continue;              /* no mass crosses */
                    lost += ic[s] * fac;
                    const CrossRange sr = rc[s];
                    if (sr.lo >= sr.hi) continue;
                    const double *src = cur + (size_t)s * bins;
                    const double va = wa[(size_t)s * R + x];
                    if (va == -INFINITY) {
                        if (!whole) continue;       /* above any cap */
                        double row = 0.0;
                        for (uint32_t d = sr.lo; d < sr.hi; ++d) row += src[d];
                        lost += row * fac;
                        continue;
                    }
                    const double u = -va / ds;
                    const int64_t k = (int64_t)floor(u);
                    if (k < 0) fell |= 1;
                    int64_t lo = (int64_t)sr.lo + k;
                    int64_t hi = (int64_t)sr.hi + k + (one_way ? 0 : 1);
                    if (lo < 0) lo = 0;
                    if (hi > (int64_t)bins) hi = (int64_t)bins;
                    if (lo >= hi) continue;                 /* all off the grid */
                    if (fuse) {
                        edge[n_edge++] = (CrossEdge){ src, k, fac, lo, hi };
                    } else if (one_way) {
                        cross_shift(dst, src, k, fac, sr.lo, sr.hi, lo, hi);
                    } else {
                        const double f = u - (double)k;
                        cross_move(dst, src, k, f, 1.0 - f, fac, sr.lo, sr.hi, lo, hi);
                    }
                    if ((uint32_t)lo < rn[t].lo) rn[t].lo = (uint32_t)lo;
                    if ((uint32_t)hi > rn[t].hi) rn[t].hi = (uint32_t)hi;
                }
                if (n_edge) cross_gather(dst, edge, n_edge);
                in[t] = lost;
            }
        }
        /* Clear what this layer held, and only that. */
        for (uint32_t s = 0; s < S; ++s) {
            if (rc[s].lo < rc[s].hi)
                memset(cur + (size_t)s * bins + rc[s].lo, 0,
                       (size_t)(rc[s].hi - rc[s].lo) * sizeof(double));
            ic[s] = 0.0;
        }
        { double *t = cur; cur = nxt; nxt = t; }
        { double *t = ic; ic = in; in = t; }
        { CrossRange *t = rc; rc = rn; rn = t; }
    }

    /* The sink: each model's backward tail and its per-length constant. The
     * states in order, so a bin is summed in the order the spectrum sums it. */
    beam_tail_weights(m, length, ta);
    beam_tail_weights(source, length, tb);
    double lost = 0.0;
    for (uint32_t s = 0; s < S; ++s) {
        const CrossRange sr = rc[s];
        const double tail_b = tb[s % SB];
        if (tail_b == -INFINITY) continue;
        const double fac = exp(tail_b - off_b);
        lost += ic[s] * fac;
        if (sr.lo >= sr.hi) continue;
        const double *src = cur + (size_t)s * bins;
        if (ta[s] == -INFINITY) {
            double row = 0.0;
            for (uint32_t d = sr.lo; d < sr.hi; ++d) row += src[d];
            lost += row * fac;
            continue;
        }
        const double u = (-ta[s] + off_a) / ds;
        const int64_t k = (int64_t)floor(u);
        int64_t lo = (int64_t)sr.lo + k;
        int64_t hi = (int64_t)sr.hi + k + (one_way ? 0 : 1);
        if (lo < 0) lo = 0;
        if (hi > (int64_t)keep) hi = (int64_t)keep;
        if (lo >= hi) continue;
        if (one_way) {
            cross_shift(weights, src, k, fac, sr.lo, sr.hi, lo, hi);
        } else {
            const double f = u - (double)k;
            cross_move(weights, src, k, f, 1.0 - f, fac, sr.lo, sr.hi, lo, hi);
        }
    }
    if (out_unspellable) *out_unspellable = lost;

    free(cur); free(nxt); free(wa); free(wb); free(ta); free(tb);
    free(ic); free(in); free(rc); free(rn); free(av); free(avb);
    if (!whole && fell)
        return BEAM_FAIL(BEAM_ERR_INTERNAL,
                         "%s: a step lowered the running surprisal, which a "
                         "capped walk cannot follow; please report this",
                         __func__);
    return BEAM_OK;
}
