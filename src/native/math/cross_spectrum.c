/**
 * @file cross_spectrum.c
 * @brief One model's surprisal spectrum under another model's draws.
 *
 * `beam_model_spectrum` transports a model's own probability over a grid of
 * its own surprisal. Here the two roles are two models: the SOURCE supplies
 * the probability a path carries and the SCORED model supplies the surprisal
 * it accumulates. They must agree on alphabet, order and max_length, so a
 * state of one is a state of the other and one walk serves both.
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
 */
#include <string.h>

#include "beam/internal.h"
#include "beam/budget.h"
#include "beam/math_internal.h"

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { uint32_t lo, hi; } CrossRange;

/* dst[d] += one edge's share of src for d in [p0, p1): the body of
 * spectrum.c's `spec_move`, one bin at a time. */
static inline void cross_move(double *dst, const double *src, int64_t k,
                              double f, double g, double fac, uint32_t slo,
                              uint32_t shi, int64_t p0, int64_t p1) {
    const int64_t first = (int64_t)slo + k;
    const int64_t last  = (int64_t)shi + k;
    if (first >= p0 && first < p1) dst[first] += src[slo] * g * fac;
    int64_t d = first + 1 > p0 ? first + 1 : p0;
    const int64_t end = last < p1 ? last : p1;
    for (; d < end; ++d)
        dst[d] = (dst[d] + src[d - k - 1] * f * fac) + src[d - k] * g * fac;
    if (last >= p0 && last < p1) dst[last] += src[shi - 1u] * f * fac;
}

BeamError beam_model_cross_spectrum(const BeamModel *m, const BeamModel *source,
                                    uint32_t length, uint32_t bins,
                                    double spacing, double *weights,
                                    double *out_unspellable,
                                    double *out_spacing) {
    if (!m || !source || !weights)
        return BEAM_ENULL(!m ? "model" : (!source ? "source model"
                                                  : "weights buffer"));
    if (!m->finalized || !source->finalized) return BEAM_ENOTBUILT();
    if (m->cfg.alphabet != source->cfg.alphabet || m->order != source->order
        || m->max_len != source->max_len)
        return BEAM_FAIL(BEAM_ERR_VARIANT_MISMATCH,
                         "%s: the two models must have the same alphabet, "
                         "order and max_length; the scored one is %s order %u "
                         "max_length %u and the source is %s order %u "
                         "max_length %u", __func__, m->alpha->name,
                         (unsigned)m->order, (unsigned)m->max_len,
                         source->alpha->name, (unsigned)source->order,
                         (unsigned)source->max_len);
    double ds = 0.0;
    BeamError err = beam_spectrum_spacing(m, bins, spacing, &ds);
    if (err != BEAM_OK) return err;
    if (out_spacing) *out_spacing = ds;
    if (out_unspellable) *out_unspellable = 0.0;
    memset(weights, 0, (size_t)bins * sizeof(double));
    if (!beam_length_live(m, length)) return BEAM_EBADLEN(m, length);
    if (!beam_length_live(source, length)) return BEAM_EBADLEN(source, length);

    const uint32_t A = m->n_alphabet, R = m->n_residues, S = m->n_states;
    const uint32_t SK = m->state_shift;
    const uint64_t need = 2ull * S * bins * sizeof(double)
                        + 2ull * S * R * sizeof(double)
                        + (uint64_t)S * (4u * sizeof(double) + 2u * sizeof(CrossRange) + 1u);
    if (!beam_budget_fits(need))
        return beam_budget_refuse("the cross-model spectrum", length, need);

    double *cur = (double *)calloc((size_t)S * bins, sizeof(double));
    double *nxt = (double *)calloc((size_t)S * bins, sizeof(double));
    double *wa = (double *)malloc((size_t)S * R * sizeof(double));
    double *wb = (double *)malloc((size_t)S * R * sizeof(double));
    double *ta = (double *)malloc((size_t)S * sizeof(double));
    double *tb = (double *)malloc((size_t)S * sizeof(double));
    /* Mass that already met a transition the scored model cannot spell: its
     * surprisal is infinite whatever follows, so it is carried as one number
     * per state beside the grid and never enters it. */
    double *ic = (double *)calloc(S, sizeof(double));
    double *in = (double *)calloc(S, sizeof(double));
    CrossRange *rc = (CrossRange *)malloc((size_t)S * sizeof(CrossRange));
    CrossRange *rn = (CrossRange *)malloc((size_t)S * sizeof(CrossRange));
    uint8_t *av = (uint8_t *)malloc(S);
    if (!cur || !nxt || !wa || !wb || !ta || !tb || !ic || !in || !rc || !rn || !av) {
        free(cur); free(nxt); free(wa); free(wb); free(ta); free(tb);
        free(ic); free(in); free(rc); free(rn); free(av);
        return BEAM_EALLOC("the cross-model spectrum's histograms");
    }
    for (uint32_t s = 0; s < S; ++s) { rc[s].lo = bins; rc[s].hi = 0; }
    {
        const uint32_t root = S - 1u;
        cur[(size_t)root * bins] = 1.0;
        rc[root].lo = 0; rc[root].hi = 1;
    }

    for (uint32_t i = 0; i < length; ++i) {
        for (uint32_t s = 0; s < S; ++s)
            av[s] = (rc[s].lo < rc[s].hi || ic[s] > 0.0) ? 1 : 0;
        beam_layer_weights_live(m, i, length, wa, NULL, av);
        beam_layer_weights_live(source, i, length, wb, NULL, av);
        /* By the residues a target shares with its sources: every target of
         * one `rest` reads the same A source rows, and each target's row is
         * written by one thread only. */
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(beam_threads())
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
                for (uint32_t a = 0; a < A; ++a) {
                    const uint32_t s = a * SK + rest;
                    if (!av[s]) continue;
                    const double vb = wb[(size_t)s * R + x];
                    if (vb == -INFINITY) continue;        /* no mass crosses */
                    const double fac = exp(vb);
                    lost += ic[s] * fac;
                    const CrossRange sr = rc[s];
                    if (sr.lo >= sr.hi) continue;
                    const double *src = cur + (size_t)s * bins;
                    const double va = wa[(size_t)s * R + x];
                    if (va == -INFINITY) {
                        double row = 0.0;
                        for (uint32_t d = sr.lo; d < sr.hi; ++d) row += src[d];
                        lost += row * fac;
                        continue;
                    }
                    const double u = -va / ds;
                    const int64_t k = (int64_t)floor(u);
                    int64_t lo = (int64_t)sr.lo + k, hi = (int64_t)sr.hi + k + 1;
                    if (lo < 0) lo = 0;
                    if (hi > (int64_t)bins) hi = (int64_t)bins;
                    if (lo >= hi) continue;                 /* all off the grid */
                    const double f = u - (double)k;
                    cross_move(dst, src, k, f, 1.0 - f, fac, sr.lo, sr.hi, lo, hi);
                    if ((uint32_t)lo < rn[t].lo) rn[t].lo = (uint32_t)lo;
                    if ((uint32_t)hi > rn[t].hi) rn[t].hi = (uint32_t)hi;
                }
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
    const double off_a = m->log_z[length] - m->log_pi[length];
    const double off_b = source->log_z[length] - source->log_pi[length];
    double lost = 0.0;
    for (uint32_t s = 0; s < S; ++s) {
        const CrossRange sr = rc[s];
        if (tb[s] == -INFINITY) continue;
        const double fac = exp(tb[s] - off_b);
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
        int64_t lo = (int64_t)sr.lo + k, hi = (int64_t)sr.hi + k + 1;
        if (lo < 0) lo = 0;
        if (hi > (int64_t)bins) hi = (int64_t)bins;
        if (lo >= hi) continue;
        const double f = u - (double)k;
        cross_move(weights, src, k, f, 1.0 - f, fac, sr.lo, sr.hi, lo, hi);
    }
    if (out_unspellable) *out_unspellable = lost;

    free(cur); free(nxt); free(wa); free(wb); free(ta); free(tb);
    free(ic); free(in); free(rc); free(rn); free(av);
    return BEAM_OK;
}
