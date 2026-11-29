/**
 * @file scoring.c
 * @brief Direct sequence scoring and the mixed per-residue weight.
 */
#include <string.h>

#include "beam/internal.h"
#include "beam/mixing.h"

#ifdef _OPENMP
#include <omp.h>
#endif



/*
 * One direction's per-residue log term. The dense table has a row for every
 * (depth, context) whether or not it was observed, so an unobserved row reads
 * as twenty cells of -INFINITY; the sparse table omits it and reports absence.
 */
double beam_mix(const BeamModel *m, BeamDir dir, uint32_t depth,
                uint32_t ctx, uint32_t x) {
    return m->cfg.sparse ? beam_cell_sparse(m, dir, depth, ctx, x)
                         : beam_cell_dense(m, dir, depth, ctx, x);
}

/* ── Direct sequence scoring ─────────────────────────────────── */

/**
 * Sum of both directions' contributions over every residue, before the length
 * prior and the partition function. This is the quantity the DAG's edge
 * weights plus its tail weight also sum to.
 *
 * The forward term is read at depth `p` from the N-terminus and the backward
 * term at depth `len-1-p` from the C-terminus. Those two depths sum to
 * `len-1`, which is why neither table needs a length axis.
 */
double beam_raw_log_weight(const BeamModel *m, const uint8_t *s,
                           uint32_t len) {
    double total = 0.0;
    for (uint32_t p = 0; p < len; ++p) {
        const uint32_t x = s[p];

        const double f = beam_mix(
            m, BEAM_FWD, p,
            beam_ctx_forward(s, (int32_t)p, m->order, m->n_alphabet), x);
        if (f == -INFINITY) return -INFINITY;

        const uint32_t r = len - 1u - p;
        const double b = beam_mix(
            m, BEAM_BWD, r,
            beam_ctx_backward_finalized(s, (int32_t)p, len, m->order,
                                        m->n_alphabet), x);
        if (b == -INFINITY) return -INFINITY;

        total += m->cfg.weight_forward * f + m->cfg.weight_backward * b;
    }
    return total;
}

/* ln P of an encoded sequence: the one scoring path every entry point uses. */
static double log_pseq_encoded(const BeamModel *m, const uint8_t *buf,
                               uint32_t len) {
    if (!isfinite(m->log_pi[len]) || !isfinite(m->log_z[len])) return -INFINITY;
    const double raw = beam_raw_log_weight(m, buf, len);
    if (raw == -INFINITY) return -INFINITY;
    return raw + m->log_pi[len] - m->log_z[len];
}

double beam_model_log_pseq(const BeamModel *m, const char *seq) {
    if (!m || !m->finalized || !seq) return -INFINITY;
    uint8_t buf[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    if (!beam_encode(m, seq, buf, &len)) return -INFINITY;
    return log_pseq_encoded(m, buf, len);
}

BeamError beam_model_log_pseq_packed(const BeamModel *m, const char *data,
                                     uint64_t data_len, const int64_t *offsets,
                                     uint64_t n, double *out) {
    if (!m || !offsets || (!out && n) || (!data && data_len))
        return BEAM_ENULL(!m ? "model" : (!offsets ? "offsets"
                          : (!out ? "output buffer" : "data")));
    if (!m->finalized) return BEAM_ENOTBUILT();
    /* The offsets are checked before any is used: a sequence outside the
     * buffer would be read, not refused. */
    if (offsets[0] < 0 || (uint64_t)offsets[n] > data_len)
        return BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,
                         "%s: offsets run from %lld to %lld, outside the %llu "
                         "bytes of data", __func__, (long long)offsets[0],
                         (long long)offsets[n], (unsigned long long)data_len);
    for (uint64_t i = 0; i < n; ++i)
        if (offsets[i + 1] < offsets[i])
            return BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,
                             "%s: offsets decrease at %llu (%lld then %lld)",
                             __func__, (unsigned long long)i,
                             (long long)offsets[i], (long long)offsets[i + 1]);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        uint8_t buf[BEAM_LENGTH_BUFFER];
        uint32_t len = 0;
        const size_t k = (size_t)(offsets[i + 1] - offsets[i]);
        out[i] = beam_encode_n(m, data + offsets[i], k, buf, &len)
                     ? log_pseq_encoded(m, buf, len) : -INFINITY;
    }
    return BEAM_OK;
}

BeamError beam_model_log_pseq_batch(const BeamModel *m,
                                       const char *const *seqs,
                                       uint32_t n, double *out) {
    if (!m || !seqs || !out)
        return BEAM_ENULL(!m ? "model" : (!seqs ? "sequences" : "output buffer"));
    if (!m->finalized) return BEAM_ENOTBUILT();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        out[i] = beam_model_log_pseq(m, seqs[i]);
    }
    return BEAM_OK;
}

BeamError beam_models_log_pseq_batch(const BeamModel *const *models,
                                     uint32_t n_models,
                                     const char *const *seqs, uint32_t n,
                                     double *out) {
    if ((!models && n_models) || (!seqs && n) || (!out && n_models && n))
        return BEAM_ENULL(!models ? "models"
                          : (!seqs ? "sequences" : "output buffer"));
    for (uint32_t i = 0; i < n_models; ++i) {
        if (!models[i]) return BEAM_ENULL("model");
        if (!models[i]->finalized) return BEAM_ENOTBUILT();
    }
    const int64_t total = (int64_t)n_models * n;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t k = 0; k < total; ++k)
        out[k] = beam_model_log_pseq(models[k / n], seqs[k % n]);
    return BEAM_OK;
}

/* What position `p` adds to a sequence's raw log weight: the term
 * `beam_raw_log_weight` adds, by the same expression, or -inf where it
 * would have stopped. */
static inline double raw_term(const BeamModel *m, const uint8_t *s,
                              uint32_t len, uint32_t p) {
    const uint32_t x = s[p];
    const double f = beam_mix(
        m, BEAM_FWD, p,
        beam_ctx_forward(s, (int32_t)p, m->order, m->n_alphabet), x);
    if (f == -INFINITY) return -INFINITY;
    const uint32_t r = len - 1u - p;
    const double b = beam_mix(
        m, BEAM_BWD, r,
        beam_ctx_backward_finalized(s, (int32_t)p, len, m->order,
                                    m->n_alphabet), x);
    if (b == -INFINITY) return -INFINITY;
    return m->cfg.weight_forward * f + m->cfg.weight_backward * b;
}

/*
 * EVERY SUBSTITUTION WITHOUT SCORING EVERY STRING.
 *
 * A sequence's raw weight is a running sum over its positions, and position
 * `p`'s term reads the residues from `p - order` to `p + order`: the forward
 * expert looks back that far and the backward one ahead. Changing residue
 * `i` therefore changes the terms from `i - order` to `i + order` and no
 * others. So the terms of the sequence as given are computed once, with the
 * running sum before each; a substitution starts from the sum before its
 * window, adds the window's terms afresh and then the rest as they were, in
 * the same order.
 *
 * The same doubles added in the same order as scoring the changed string
 * from its first residue, so the same bits -- at `2 * order + 1` terms
 * looked up per substitution instead of the whole length: 0.84 ms against
 * 27.2 for all 1,805 of a 361-base sequence at order 3.
 */
BeamError beam_model_log_pseq_substitutions(const BeamModel *m,
                                            const char *seq, double *out,
                                            uint32_t *out_len) {
    if (!m || !seq || !out)
        return BEAM_ENULL(!m ? "model" : (!seq ? "sequence" : "output buffer"));
    if (!m->finalized) return BEAM_ENOTBUILT();
    uint8_t buf[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    if (!beam_encode(m, seq, buf, &len))
        return BEAM_FAIL(BEAM_ERR_INVALID_SEQUENCE,
                        "%s: the sequence is empty, longer than max_length "
                        "(%u), or contains a character outside the %u %s "
                        "residues (%s)", __func__, (unsigned)m->max_len,
                        (unsigned)m->n_residues, m->alpha->name,
                        m->alpha->idx_to_char);
    if (out_len) *out_len = len;
    const uint32_t R = m->n_residues, K = m->order;
    if (!isfinite(m->log_pi[len]) || !isfinite(m->log_z[len])) {
        for (size_t k = 0; k < (size_t)len * R; ++k) out[k] = -INFINITY;
        return BEAM_OK;
    }
    /* term[p], and before[p]: the running sum as it stands before p. */
    double term[BEAM_LENGTH_BUFFER], before[BEAM_LENGTH_BUFFER + 1];
    before[0] = 0.0;
    for (uint32_t p = 0; p < len; ++p) {
        term[p] = raw_term(m, buf, len, p);
        before[p + 1] = before[p] + term[p];
    }
    const double shift_pi = m->log_pi[len], shift_z = m->log_z[len];
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t i64 = 0; i64 < (int64_t)len; ++i64) {
        const uint32_t i = (uint32_t)i64;
        const uint32_t lo = i > K ? i - K : 0u;
        const uint32_t hi = i + K < len - 1u ? i + K : len - 1u;
        uint8_t mine[BEAM_LENGTH_BUFFER];
        memcpy(mine, buf, len);
        for (uint32_t a = 0; a < R; ++a) {
            mine[i] = (uint8_t)a;
            double total = before[lo];
            for (uint32_t p = lo; p <= hi; ++p) total += raw_term(m, mine, len, p);
            for (uint32_t p = hi + 1u; p < len; ++p) total += term[p];
            out[(size_t)i * R + a] = total == -INFINITY
                                   ? -INFINITY : total + shift_pi - shift_z;
        }
    }
    return BEAM_OK;
}

BeamError beam_model_explain(const BeamModel *m, const char *seq,
                                double *out_forward, double *out_backward,
                                uint32_t *out_len) {
    if (!m || !seq) return BEAM_ENULL(!m ? "model" : "sequence");
    if (!m->finalized) return BEAM_ENOTBUILT();
    uint8_t buf[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    if (!beam_encode(m, seq, buf, &len))
        return BEAM_FAIL(BEAM_ERR_INVALID_SEQUENCE,
                        "%s: the sequence is empty, longer than max_length "
                        "(%u), or contains a character outside the %u %s "
                        "residues (%s)", __func__, (unsigned)m->max_len,
                        (unsigned)m->n_residues, m->alpha->name,
                        m->alpha->idx_to_char);

    for (uint32_t p = 0; p < len; ++p) {
        const uint32_t x = buf[p];
        if (out_forward) {
            out_forward[p] = beam_mix(
                m, BEAM_FWD, p,
                beam_ctx_forward(buf, (int32_t)p, m->order, m->n_alphabet), x);
        }
        if (out_backward) {
            const uint32_t r = len - 1u - p;
            out_backward[p] = beam_mix(
                m, BEAM_BWD, r,
                beam_ctx_backward_finalized(buf, (int32_t)p, len, m->order,
                                            m->n_alphabet), x);
        }
    }
    if (out_len) *out_len = len;
    return BEAM_OK;
}

/*
 * `beam_model_explain` for many sequences: row `i` of each output holds
 * sequence `i`'s per-position values and NaN past its end. The values are
 * that function's, cell for cell; the rows are independent, so they are
 * filled in parallel.
 */
BeamError beam_model_explain_batch(const BeamModel *m, const char *const *seqs,
                                   uint32_t n, uint32_t width,
                                   double *out_forward, double *out_backward,
                                   uint32_t *out_len) {
    if (!m || (n && (!seqs || !out_forward || !out_backward || !out_len)))
        return BEAM_ENULL(!m ? "model" : "sequences or an output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
    for (int64_t i64 = 0; i64 < (int64_t)n; ++i64) {
        const size_t i = (size_t)i64;
        double *f = out_forward + i * width, *b = out_backward + i * width;
        for (uint32_t p = 0; p < width; ++p) { f[p] = NAN; b[p] = NAN; }
        uint8_t buf[BEAM_LENGTH_BUFFER];
        uint32_t len = 0;
        out_len[i] = 0;
        if (!seqs[i] || !beam_encode(m, seqs[i], buf, &len) || len > width)
            continue;
        out_len[i] = len;
        for (uint32_t p = 0; p < len; ++p) {
            const uint32_t x = buf[p];
            f[p] = beam_mix(m, BEAM_FWD, p,
                            beam_ctx_forward(buf, (int32_t)p, m->order,
                                             m->n_alphabet), x);
            b[p] = beam_mix(m, BEAM_BWD, len - 1u - p,
                            beam_ctx_backward_finalized(buf, (int32_t)p, len,
                                                        m->order, m->n_alphabet), x);
        }
    }
    for (uint32_t i = 0; i < n; ++i)
        if (out_len[i] == 0)
            return BEAM_FAIL(BEAM_ERR_INVALID_SEQUENCE,
                            "%s: sequence %u is empty, longer than max_length "
                            "(%u), or contains a character outside the %u %s "
                            "residues (%s)", __func__, (unsigned)i,
                            (unsigned)m->max_len, (unsigned)m->n_residues,
                            m->alpha->name, m->alpha->idx_to_char);
    return BEAM_OK;
}
