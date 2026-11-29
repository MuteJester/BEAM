/**
 * @file marginals.c
 * @brief Per-length marginals.
 */
#include "beam/internal.h"
#include "beam/math_internal.h"



/* ── Per-length marginals ────────────────────────────────────── */

BeamError beam_model_length_marginals(const BeamModel *m,
                                         double *counting, double *generated,
                                         double *mean_surprisal,
                                         double *var_surprisal) {
    if (!m) return BEAM_ENULL("model");
    if (!m->finalized) return BEAM_ENOTBUILT();
    /* Every sweep below reads the same rows; see `beam_rows_view`. */
    BeamModel rows;
    m = beam_rows_view(m, &rows);

    for (uint32_t L = 0; L < m->n_len_slots; ++L) {
        if (counting)       counting[L] = 0.0;
        if (generated)      generated[L] = 0.0;
        if (mean_surprisal) mean_surprisal[L] = 0.0;
        if (var_surprisal)  var_surprisal[L] = 0.0;
    }
    uint32_t *work = (uint32_t *)malloc((size_t)m->n_len_slots * sizeof(uint32_t));
    if (!work) return BEAM_EALLOC("the per-length work list");
    const uint32_t nw = beam_live_lengths_desc(m, work);
    BeamWorst failed = BEAM_OK;
    /*
     * Every length is a path-count sweep and a jet sweep, each writing its own
     * slot. They run one kind after the other, so a thread's peak is the
     * LARGER of the two rather than their sum. The jet sweep carries a layer
     * of edge weights and the path-count sweep does not, so the jet is the
     * larger on every model, and it is the jet's size that bounds how many
     * lengths run at once.
     *
     * Concurrent lengths divide the budget rather than multiplying it.
     */
    const uint32_t conc = beam_budget_concurrency(
        beam_jet_sweep_bytes(m->n_states, m->n_residues, 3u), nw ? nw : 1u);
    if (nw && conc == 0u) {
        const uint32_t at = work[0];
        const uint64_t need = beam_jet_sweep_bytes(m->n_states, m->n_residues, 3u);
        free(work);
        return beam_budget_refuse("a per-length marginal sweep", at, need);
    }

    if (counting) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(max:failed) \
                num_threads((int)conc)
#endif
        for (int64_t k = 0; k < (int64_t)nw; ++k) {
            const uint32_t L = work[k];
            /* Same thread-local read-back: without it a failed sweep left a
             * zero in the counting column and the call still returned OK. */
            counting[L] = beam_model_path_count(m, L);
            failed = beam_worst_of(failed, beam_last_error());
        }
    }
    if (generated)
        for (uint32_t k = 0; k < nw; ++k)
            generated[work[k]] = exp(m->log_pi[work[k]]);

    if (failed == BEAM_OK && (mean_surprisal || var_surprisal)) {
        /* The jets at tilt 1, which the moments and the tilt summary start
         * from too, remembered on the model: `beam_length_jets`. */
        double *jets = (double *)calloc((size_t)m->n_len_slots * 3u,
                                        sizeof(double));
        double *lz   = (double *)calloc(m->n_len_slots, sizeof(double));
        if (!jets || !lz) {
            free(jets); free(lz); free(work);
            return BEAM_EALLOC("the per-length jets");
        }
        const BeamError swept = beam_length_jets(
            m, 1.0, 2u, work, nw, "a per-length marginal sweep",
            "length_marginals: a per-length sweep failed", jets, lz);
        if (swept != BEAM_OK) {
            free(jets); free(lz); free(work);
            return swept;
        }
        for (uint32_t k = 0; k < nw; ++k) {
            const uint32_t L = work[k];
            const double *mom = jets + (size_t)L * 3u;
            /* u = -(c_L + raw), so the shift is the same for both moments. */
            const double cL = m->log_pi[L] - m->log_z[L];
            const double e1 = -(cL + mom[1]);
            const double e2 = cL * cL + 2.0 * cL * mom[1] + mom[2];
            if (mean_surprisal) mean_surprisal[L] = e1;
            if (var_surprisal) {
                const double v = e2 - e1 * e1;
                var_surprisal[L] = v > 0.0 ? v : 0.0;
            }
        }
        free(jets); free(lz);
    }
    free(work);
    if (failed != BEAM_OK)
        return BEAM_FAIL(beam_worst_error(failed),
                        "length_marginals: a per-length sweep failed");
    return BEAM_OK;
}
