/**
 * @file introspection.c
 * @brief Configuration, dimensions, memory and per-length getters.
 */
#include <stdio.h>

#include "beam/internal.h"


/* ── Introspection ───────────────────────────────────────────── */

const BeamModelConfig *beam_model_config(const BeamModel *m) {
    return m ? &m->cfg : NULL;
}
double   beam_model_total_weight(const BeamModel *m) {
    return m ? m->total_weight : 0.0;
}
uint64_t beam_model_n_observed(const BeamModel *m) {
    return m ? m->n_observed : 0;
}
uint64_t beam_model_n_skipped(const BeamModel *m) {
    return m ? m->n_skipped : 0;
}
BeamAlphabet beam_model_alphabet(const BeamModel *m) {
    /* Amino acid for a NULL model, matching every other getter here, which
     * reports the zero of its type rather than refusing. */
    return m ? m->cfg.alphabet : BEAM_ALPHABET_AA;
}
uint32_t beam_model_n_residues(const BeamModel *m) {
    return m ? m->n_residues : 0;
}
uint32_t beam_model_radix(const BeamModel *m) {
    return m ? m->n_alphabet : 0;
}
uint32_t beam_model_n_states(const BeamModel *m) {
    return m ? m->n_states : 0;
}
uint64_t beam_model_n_cells(const BeamModel *m) {
    if (!m) return 0;
    return (uint64_t)BEAM_DIRS
         * beam_n_table(m);
}
uint64_t beam_model_n_nonzero_cells(const BeamModel *m) {
    if (!m || m->compacted) return 0;
    uint64_t n = 0;
    if (m->cfg.sparse) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            {
                /* Frozen counts already know this: a cell is stored only
                 * when it is present, so the answer is the set bits of the
                 * masks. Counting them beats thawing 95 MB to look. */
                if (m->counts_frozen) {
                    const BeamFrozenCounts *f =
                        beam_model_frozen_table(m, d);
                    for (uint32_t r = 0; r < f->n_rows; ++r)
                        n += (uint64_t)__builtin_popcount(
                            f->mask_width[r]
                            & ((1u << BEAM_FROZEN_MASK_BITS) - 1u));
                    continue;
                }
                const BeamSparseRows *t = &m->sp_cnt[d];
                /*
                 * Through the accessor rather than over `values[p]` directly.
                 * This walked the payload as doubles, which is right for a
                 * mutable count table and wrong for a packed one -- where
                 * those doubles are dictionary indices -- and this function is
                 * public, so the wrong number would reach Python looking
                 * exactly like a right one. Nothing packs a count table today.
                 * The refusal is what makes that a fact the code checks rather
                 * than one a reader has to know.
                 */
                uint64_t here = 0;
                if (!beam_sparse_count_positive_cells(t, &here)) {
                    beam_set_error(BEAM_ERR_INVALID_ARG,
                                   "this model's count tables are in a form "
                                   "the non-zero cell count cannot read "
                                   "exactly, so no number is returned rather "
                                   "than a wrong one");
                    return 0;
                }
                n += here;
            }
        }
        return n;
    }
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        size_t c;
        c = beam_n_table(m);
        for (size_t i = 0; i < c; ++i) if (m->cnt[d][i] > 0.0) n++;
    }
    return n;
}

double beam_model_log_length_prior(const BeamModel *m, uint32_t length) {
    /*
     * -inf is a real answer here -- it is what a length the model does not
     * generate is worth -- so the three ERROR conditions must be separated
     * from it by the error context rather than by the return value.
     */
    if (!m) return (void)BEAM_ENULL("model"), -INFINITY;
    if (!m->finalized) return (void)BEAM_ENOTBUILT(), -INFINITY;
    if (length >= m->n_len_slots)
        return (void)BEAM_ERANGE("%s: length %u is outside 0..%u",
                                 __func__, (unsigned)length,
                                 (unsigned)m->n_len_slots - 1u), -INFINITY;
    beam_clear_error();
    return m->log_pi[length];
}
double beam_model_log_partition(const BeamModel *m, uint32_t length) {
    /* Same split as `beam_model_log_length_prior` above. */
    if (!m) return (void)BEAM_ENULL("model"), -INFINITY;
    if (!m->finalized) return (void)BEAM_ENOTBUILT(), -INFINITY;
    if (length >= m->n_len_slots)
        return (void)BEAM_ERANGE("%s: length %u is outside 0..%u",
                                 __func__, (unsigned)length,
                                 (unsigned)m->n_len_slots - 1u), -INFINITY;
    beam_clear_error();
    return m->log_z[length];
}

/*
 * `log Z(L)` split across the positions it is a product over.
 *
 * WHY THIS EXISTS. `log P(s) = log W(s) + log pi(L) - log Z(L)`, and the last
 * two terms are constants of the ROW: they belong to the sequence's length,
 * not to any position in it. Anything that reads a per-position cell -- a
 * K x L matrix over a panel of per-donor models, say -- therefore has to put
 * `-log Z(L)` somewhere, and splitting it evenly across L is arithmetically
 * valid and analytically arbitrary. Any weights summing to one give the same
 * row total and a different matrix.
 *
 * There is nothing arbitrary about it. `Z(L)` is a forward sum over the
 * trellis and a forward sum factorises by layer: writing `M_i` for the mass
 * once residue i has been emitted, `Z(L) = prod_i (M_i / M_{i-1})` with
 * `M_{-1} = 1`. This returns `log M_i`, so the caller differences it and the
 * per-position share of `-log Z(L)` is the trellis's own, not a choice.
 *
 * The split TELESCOPES, which is the property worth having: the last entry is
 * `log Z(L)` itself and the differences sum to it by construction rather than
 * to within a tolerance.
 *
 * `out` receives `length` entries. The sink -- the backward scores of the
 * final `min(order, length)` residues, which never get a full right-hand
 * context during the walk -- is attributed to the LAST layer, the convention
 * `beam_model_explain` already uses for `by_depth[-1]`.
 *
 * COST is one forward sweep per call, where `beam_model_log_partition` reads
 * a value cached at finalize. The per-layer masses are not cached: they are
 * `length` doubles per length and only this construction wants them.
 */
BeamError beam_model_log_partition_by_layer(BeamModel *m, uint32_t length,
                                            double *out) {
    if (!m) return BEAM_ENULL("model");
    if (!out) return BEAM_ENULL("out");
    if (!m->finalized) return BEAM_ENOTBUILT();
    if (length == 0u || length >= m->n_len_slots)
        return BEAM_ERANGE("%s: length %u is outside 1..%u", __func__,
                           (unsigned)length, (unsigned)m->n_len_slots - 1u);
    /*
     * Through a view, because this is a read and the model may have other
     * readers. The view starts from the homes the cache keeps, as every
     * other whole-model reader does: this is called once per scored sequence
     * by anything that splits a score across positions, and resolving every
     * row's home again per call, to be thrown away, was most of what a call
     * cost.
     *
     * The linear copy of the stored rows is made for this one sweep only
     * when it is smaller than the sweep (`beam_row_lin_repays`). On a large
     * model it is not: 852 MB of exponentials for the foundation, of which a
     * sweep of one length reads half. Without it the sweep exponentiates
     * what it reads, from the same `beam_lin_cell`, to the same masses.
     */
    BeamModel rows;
    const BeamModel *held = beam_rows_view(m, &rows);
    BeamModel view = *held;
    const uint64_t beside = beam_logz_sweep_bytes(m->n_states, m->n_residues,
                                                  m->state_shift);
    if (beam_row_lin_repays(&view, length)) {
        /* Homes too, when the cache had no room for them: as before. */
        (void)beam_row_scratch_install(&view, beside);
    } else if (!view.row_home[BEAM_FWD]) {
        const uint64_t budget = beam_model_memory_budget();
        const uint64_t home = beam_row_home_bytes(&view);
        if (home && beside < budget && home <= budget - beside)
            (void)beam_row_home_install(&view);
    }
    double z = 0.0;
    const BeamError e = beam_compute_log_z(&view, length, &z, out);
    beam_row_scratch_drop(&view);
    return e;
}

/*
 * Occupied rows and cells per (direction, depth).
 *
 * This is what "how much of the dictionary did we discover" is built from.
 * A sequence of length L reads forward depths 0..L-1 and backward depths
 * 0..L-1, so the rows available to it are exactly those below L, and the
 * rows that COULD exist are `L * n_ctx` per direction. Bucketing occupancy
 * by depth here lets a caller answer that for every length from one sweep.
 *
 * Counted through `beam_lp_row` rather than by walking the payload, for the
 * same reason `n_nonzero_cells` does: a packed table's payload holds
 * dictionary indices, not values, and reading it as doubles gives a number
 * that looks right. The accessor is the only thing that knows which form the
 * table is in.
 *
 * The C-anchored table is packed nearest-first, which relabels the CONTEXT
 * within a row index and leaves the depth part alone. Counting per depth is
 * therefore unaffected by the packing, which is why this does not need the
 * reversal helpers.
 */
BeamError beam_model_depth_occupancy(const BeamModel *m,
                                     uint64_t *rows, uint64_t *cells) {
    if (!m || !rows || !cells)
        return BEAM_ENULL(!m ? "model" : (!rows ? "rows" : "cells"));
    if (!m->finalized) return BEAM_ENOTBUILT();
    const uint32_t W = m->max_len, R = m->n_residues, nc = m->n_ctx;
    for (uint32_t i = 0; i < (uint32_t)BEAM_DIRS * W; ++i) rows[i] = cells[i] = 0;

    /*
     * The COUNTS are what this question is about.
     *
     * It reads "how much of what this length admits did the corpus reach",
     * and that is a fact about observations. This used to read the finalized
     * tables and call a cell reached when its log probability was not -inf,
     * which is a different question with the same answer in the closed world
     * and a useless one in the open world: the Laplace add-one leaves every
     * cell finite, so a model built from two sequences reported that it had
     * discovered 100% of the dictionary, and the same report carried
     * `n_nonzero_cells = 30` beside `cells_observed = 176400`.
     *
     * A compacted model has no counts, and under the hierarchical prior
     * every finalized cell is positive, so the tables cannot say which cells
     * the corpus reached. There is no answer to give, and this says so rather
     * than returning a saturated one.
     */
    if (m->compacted)
        return BEAM_ECOMPACTED(
            "every finalized cell is positive under the hierarchical prior, "
            "so which cells the corpus actually reached is known only to the "
            "counts, and compact() released them");

    const uint32_t n_rows = beam_count_n_rows(m);
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        /*
         * Frozen counts already carry the answer: a cell is stored only when
         * it is present, so the residue mask IS the set of reached cells and
         * the row id gives the depth. Thawing to look would cost 95 MB, and
         * `beam_model_n_nonzero_cells` declines it for the same reason.
         */
        if (m->counts_frozen) {
            const BeamFrozenCounts *f = beam_model_frozen_table(m, d);
            /* Walked, not indexed: `beam_frozen_row_id` finds row k of a
             * bitmap by counting set bits from the first word, so asking it
             * for every k in turn is quadratic in the table -- 96 seconds on
             * a model with 2.4 million rows a direction, for a loop the
             * cursor does in one pass. */
            BeamFrozenCursor cur;
            beam_frozen_cursor_init(&cur, f);
            uint32_t row = 0;
            for (uint32_t k = 0; beam_frozen_cursor_next(&cur, &row, NULL); ++k) {
                const uint32_t depth = row / nc;
                if (depth >= W) continue;
                const uint32_t live = (uint32_t)__builtin_popcount(
                    f->mask_width[k] & ((1u << BEAM_FROZEN_MASK_BITS) - 1u));
                if (live) { rows[d * W + depth]++; cells[d * W + depth] += live; }
            }
            continue;
        }
        for (uint32_t row = 0; row < n_rows; ++row) {
            const double *cr = beam_cnt_row(m, d, row);
            if (!cr) continue;                    /* absent sparse row */
            uint32_t live = 0;
            for (uint32_t x = 0; x < R; ++x) if (cr[x] > 0.0) live++;
            if (!live) continue;
            const uint32_t depth = row / nc;
            rows[d * W + depth]++;
            cells[d * W + depth] += live;
        }
    }
    return BEAM_OK;
}

/*
 * When the model was first built, and what observing and finalizing cost.
 *
 * One call for three because they are always wanted together, and because a
 * caller assembling them from three accessors could assemble them from three
 * different models without noticing.
 */
BeamError beam_model_provenance(const BeamModel *m, int64_t *created_unix,
                                int64_t *observe_nanos,
                                int64_t *finalize_nanos) {
    if (!m) return BEAM_ENULL("model");
    if (created_unix)   *created_unix   = m->created_unix;
    if (observe_nanos)  *observe_nanos  = m->observe_nanos;
    if (finalize_nanos) *finalize_nanos = m->finalize_nanos;
    return BEAM_OK;
}
