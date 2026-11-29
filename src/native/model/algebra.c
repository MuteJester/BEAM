/**
 * @file algebra.c
 * @brief Model arithmetic: add and subtract.
 */
#include <stdio.h>

#include "beam/internal.h"


BeamError beam_model_subtract(BeamModel *m, const BeamModel *o) {
    {   /* `m` is written, so its counts must be mutable. `o` is only read,
         * and is read as it stands: see `BeamCountWalk`. */
        const BeamError ta = beam_model_thaw_counts(m);
        if (ta != BEAM_OK) return ta;
    }

    if (!m || !o)
        return BEAM_FAIL(BEAM_ERR_NULL_ARG, "subtract: %s must not be NULL",
                        !m ? "model" : "operand");
    /* The live cache is a projection of the finalized tables; anything
     * that changes the counts or rebuilds the tables makes it a record of
     * a model that no longer exists. Dropped BEFORE the change, so a
     * failure part-way through cannot leave a stale one behind. */
    beam_live_cache_drop(m);
    if (m->compacted || o->compacted)
        return BEAM_FAIL(BEAM_ERR_NOT_BUILT,
                        "subtract: the %s model is compacted, so its counts "
                        "are gone", m->compacted ? "target" : "operand");
    /* The alphabet belongs in the shape, not beside it: two models can agree
     * on order, length and depth and still have tables of different widths,
     * and the loops below would then read the operand off the end. */
    if (m->cfg.alphabet != o->cfg.alphabet
        || m->order != o->order || m->max_len != o->max_len)
        return BEAM_FAIL(BEAM_ERR_VARIANT_MISMATCH,
                        "subtract: shape mismatch, target is %s "
                        "order=%u max_length=%u and the operand "
                        "is %s order=%u max_length=%u",
                        m->alpha->name,
                        (unsigned)m->order, (unsigned)m->max_len,
                        o->alpha->name,
                        (unsigned)o->order, (unsigned)o->max_len);

    /*
     * Refuse a subtraction that would leave nothing behind, BEFORE touching a
     * single cell.
     *
     * The counts are the only copy there is: once they are decremented there
     * is nothing to roll back to, and the caller is left holding a model whose
     * `finalize` can only fail. Checking the length histogram first is cheap
     * (max_length + 1 cells) and turns an unrecoverable state into an error
     * code the caller can act on.
     */
    {
        double remaining = 0.0;
        for (uint32_t L = 0; L < m->n_len_slots; ++L) {
            const double v = m->cnt_length[L] - o->cnt_length[L];
            if (v > 0.0) remaining += v;
        }
        if (!(remaining > 0.0) || m->n_observed <= o->n_observed)
            return BEAM_FAIL(BEAM_ERR_EMPTY_INPUT,
                            "subtract: the operand accounts for every "
                            "sequence in the target (%llu of %llu observed), "
                            "so the subtraction would empty the model; build a "
                            "fresh model instead",
                            (unsigned long long)o->n_observed,
                            (unsigned long long)m->n_observed);
    }

    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        /* The rows both models hold, in ascending order: walked from the
         * operand's side, which is the same set met in the same order. */
        BeamCountWalk walk;
        beam_count_walk_begin(&walk, o, (BeamDir)d);
        uint32_t row = 0;
        const double *src;
        while ((src = beam_count_walk_next(&walk, &row)) != NULL) {
            double *dst = beam_cnt_row_mut(m, d, row, false);
            if (!dst) continue;
            bool any = false;
            for (uint32_t x = 0; x < m->n_residues; ++x) {
                const double v = dst[x] - src[x];
                dst[x] = v > 0.0 ? v : 0.0;
                if (dst[x] > 0.0) any = true;
            }
            if (!any) (void)beam_count_erase(m, d, row);
        }
    }
    for (uint32_t L = 0; L < m->n_len_slots; ++L) {
        const double v = m->cnt_length[L] - o->cnt_length[L];
        m->cnt_length[L] = v > 0.0 ? v : 0.0;
    }
    /* The sequence counters are part of the count state, so they have to move
     * with it: `add` adjusts all three, and an inverse that adjusted only one
     * would leave every leave-one-cohort-out workflow reporting a corpus size
     * that never shrinks. Floored at zero because the cells are. */
    m->total_weight = m->total_weight > o->total_weight
                    ? m->total_weight - o->total_weight : 0.0;
    m->n_observed   = m->n_observed > o->n_observed
                    ? m->n_observed - o->n_observed : 0u;
    m->n_skipped    = m->n_skipped > o->n_skipped
                    ? m->n_skipped - o->n_skipped : 0u;
    m->observe_nanos = m->observe_nanos > o->observe_nanos
                    ? m->observe_nanos - o->observe_nanos : 0;
    m->finalized = false;
    return BEAM_OK;
}

BeamError beam_model_add(BeamModel *m, const BeamModel *o) {
    {   /* `m` is written, so its counts must be mutable. `o` is only read,
         * and is read as it stands: see `BeamCountWalk`. */
        const BeamError ta = beam_model_thaw_counts(m);
        if (ta != BEAM_OK) return ta;
    }

    if (!m || !o) return BEAM_ENULL(!m ? "model" : "operand");
    /* The live cache is a projection of the finalized tables; anything
     * that changes the counts or rebuilds the tables makes it a record of
     * a model that no longer exists. Dropped BEFORE the change, so a
     * failure part-way through cannot leave a stale one behind. */
    beam_live_cache_drop(m);
    if (m->compacted || o->compacted)
        return BEAM_ECOMPACTED("its counts are gone");
    if (m->cfg.alphabet != o->cfg.alphabet
        || m->order != o->order || m->max_len != o->max_len)
        return BEAM_FAIL(BEAM_ERR_VARIANT_MISMATCH,
                        "add: shape mismatch, target is %s order=%u "
                        "max_length=%u and the operand is "
                        "%s order=%u max_length=%u",
                        m->alpha->name,
                        (unsigned)m->order, (unsigned)m->max_len,
                        o->alpha->name,
                        (unsigned)o->order, (unsigned)o->max_len);
    /* A model that lists its lengths has no place for another; refused
     * before anything is added. */
    if (m->lengths_mode == BEAM_LENGTHS_LISTED)
        for (uint32_t L = 1; L < o->n_len_slots; ++L)
            if (o->cnt_length[L] > 0.0 && !beam_model_lists_length(m, L))
                return BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,
                                "add: the operand holds sequences of length "
                                "%u, which is not one of the lengths this "
                                "model lists", (unsigned)L);

    if (!m->cfg.sparse && !o->cfg.sparse) {
        /* The dense traversal, kept exactly. */
        #define ADD(dst, src, count)                                    \
            do { size_t _n = (count);                                   \
                 for (size_t _i = 0; _i < _n; ++_i)                     \
                     (dst)[_i] += (src)[_i];                             \
            } while (0)
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            ADD(m->cnt[d], o->cnt[d], beam_n_table(m));
        }
        #undef ADD
    } else {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            BeamCountWalk walk;
            beam_count_walk_begin(&walk, o, (BeamDir)d);
            uint32_t row = 0;
            const double *src;
            while ((src = beam_count_walk_next(&walk, &row)) != NULL) {
                bool any = false;
                for (uint32_t x = 0; x < m->n_residues; ++x)
                    if (src[x] != 0.0) { any = true; break; }
                if (!any) continue;
                double *dst = beam_cnt_row_mut(m, d, row, true);
                if (!dst) {
                    m->finalized = false;
                    return BEAM_EALLOC("a sparse count row during add");
                }
                for (uint32_t x = 0; x < m->n_residues; ++x)
                    dst[x] += src[x];
            }
        }
    }
    for (uint32_t L = 0; L < m->n_len_slots; ++L)
        m->cnt_length[L] += o->cnt_length[L];
    m->total_weight += o->total_weight;
    m->n_observed   += o->n_observed;
    m->n_skipped    += o->n_skipped;
    /*
     * And the time those observations cost, for the same reason the counters
     * move: `add` is the other way sequences enter a model, so a build time
     * that ignored it would report zero for a model assembled from shards and
     * would stop rising exactly when `n_observed` rose. `Builder.snapshot`
     * goes through here, and used to report a build time of 0.0 for a corpus
     * it had genuinely spent seconds counting.
     *
     * `created_unix` deliberately does NOT move. Absorbing another model's
     * counts is not a re-creation of this one.
     */
    m->observe_nanos += o->observe_nanos;
    m->finalized = false;
    return BEAM_OK;
}

/**
 * Whether `m` holds nothing at all: no sequence was ever observed into it and
 * nothing was ever added or blended in. The length histogram answers for the
 * count tables, because everything that puts a count in a table -- an
 * observation, an add, a posterior -- puts its length in the histogram too.
 */
static bool model_is_blank(const BeamModel *m) {
    if (m->n_observed != 0u || m->n_skipped != 0u || m->total_weight != 0.0)
        return false;
    for (uint32_t L = 0; L < m->n_len_slots; ++L)
        if (m->cnt_length[L] != 0.0) return false;
    return true;
}

BeamError beam_model_add_finalized(BeamModel *m, const BeamModel *o) {
    /*
     * Decided BEFORE the add, while `m` can still be seen to be empty.
     *
     * The strengths `o` holds are the estimates for `o`'s counts only if `o`
     * is finalized and estimated them itself, and they are the estimates for
     * `m` only if `m` is about to hold those counts and nothing else, in a
     * model of the same shape that would itself have estimated. Each of the
     * two kinds of strength -- the levels', the length prior's -- is carried
     * on its own flag pair, since either may be given while the other is
     * estimated.
     */
    const bool copy = m && o && m != o && o->finalized && !o->compacted
        && !m->compacted && model_is_blank(m)
        && m->cfg.alphabet == o->cfg.alphabet && m->order == o->order
        && m->max_len == o->max_len;
    const bool carry_levels = copy && m->cfg.alpha_auto && o->cfg.alpha_auto;
    const bool carry_length = copy && m->cfg.alpha_length_auto
                           && o->cfg.alpha_length_auto;

    const BeamError e = beam_model_add(m, o);
    if (e != BEAM_OK) return e;
    if (!carry_levels && !carry_length) return beam_model_finalize(m);

    /* As a load does it (io/model_file.c): finalize under the strengths, and
     * put the flags back so that a later change to the counts is estimated
     * as it would have been. */
    const bool auto_levels = m->cfg.alpha_auto;
    const bool auto_length = m->cfg.alpha_length_auto;
    if (carry_levels) {
        for (uint32_t k = 0; k <= BEAM_MAX_ORDER; ++k)
            m->cfg.alpha[k] = o->cfg.alpha[k];
        m->cfg.alpha_auto = false;
    }
    if (carry_length) {
        m->cfg.alpha_length = o->cfg.alpha_length;
        m->cfg.alpha_length_auto = false;
    }
    const BeamError fe = beam_model_finalize(m);
    m->cfg.alpha_auto = auto_levels;
    m->cfg.alpha_length_auto = auto_length;
    return fe;
}

/* ── A lower order from the same counts ──────────────────────── */

uint32_t beam_model_effective_order(const BeamModel *m) {
    if (!m) return 0u;
    return beam_top_is_parent(m) ? (uint32_t)m->order - 1u : (uint32_t)m->order;
}

/*
 * A count row is (depth, context), the context packed most-distant-first, so
 * the context an order-k model would have counted the same residue under is
 * the low k digits: `c % radix^k`. Coarsening is that sum, row by row, and
 * nothing else of the model is consulted -- the result is the model built at
 * order k from the sequences these counts came from.
 */
BeamError beam_model_coarsen(const BeamModel *m, uint32_t order,
                             BeamModel **out) {
    if (!m || !out) return BEAM_ENULL(!m ? "model" : "output");
    *out = NULL;
    if (m->compacted) return BEAM_ECOMPACTED("its counts are gone");
    const uint32_t have = beam_model_effective_order(m);
    const uint32_t lowest = m->alpha->min_order == 1u ? 0u : m->alpha->min_order;
    if (order > have || order < lowest)
        return BEAM_ERANGE("coarsen: order=%u, and this %s model of order %u "
                           "coarsens to an order in %u..%u", (unsigned)order,
                           m->alpha->name, (unsigned)have, (unsigned)lowest,
                           (unsigned)have);
    BeamModelConfig cfg = m->cfg;
    const uint32_t k = order ? order : 1u;       /* the order the tables keep */
    cfg.order = (uint8_t)k;
    /* The strengths of the levels kept carry over, given or to be fitted
     * again; order 0 is order 1 with its top level pinned to its parent. */
    for (uint32_t j = k + 1u; j <= BEAM_MAX_ORDER; ++j)
        cfg.alpha[j] = BEAM_DEFAULT_ALPHA;
    if (order == 0u) cfg.alpha[1] = INFINITY;
    BeamModel *lo = beam_model_new(&cfg);
    if (!lo) return beam_last_error();
    lo->lengths_mode = m->lengths_mode;
    memcpy(lo->lengths_listed, m->lengths_listed, sizeof lo->lengths_listed);

    const uint32_t R = m->n_residues;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        BeamCountWalk walk;
        beam_count_walk_begin(&walk, m, (BeamDir)d);
        uint32_t row = 0;
        const double *src;
        while ((src = beam_count_walk_next(&walk, &row)) != NULL) {
            bool any = false;
            for (uint32_t x = 0; x < R; ++x)
                if (src[x] != 0.0) { any = true; break; }
            if (!any) continue;
            const uint32_t depth = row / m->n_ctx, c = row % m->n_ctx;
            double *dst = beam_cnt_row_mut(lo, (BeamDir)d,
                                           beam_row(lo, depth, c % lo->n_ctx),
                                           true);
            if (!dst) {
                beam_model_destroy(lo);
                return BEAM_EALLOC("a count row of the coarsened model");
            }
            for (uint32_t x = 0; x < R; ++x) dst[x] += src[x];
        }
    }
    for (uint32_t L = 0; L < m->n_len_slots; ++L)
        lo->cnt_length[L] = m->cnt_length[L];
    lo->total_weight  = m->total_weight;
    lo->n_observed    = m->n_observed;
    lo->n_skipped     = m->n_skipped;
    lo->observe_nanos = m->observe_nanos;
    const BeamError e = beam_model_finalize(lo);
    if (e != BEAM_OK) { beam_model_destroy(lo); return e; }
    *out = lo;
    return BEAM_OK;
}
