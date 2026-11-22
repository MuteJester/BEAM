/**
 * @file row_home.c
 * @brief Every top row of the sparse tables, resolved once.
 *
 * Under the hierarchical prior a top row nothing was observed at IS its
 * nearest observed ancestor, and `beam_lp_row` finds that ancestor by walking
 * down the levels on every read. That is the right price for a single lookup.
 * It is the wrong one for a driver that sweeps every state of every layer of
 * every length, because the answer depends only on (direction, depth,
 * context) and such a driver asks for each of them once per length.
 *
 * So the walk is done here once per row, and what it found is kept as a
 * 32-bit entry: the level of the table the row lives in and its payload slot
 * there. A read through the entry is one load and `beam_sparse_log_slot`,
 * which is what the walk ends in, so the row handed back is the same row --
 * the same pointers, not merely equal numbers.
 *
 * Four bytes per top row per direction: 37 MB on a nucleotide model at order
 * 6 and length 100, against a sweep that needs 1.9 MB per length and ran
 * 3.05x slower without it.
 */
#include "beam/internal.h"

uint64_t beam_row_home_bytes(const BeamModel *m) {
    if (!m || !m->cfg.sparse) return 0u;
    return (uint64_t)BEAM_DIRS * m->max_len * m->n_ctx * sizeof(uint32_t);
}

/* One row's home: `beam_lp_row` and `beam_lp_ancestor`, keeping the slot. */
static inline uint32_t row_home_of(const BeamModel *m, uint32_t dir,
                                   uint32_t depth, uint32_t ctx,
                                   bool *too_large) {
    uint32_t level = m->order, slot = 0u;
    bool found = beam_sparse_row_slot(&m->sp_lp[dir], beam_row(m, depth, ctx),
                                      &slot);
    uint32_t c = ctx;
    while (!found && level-- > 0u) {
        c = (dir == BEAM_BWD) ? c / m->n_alphabet : c % m->lo_ctx[level];
        found = beam_sparse_row_slot(&m->sp_lo[dir][level],
                                     depth * m->lo_ctx[level] + c, &slot);
    }
    if (!found) return BEAM_HOME_UNIFORM << BEAM_HOME_LEVEL_SHIFT;
    if (slot > BEAM_HOME_SLOT_MAX) *too_large = true;
    return (level << BEAM_HOME_LEVEL_SHIFT) | (slot & BEAM_HOME_SLOT_MAX);
}

bool beam_row_home_install(BeamModel *m) {
    if (!m || !m->cfg.sparse || !m->finalized) return false;
    if (m->row_home[BEAM_FWD] || m->row_home[BEAM_BWD]) return true;

    const uint32_t nc = m->n_ctx;
    const size_t n_rows = (size_t)m->max_len * nc;
    uint32_t *home[BEAM_DIRS] = { NULL };
    bool ok = true;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        home[d] = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
        ok = ok && home[d] != NULL;
    }
    for (uint32_t d = 0; d < BEAM_DIRS && ok; ++d) {
        int too_large = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(|:too_large) \
                num_threads(beam_threads())
#endif
        for (int64_t depth = 0; depth < (int64_t)m->max_len; ++depth) {
            bool big = false;
            uint32_t *out = home[d] + (size_t)depth * nc;
            for (uint32_t c = 0; c < nc; ++c)
                out[c] = row_home_of(m, d, (uint32_t)depth, c, &big);
            if (big) too_large |= 1;
        }
        if (too_large) ok = false;
    }
    if (!ok) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) free(home[d]);
        return false;
    }
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) m->row_home[d] = home[d];
    return true;
}

void beam_row_home_drop(BeamModel *m) {
    if (!m) return;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        free((void *)m->row_home[d]);
        m->row_home[d] = NULL;
    }
}
