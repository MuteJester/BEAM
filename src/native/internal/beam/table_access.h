/**
 * @file table_access.h
 * @brief Dense and sparse row access.
 *
 * Internal to src/native/. Not a public header and not installed.
 * Included through beam/internal.h, which is the umbrella every
 * translation unit still uses; include this directly only once the
 * owning file has been narrowed to it.
 */
#ifndef BEAM_INTERNAL_TABLE_ACCESS_H
#define BEAM_INTERNAL_TABLE_ACCESS_H

#include "beam/model.h"
#include "beam/model_state.h"
#include "beam/sparse_rows.h"
#include "beam/indexing.h"

/* ── Dense/sparse row access ────────────────────────────────── */

/*
 * A row is `(depth, context)` and its sparse partition IS its depth. There is
 * no clamp and no second stride, so this is arithmetic rather than a case
 * analysis: the whole point of one table per direction is that there is one
 * answer to "which partition does this row live in".
 */
static inline uint32_t beam_part_for_row(const BeamModel *m, uint32_t row) {
    return row / m->n_ctx;
}

static inline uint32_t beam_count_n_rows(const BeamModel *m) {
    return m->max_len * m->n_ctx;
}

static inline const double *beam_cnt_row(const BeamModel *m, uint32_t dir,
                                         uint32_t row) {
    return m->cfg.sparse
        ? beam_sparse_row(&m->sp_cnt[dir], row, beam_part_for_row(m, row))
        : m->cnt[dir] + (size_t)row * m->n_residues;
}

static inline double *beam_cnt_row_mut(BeamModel *m, uint32_t dir,
                                       uint32_t row, bool create) {
    return m->cfg.sparse
        ? beam_sparse_row_mut(&m->sp_cnt[dir], row,
                              beam_part_for_row(m, row), create)
        : m->cnt[dir] + (size_t)row * m->n_residues;
}

static inline bool beam_count_erase(BeamModel *m, uint32_t dir,
                                    uint32_t row) {
    if (!m->cfg.sparse) return false;
    return beam_sparse_erase(&m->sp_cnt[dir], row, beam_part_for_row(m, row));
}

/*
 * The row an unobserved top row IS under the hierarchical prior: its nearest
 * observed ancestor, dropping the most distant residue one level at a time,
 * and the uniform row below level 0.
 *
 * The forward table is packed most-distant-first, so a level-k context is the
 * top context's low k digits; the backward table is packed nearest-first, so
 * each level up drops the LAST digit. Kept out of line: it runs only on a
 * miss, and inlining it into every kernel that reads a row would double their
 * size for the path that stored rows never take.
 */
static BeamLogRow beam_lp_ancestor(const BeamModel *m, uint32_t dir,
                                   uint32_t depth, uint32_t ctx)
    __attribute__((unused, noinline));
static BeamLogRow beam_lp_ancestor(const BeamModel *m, uint32_t dir,
                                   uint32_t depth, uint32_t ctx) {
    uint32_t c = ctx;
    for (uint32_t k = m->order; k-- > 0; ) {
        c = (dir == BEAM_BWD) ? c / m->n_alphabet : c % m->lo_ctx[k];
        const BeamLogRow r = beam_sparse_log_row(&m->sp_lo[dir][k],
                                                 depth * m->lo_ctx[k] + c);
        if (r.present) return r;
    }
    BeamLogRow u = { .dense = m->base_row, .step = 1u, .present = true };
    return u;
}

/*
 * A `row_home` entry: which table the row lives in, and its payload slot
 * there. Level `order` is the top table, a lower level k is `sp_lo[dir][k]`,
 * and BEAM_HOME_UNIFORM is the uniform row, which has no slot.
 */
#define BEAM_HOME_LEVEL_SHIFT 28u
#define BEAM_HOME_SLOT_MAX    0x0FFFFFFFu
#define BEAM_HOME_UNIFORM     15u
_Static_assert(BEAM_MAX_ORDER < BEAM_HOME_UNIFORM,
               "a prior level must fit the home entry's level field");

/* The level a home entry names. Every reader of an entry takes it from
 * here, so that an entry naming a table the model does not have is caught
 * where it is read rather than as an index past the model. */
BEAM_INLINE uint32_t beam_home_level(const BeamModel *m, uint32_t home) {
    const uint32_t level = home >> BEAM_HOME_LEVEL_SHIFT;
    BEAM_INVARIANT(level == BEAM_HOME_UNIFORM || level <= m->order,
                   "a row's home names a level of this model's hierarchy, "
                   "or the uniform row");
    return level;
}

/* The row a home entry names. The same bytes the walk would hand back. */
BEAM_INLINE BeamLogRow beam_lp_row_at_home(const BeamModel *m, uint32_t dir,
                                           uint32_t home) {
    const uint32_t level = beam_home_level(m, home);
    if (level == BEAM_HOME_UNIFORM) {
        BeamLogRow u = { .dense = m->base_row, .step = 1u, .present = true };
        return u;
    }
    return beam_sparse_log_slot(level == m->order ? &m->sp_lp[dir]
                                                  : &m->sp_lo[dir][level],
                                home & BEAM_HOME_SLOT_MAX);
}

/*
 * One row of the finalized log table. Always `present`: under the
 * hierarchical prior every row is a distribution, a stored one or the
 * ancestor it resolves to. The flag survives because the kernels still test
 * it, and a row that could not be resolved at all would be a bug they should
 * keep reading as dead rather than as a distribution.
 *
 * BEAM_INLINE, not plain `static inline`. At -O2 GCC declined to inline the
 * three-expert ancestors of this function and emitted real calls, measured at
 * 3.75% of cycles inside the edge-weight kernel. There is one row accessor
 * now rather than three, but the reason is unchanged: it is three loads and a
 * branch, and the kernel reaches it tens of millions of times per analytic,
 * so a call would dominate the body.
 */
BEAM_INLINE BeamLogRow beam_lp_row(const BeamModel *m, uint32_t dir,
                                   uint32_t depth, uint32_t ctx) {
    const uint32_t row = beam_row(m, depth, ctx);
    if (m->cfg.sparse) {
        /* Resolved once by the driver that installed it; see row_home.c. */
        if (m->row_home[dir])
            return beam_lp_row_at_home(m, dir, m->row_home[dir][row]);
        const BeamLogRow r = beam_sparse_log_row(&m->sp_lp[dir], row);
        if (__builtin_expect(r.present, 1)) return r;
        return beam_lp_ancestor(m, dir, depth, ctx);
    }
    BeamLogRow r = { .dense = m->lp[dir] + (size_t)row * m->n_residues,
                     .step = 1u, .present = true };
    return r;
}

/* ── Linear weights ──────────────────────────────────────────── */

_Static_assert(BEAM_HOME_UNIFORM < 16u,
               "row_lin is indexed by a home entry's level field");

/**
 * The linear weight of one log cell under one expert: `exp(weight * v)`, and
 * exactly 0 for a dead cell.
 *
 * THE DEFINITION, in one place. A sweep in the linear domain multiplies two
 * of these per edge, and whether it reads them from the installed copy, from
 * a block built for several lengths, or computes them where it stands, it
 * must get the same double -- or the answer would depend on the memory
 * budget and the thread count, which choose between those. Every path calls
 * this.
 *
 * The dead cell is tested, not left to `exp(-inf)`: with a weight of zero
 * the product `0 * -inf` is NaN, which is the hazard the log kernels guard
 * against in the same way.
 */
BEAM_INLINE double beam_lin_cell(double weight, double v) {
    return v == -INFINITY ? 0.0 : exp(weight * v);
}

/** A direction's expert weight. */
BEAM_INLINE double beam_dir_weight(const BeamModel *m, uint32_t dir) {
    return dir == BEAM_FWD ? m->cfg.weight_forward : m->cfg.weight_backward;
}

/** All of a log row's cells as linear weights. */
BEAM_INLINE void beam_lin_from_log(const BeamModel *m, uint32_t dir,
                                   const BeamLogRow *r, double *out) {
    const uint32_t R = m->n_residues;
    if (!r->present) {
        for (uint32_t x = 0; x < R; ++x) out[x] = 0.0;
        return;
    }
    const double weight = beam_dir_weight(m, dir);
    double v[BEAM_MAX_RESIDUES];
    beam_log_row_into(r, R, v);
    for (uint32_t x = 0; x < R; ++x) out[x] = beam_lin_cell(weight, v[x]);
}

/**
 * The linear weights of row `(dir, depth, ctx)`: `n_residues` doubles.
 *
 * Read from the installed copy when there is one. Otherwise computed into
 * `buf`, which must hold `n_residues` doubles, and `buf` is returned.
 */
BEAM_INLINE const double *beam_lin_row(const BeamModel *m, uint32_t dir,
                                       uint32_t depth, uint32_t ctx,
                                       double *buf) {
    const uint32_t row = beam_row(m, depth, ctx);
    if (m->row_lin_store[dir]) {
        if (!m->cfg.sparse)
            return m->row_lin_store[dir] + (size_t)row * m->n_residues;
        const uint32_t home = m->row_home[dir][row];
        return m->row_lin[dir][beam_home_level(m, home)]
             + (size_t)(home & BEAM_HOME_SLOT_MAX) * m->n_residues;
    }
    const BeamLogRow r = beam_lp_row(m, dir, depth, ctx);
    beam_lin_from_log(m, dir, &r, buf);
    return buf;
}

#endif /* BEAM_INTERNAL_TABLE_ACCESS_H */
