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
#include "beam/memory.h"

uint64_t beam_row_home_bytes(const BeamModel *m) {
    if (!m || !m->cfg.sparse) return 0u;
    return (uint64_t)BEAM_DIRS * m->max_len * m->n_ctx * sizeof(uint32_t);
}

/* One row's home: `beam_lp_row` and `beam_lp_ancestor`, keeping the slot. */
static inline uint32_t row_home_of(const BeamModel *m, BeamDir dir,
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

/* Resolve every top row of `m`, into two arrays allocated here. False, and
 * nothing left allocated, if memory ran out or a slot does not fit an entry. */
static bool row_home_build(const BeamModel *m, uint32_t *home[BEAM_DIRS]) {
    const uint32_t nc = m->n_ctx;
    const size_t n_rows = (size_t)m->max_len * nc;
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
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) { free(home[d]); home[d] = NULL; }
    }
    return ok;
}

bool beam_row_home_install(BeamModel *m) {
    if (!m || !m->cfg.sparse || !m->finalized) return false;
    if (m->row_home[BEAM_FWD] || m->row_home[BEAM_BWD]) return true;

    uint32_t *home[BEAM_DIRS] = { NULL };
    if (!row_home_build(m, home)) return false;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) m->row_home[d] = home[d];
    m->row_home_borrowed = false;
    return true;
}

void beam_row_home_drop(BeamModel *m) {
    if (!m) return;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        if (!m->row_home_borrowed) free((void *)m->row_home[d]);
        m->row_home[d] = NULL;
    }
    m->row_home_borrowed = false;
}

/*
 * The same homes, for a reader.
 *
 * Finalize is not the only caller that asks for every row once per length.
 * Entropy, the Hill numbers, the surprisal range and sampling each run one
 * sweep per length over the same tables, and each read walked the hierarchy
 * again: 37% of an entropy on a one-sequence nucleotide model at order 6.
 *
 * A reader cannot install anything on the model, which may have other
 * readers. So the homes are kept where the live sets are -- the model's
 * cache, published once under its lock, counted against its bound and
 * dropped by everything that changes the tables -- and the reader is handed
 * a shallow copy of the model that carries them. Every lookup made through
 * the copy takes the one-load path; the model itself is never written.
 */
static const BeamModel *rows_view(const BeamModel *m, BeamModel *view,
                                  bool build) {
    if (!m || !view || !m->cfg.sparse || !m->finalized) return m;
    if (m->row_home[BEAM_FWD] && m->row_home[BEAM_BWD]) return m;

    const uint64_t bytes = beam_row_home_bytes(m);
    const uint32_t *held[BEAM_DIRS] = { NULL };
    bool room = false;
    if (!beam_live_cache_homes(m, bytes, held, &room)) {
        /* No room is not an error: the caller reads through the model and
         * every lookup walks, to the same rows. Nothing is built to find
         * that out. */
        if (!room || !build) return m;
        uint32_t *built[BEAM_DIRS] = { NULL };
        if (!row_home_build(m, built)) return m;
        bool adopted = false;
        const bool have = beam_live_cache_homes_publish(m, built, bytes, held,
                                                        &adopted);
        if (!adopted)
            for (uint32_t d = 0; d < BEAM_DIRS; ++d) free(built[d]);
        if (!have) return m;
    }
    /* After the cache exists, so the copy shares it rather than growing one
     * of its own that nothing would ever drop. */
    *view = *m;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) view->row_home[d] = held[d];
    view->row_home_borrowed = true;
    return view;
}

const BeamModel *beam_rows_view(const BeamModel *m, BeamModel *view) {
    return rows_view(m, view, true);
}

const BeamModel *beam_rows_view_if_held(const BeamModel *m, BeamModel *view) {
    return rows_view(m, view, false);
}


/* ── The rows as linear weights ──────────────────────────────── */

/*
 * A partition function is a sum of products of edge weights, and an edge's
 * weight is `exp(weight_forward * log F + weight_backward * log B)`. Summed
 * that way a sweep calls `exp` once per edge per layer per length: 394
 * million times to finalize a one-sequence nucleotide model at order 6, 1.2
 * billion on a 5,000-sequence amino-acid model at order 4, and after the
 * rows' homes were resolved it was four fifths of the time.
 *
 * But `exp(a + b)` is `exp(a) * exp(b)`, and the two factors belong to rows,
 * not to edges. There are 73,000 stored rows on that amino-acid model. So
 * each row is exponentiated here, once, and a sweep multiplies.
 *
 * The product is not the same double as the exponential of the sum: both
 * are rounded, in different places, and they differ in the last digit or
 * two. Measured against the recurrence in extended precision the two forms
 * are equally far from the truth -- 5.0e-13 in log Z on that model either
 * way -- and 7e-15 from each other.
 */

/* The tables of one direction, in the order their rows are laid out in the
 * store: level 0 .. order-1, then the top table at level `order`. */
static inline const BeamSparseRows *lin_table(const BeamModel *m, BeamDir dir,
                                              uint32_t level) {
    return level == m->order ? &m->sp_lp[dir] : &m->sp_lo[dir][level];
}

/*
 * How many distinct slots a table's directory hands out, which is how many
 * rows its linear copy needs.
 *
 * Not always its occupied-row count. Rows that are equal to the byte may be
 * interned, and where the directory is a plain index the pooling is folded
 * into it: positions that share a row are given the same slot, and the slots
 * run 0..n_pool-1. Where the directory is in rank form the slots stay one
 * per occupied position and `pool_id` maps them on the way to the payload,
 * which `beam_sparse_log_slot` does.
 */
static inline uint64_t lin_n_slots(const BeamSparseRows *t) {
    if (t->n_pool && !t->pool_id) return t->n_pool;
    return beam_sparse_n_rows(t);
}

double beam_rows_least_cell(const BeamModel *m) {
    const uint32_t R = m->n_residues;
    double least = INFINITY;
    if (!m->cfg.sparse) {
        const size_t cells = (size_t)m->max_len * m->n_ctx * R;
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            const double *lp = m->lp[d];
            for (size_t q = 0; q < cells; ++q)
                if (lp[q] < least) least = lp[q];
        }
        return least;
    }
    /* Every row a lookup can resolve to is one of these: a stored row of
     * the top table, a stored row of a lower level, or the uniform row. */
    for (uint32_t x = 0; x < R; ++x)
        if (m->base_row[x] < least) least = m->base_row[x];
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        for (uint32_t level = 0; level <= m->order; ++level) {
            const BeamSparseRows *t = lin_table(m, d, level);
            const uint64_t n = lin_n_slots(t);
            for (uint64_t slot = 0; slot < n; ++slot) {
                const BeamLogRow r = beam_sparse_log_slot(t, (uint32_t)slot);
                if (!r.present) return -INFINITY;
                double v[BEAM_MAX_RESIDUES];
                beam_log_row_into(&r, R, v);
                for (uint32_t x = 0; x < R; ++x)
                    if (v[x] < least) least = v[x];
            }
        }
    }
    return least;
}

uint64_t beam_row_lin_bytes(const BeamModel *m) {
    if (!m) return 0u;
    const uint64_t row = (uint64_t)m->n_residues * sizeof(double);
    if (!m->cfg.sparse)
        return (uint64_t)BEAM_DIRS * m->max_len * m->n_ctx * row;
    uint64_t rows = 0u;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        rows += 1u;                                   /* the uniform row */
        for (uint32_t level = 0; level <= m->order; ++level)
            rows += lin_n_slots(lin_table(m, d, level));
    }
    return rows * row;
}

bool beam_row_lin_install(BeamModel *m) {
    if (!m || !m->finalized) return false;
    if (m->row_lin_store[BEAM_FWD] || m->row_lin_store[BEAM_BWD]) return true;
    if (m->cfg.sparse && !(m->row_home[BEAM_FWD] && m->row_home[BEAM_BWD]))
        return false;
    const uint32_t R = m->n_residues;
    double *store[BEAM_DIRS] = { NULL };

    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        const double weight = beam_dir_weight(m, d);
        if (!m->cfg.sparse) {
            const size_t cells = (size_t)m->max_len * m->n_ctx * R;
            store[d] = (double *)malloc(cells * sizeof(double));
            if (!store[d]) break;
            const double *lp = m->lp[d];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
            for (int64_t q = 0; q < (int64_t)cells; ++q)
                store[d][q] = beam_lin_cell(weight, lp[q]);
            continue;
        }
        uint64_t first[BEAM_MAX_ORDER + 2], rows = 1u;
        for (uint32_t level = 0; level <= m->order; ++level) {
            first[level] = rows;
            rows += lin_n_slots(lin_table(m, d, level));
        }
        store[d] = (double *)malloc((size_t)rows * R * sizeof(double));
        if (!store[d]) break;
        /* The uniform row is where a home of level BEAM_HOME_UNIFORM, whose
         * slot is 0, lands. */
        for (uint32_t x = 0; x < R; ++x)
            store[d][x] = beam_lin_cell(weight, m->base_row[x]);
        for (uint32_t level = 0; level <= m->order; ++level) {
            const BeamSparseRows *t = lin_table(m, d, level);
            const int64_t n = (int64_t)lin_n_slots(t);
            double *out = store[d] + (size_t)first[level] * R;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
            for (int64_t slot = 0; slot < n; ++slot) {
                const BeamLogRow r = beam_sparse_log_slot(t, (uint32_t)slot);
                beam_lin_from_log(m, d, &r, out + (size_t)slot * R);
            }
        }
        for (uint32_t level = 0; level <= m->order; ++level)
            m->row_lin[d][level] = store[d] + (size_t)first[level] * R;
        m->row_lin[d][BEAM_HOME_UNIFORM] = store[d];
    }
    if (!store[BEAM_FWD] || !store[BEAM_BWD]) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            free(store[d]);
            memset(m->row_lin[d], 0, sizeof m->row_lin[d]);
        }
        return false;
    }
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) m->row_lin_store[d] = store[d];
    return true;
}

void beam_row_lin_drop(BeamModel *m) {
    if (!m) return;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        free((void *)m->row_lin_store[d]);
        m->row_lin_store[d] = NULL;
        memset(m->row_lin[d], 0, sizeof m->row_lin[d]);
    }
}

bool beam_row_lin_repays(const BeamModel *m, uint32_t length) {
    if (!m) return false;
    const uint64_t cells = beam_row_lin_bytes(m) / sizeof(double);
    const uint64_t edges = (uint64_t)m->n_states * m->n_residues * length;
    return cells <= edges;
}

uint64_t beam_row_scratch_install(BeamModel *m, uint64_t beside) {
    const uint64_t budget = beam_model_memory_budget();
    uint64_t held = 0u;
    if (beside >= budget) return 0u;
    const uint64_t home = beam_row_home_bytes(m);
    if (home && home <= budget - beside && beam_row_home_install(m))
        held += home;
    const uint64_t lin = beam_row_lin_bytes(m);
    if (lin && lin <= budget - beside - held && beam_row_lin_install(m))
        held += lin;
    return held;
}

void beam_row_scratch_drop(BeamModel *m) {
    beam_row_lin_drop(m);
    beam_row_home_drop(m);
}
