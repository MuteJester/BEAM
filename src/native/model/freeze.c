/**
 * @file freeze.c
 * @brief Moving counts between their mutable and frozen forms.
 *
 * Finalize freezes; anything that needs to write counts again thaws first.
 * The two forms hold the same bits -- see frozen_counts.h -- so which one a
 * model is carrying changes nothing it reports, only what it costs.
 */
#include "beam/internal.h"
#include "beam/frozen_counts.h"

/** The count table of one direction. */
static BeamSparseRows *mutable_table(BeamModel *m, BeamDir dir) {
    return &m->sp_cnt[dir];
}
static BeamFrozenCounts *frozen_table(BeamModel *m, BeamDir dir) {
    return &m->frz[dir];
}

const BeamFrozenCounts *beam_model_frozen_table(const BeamModel *m,
                                                BeamDir dir) {
    return frozen_table((BeamModel *)m, dir);
}

typedef struct { const BeamModel *m; } PartCtx;
static uint32_t part_of_row(uint32_t row, void *ctx) {
    const PartCtx *c = (const PartCtx *)ctx;
    return beam_part_for_row(c->m, row);
}

void beam_model_release_frozen(BeamModel *m) {
    if (!m) return;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d)
        beam_frozen_destroy(frozen_table(m, d));
    m->counts_frozen = false;
}

/**
 * Freeze every count table, releasing the mutable ones.
 *
 * Both are built before either is released, so a failure part-way through
 * leaves the model exactly as it was rather than half-converted. A dense
 * model is left alone: its counts are one flat array with no directory to
 * shed, and this form addresses a sparse table's shape.
 */
BeamError beam_model_freeze_counts(BeamModel *m) {
    if (!m) return BEAM_ENULL("model");
    if (!m->cfg.sparse || m->counts_frozen || m->compacted) return BEAM_OK;

    BeamFrozenCounts built[BEAM_DIRS];
    memset(built, 0, sizeof built);
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        const BeamSparseRows *src = mutable_table(m, d);
        const BeamError e = beam_frozen_freeze(src, src->n_parts, &built[d]);
        if (e != BEAM_OK) {
            for (uint32_t a = 0; a < BEAM_DIRS; ++a)
                beam_frozen_destroy(&built[a]);
            return e;
        }
    }

    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        *frozen_table(m, d) = built[d];
        beam_sparse_destroy(mutable_table(m, d));
    }
    m->counts_frozen = true;
    return BEAM_OK;
}

/* One table, into a caller-owned local; the model is not touched. The
 * contract is in frozen_counts.h, beside the reason it exists. */
BeamError beam_model_thaw_count_table(const BeamModel *m, BeamDir dir,
                                      BeamSparseRows *out) {
    if (!m || !out) return BEAM_ENULL(!m ? "model" : "destination");
    memset(out, 0, sizeof *out);
    if (!m->counts_frozen) return BEAM_OK;      /* nothing frozen to expand */
    PartCtx ctx = { m };
    return beam_frozen_thaw(frozen_table((BeamModel *)m, dir),
                            beam_count_n_rows(m), m->max_len,
                            part_of_row, &ctx, out);
}

/**
 * Restore the mutable form, releasing the frozen one.
 *
 * Same all-or-nothing shape as freezing: both tables are rebuilt before
 * either frozen one is dropped, so a model that runs out of memory here still has
 * its counts.
 */
BeamError beam_model_thaw_counts(BeamModel *m) {
    if (!m) return BEAM_ENULL("model");
    if (!m->counts_frozen) return BEAM_OK;

    BeamSparseRows built[BEAM_DIRS];
    memset(built, 0, sizeof built);
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        PartCtx ctx = { m };
        const BeamError e = beam_frozen_thaw(
            frozen_table(m, d), beam_count_n_rows(m),
            m->max_len, part_of_row, &ctx, &built[d]);
        if (e != BEAM_OK) {
            for (uint32_t a = 0; a < BEAM_DIRS; ++a)
                beam_sparse_destroy(&built[a]);
            return e;
        }
    }

    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        beam_sparse_destroy(mutable_table(m, d));
        *mutable_table(m, d) = built[d];
        beam_frozen_destroy(frozen_table(m, d));
    }
    m->counts_frozen = false;
    return BEAM_OK;
}

uint64_t beam_model_frozen_bytes(const BeamModel *m) {
    if (!m || !m->counts_frozen) return 0u;
    uint64_t n = 0;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d)
        n += beam_frozen_memory_bytes(beam_model_frozen_table(m, d));
    return n;
}

void beam_count_walk_begin(BeamCountWalk *w, const BeamModel *m, BeamDir dir) {
    w->m = m;
    w->dir = dir;
    w->frozen = m->cfg.sparse && m->counts_frozen;
    w->row = 0u;
    w->n_rows = beam_count_n_rows(m);
    if (w->frozen)
        beam_frozen_cursor_init(&w->cursor, beam_model_frozen_table(m, dir));
}

const double *beam_count_walk_next(BeamCountWalk *w, uint32_t *row) {
    if (w->frozen)
        return beam_frozen_cursor_next(&w->cursor, row, w->buf) ? w->buf : NULL;
    while (w->row < w->n_rows) {
        const uint32_t r = w->row++;
        const double *cells = beam_cnt_row(w->m, w->dir, r);
        if (cells) { *row = r; return cells; }
    }
    return NULL;
}
