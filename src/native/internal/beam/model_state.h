/**
 * @file model_state.h
 * @brief Parallelism, fixed directions, and shared constants; The BeamModel_ layout; Element counts of each table.
 *
 * Internal to src/native/. Not a public header and not installed.
 * Included through beam/internal.h, which is the umbrella every
 * translation unit still uses; include this directly only once the
 * owning file has been narrowed to it.
 */
#ifndef BEAM_INTERNAL_MODEL_STATE_H
#define BEAM_INTERNAL_MODEL_STATE_H

#include "beam/model.h"
#include "beam/alphabet.h"
#include "beam/direction.h"
#include "beam/sparse_rows.h"
#include "beam/frozen_counts.h"
#include "beam/plan.h"


/* ── Parallelism ─────────────────────────────────────────────── */

/*
 * `beam_threads()` now lives in beam/plan.h, which owns the thread-count
 * decision and the plan in force. It is still reachable from here, because
 * this header's existing includers ask for it by name.
 */

/**
 * The mmap threshold BEAM applied at start-up, or 0 if it applied none --
 * because the caller had already set `MALLOC_MMAP_THRESHOLD_`, because
 * `BEAM_MMAP_THRESHOLD` is 0, or because this is not glibc. See
 * `memory/allocator.c` for what it buys and what it costs.
 */

/*
 * Here rather than in `error_macros.h`, which is where it was: it is the one
 * refusal macro that dereferences a model, so it belongs with the struct it
 * reads rather than dragging that struct into every file that wants
 * `BEAM_ENULL`.
 */
#define BEAM_EBADLEN(mdl, L)                                              \
    BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,                                      \
             "%s: length %u is not one this model generates (lengths 1..%u "  \
             "with a finite length prior are)", __func__, (unsigned)(L),      \
             (unsigned)(mdl)->max_len)



typedef struct BeamLiveCache BeamLiveCache;

struct BeamModel_ {
    BeamModelConfig cfg;

    /**
     * The alphabet, resolved once at construction.
     *
     * `alpha` is the descriptor; the three counts beside it are the only
     * parts of it an inner loop needs, held as `uint32_t` so a kernel reads
     * one word rather than chasing a pointer and widening a `uint8_t`. They
     * are exactly `alpha->residues`, `alpha->radix` and `alpha->none`.
     */
    const BeamAlphabetInfo *alpha;
    uint32_t n_residues;     /* R: emitted symbols, the stride of every row  */
    uint32_t n_alphabet;     /* A: R + 1, the context-packing radix          */
    uint32_t none_idx;       /* the context sentinel, == n_residues          */

    /* Derived dimensions, all fixed at construction. */
    uint32_t order;          /* k, the context order of both tables           */
    /**
     * Context order of the DAG state. Identical to `order`.
     *
     * The field stays because the trellis reads more clearly for it: `order`
     * is a statement about the tables and `state_order` about the graph, and
     * every window slide, settle lag and node count below is a property of
     * the graph. They were different while a second expert of fixed order 3
     * existed, because a state holding fewer than 3 residues could not supply
     * that expert's context. With one table per direction there is nothing to
     * be wider than, so a state holds exactly the `k` residues its context
     * needs.
     */
    uint32_t state_order;
    uint32_t n_states;       /* A^state_order, nodes per DAG layer            */
    uint32_t state_shift;    /* A^(state_order-1), slides the state window    */
    uint32_t n_ctx;          /* A^order, the context count of both tables     */
    uint32_t max_len;        /* W, and the depth axis: depth is in [0, W)     */
    uint32_t n_len_slots;    /* W + 1, so index [L] is valid for L = max_len  */

    /*
     * Provenance: the three facts a finished model cannot recompute about
     * itself. See internal/beam/provenance.h for why the clocks differ.
     *
     * `observe_nanos` aggregates across every call, so a model built by
     * streaming a hundred chunks reports what the whole build cost rather
     * than what the last chunk did. `finalize_nanos` does the same across
     * re-finalizes, which is the honest reading: re-finalizing is work the
     * model has had done to it.
     */
    int64_t  created_unix;
    int64_t  observe_nanos;
    int64_t  finalize_nanos;

    /* Raw abundance counts. NULL after beam_model_compact(). */
    double *cnt[BEAM_DIRS];
    double *cnt_length;      /* [n_len_slots] observed length distribution    */

    /* Finalized natural-log probability tables. NULL until finalize. */
    double *lp[BEAM_DIRS];

    /* Sparse counterparts. Populated only when cfg.sparse is true. */
    BeamSparseRows sp_cnt[BEAM_DIRS];
    BeamSparseRows sp_lp[BEAM_DIRS];

    /**
     * The hierarchical prior's lower levels, finalized: `sp_lo[dir][k]` holds
     * the level-k rows something was observed at, for k = 0..order-1, as log
     * probabilities. The top level is `sp_lp`/`lp` above.
     *
     * A level-k row is addressed `depth * lo_ctx[k] + ctx_k`, with `ctx_k`
     * packed the way that direction's FINALIZED top table is: most-distant-
     * first forward, so the parent is `ctx_k % lo_ctx[k-1]`; nearest-first
     * backward, so the parent is `ctx_k / radix`. A row absent here is
     * exactly its parent, which is what `beam_lp_row` resolves; below level 0
     * is the uniform row, `base_log` in every cell.
     *
     * Populated in both storage modes, because a dense top table is built
     * from them; only the sparse lookup reads them afterwards.
     */
    BeamSparseRows sp_lo[BEAM_DIRS][BEAM_MAX_ORDER];
    uint32_t lo_ctx[BEAM_MAX_ORDER + 1];   /* radix^k; lo_ctx[order] = n_ctx */
    double   base_row[BEAM_MAX_RESIDUES];  /* log(1/R) each, tempered in place */

    /**
     * Where every top row of the sparse tables actually lives, or NULL.
     *
     * `row_home[dir][depth * n_ctx + ctx]` names the stored row that
     * `beam_lp_row` resolves that (depth, context) to: the top row itself,
     * its nearest observed ancestor, or the uniform row. See `row_home.c`.
     *
     * SCRATCH, not model state. It is installed for the duration of a
     * by-length driver that reads the same rows once per length, and dropped
     * before that driver returns; it is never saved and NULL on the model
     * itself. A lookup made while it is NULL walks the hierarchy and returns
     * the same row.
     *
     * A reader's VIEW of the model (`beam_rows_view`) carries the copy the
     * model's cache holds instead, and `row_home_borrowed` says so: what is
     * borrowed is the cache's to free, never the view's.
     */
    const uint32_t *row_home[BEAM_DIRS];
    bool row_home_borrowed;

    /**
     * The finalized rows again, as LINEAR weights, or NULL.
     *
     * Every cell of every stored row as `exp(weight * log cell)`, with the
     * direction's expert weight, and 0 where the cell is dead. A sweep that
     * multiplies these does no `exp` of its own; see `row_home.c`.
     *
     * `row_lin_store[dir]` owns one allocation per direction. For a sparse
     * model `row_lin[dir][level]` points into it at the first row of that
     * level's table -- indexed by the level field of a `row_home` entry, so
     * a home resolves to its linear row in one step -- and a dense model's
     * store is its whole table, addressed by row.
     *
     * SCRATCH, on the same terms as `row_home`: installed by a driver for
     * its own duration, never saved, NULL everywhere else. A sweep without
     * it exponentiates the cells it reads and arrives at the same weights.
     */
    const double *row_lin_store[BEAM_DIRS];
    const double *row_lin[BEAM_DIRS][16];

    /**
     * Counts after observation stopped, or empty structs when they are still
     * mutable. Exactly one of these and `sp_cnt_*` holds the counts at any
     * moment; `counts_frozen` says which.
     *
     * Finalize freezes, and every operation that needs to write counts again
     * -- observe, add, subtract, posterior, re-finalize -- thaws first. Save
     * reads the frozen form directly rather than thawing, because walking
     * the sorted rows is both cheaper than a thaw and cheaper than the dense
     * probe it replaces.
     */
    BeamFrozenCounts frz[BEAM_DIRS];
    bool     counts_frozen;

    double *log_pi;          /* [n_len_slots] ln pi(L)                        */
    double *log_z;           /* [n_len_slots] ln Z(L)                         */

    double   total_weight;
    uint64_t n_observed;
    uint64_t n_skipped;
    bool     finalized;
    bool     compacted;

    /**
     * True when no cell of any finalized table is -inf, which under the
     * hierarchical prior is always: every cell is a blend with a parent whose
     * cells are positive, down to the uniform row.
     */
    bool     tables_all_finite;

    /**
     * Which lengths a finalize prepares (`BeamLengths`,
     * `beam_model_set_lengths`), and the listed ones as a bit per length:
     * bit `L` of word `L / 64`. Zero, and so every length, unless set.
     */
    /**
     * How the strengths are searched for (`BeamFit`, `beam_model_set_fit`).
     * Zero, the standard search, unless set. The model's own and not its
     * configuration's: never saved, and never compared between models.
     */
    uint8_t  fit_mode;

    uint8_t  lengths_mode;
    uint64_t lengths_listed[BEAM_MAX_LENGTH_CEILING / 64u + 1u];

    /**
     * How many top rows of each direction the corpus observed: the rows a
     * finalize blended from counts, as against the ones that are their
     * nearest observed ancestor's. A fact about the corpus, so the same
     * number whether the tables are kept sparse or dense -- which the size
     * of what is stored is not -- and what a choice that must come out the
     * same for both layouts is made on (math/mellin.c).
     */
    uint64_t top_rows[BEAM_DIRS];

    /**
     * Per-length live trellis structure, built on demand by `dp/liveness.c`.
     *
     * Mutable through a `const BeamModel *`, because building it is what
     * the read-only dynamic programs do and it changes no answer they give.
     * Bounded by a quarter of `beam_model_memory_budget()`; past that the
     * live sets are built per call and discarded, which is what the code did
     * before the cache existed.
     */
    BeamLiveCache *live_cache;
};

/* ── Element count of one direction's table ──────────────────── */

/*
 * One row per (depth, context), one cell per residue. The depth axis is
 * `max_len` because a forward depth is at most `L-1` and a backward depth is
 * at most `L-1`, and `L <= max_len`.
 */
static inline size_t beam_n_table(const BeamModel *m) {
    return (size_t)m->max_len * m->n_ctx * m->n_residues;
}

/**
 * Whether the top level is pinned to its parent: a top strength of +inf,
 * the limit in which every top row equals the row one level down. Only an
 * order-1 model may be built so, and it is then the model with no context:
 * each expert a distribution over residues at each depth. The counts are
 * still kept with one residue of context, so the model stays expandable.
 */
static inline bool beam_top_is_parent(const BeamModel *m) {
    return m->cfg.alpha[m->order] == INFINITY;
}

#endif /* BEAM_INTERNAL_MODEL_STATE_H */
