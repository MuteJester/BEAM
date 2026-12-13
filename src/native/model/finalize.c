/**
 * @file finalize.c
 * @brief Dense and sparse table finalization, committed atomically.
 */
#include <stdio.h>

#include "beam/internal.h"
#include "beam/model_build.h"
#include "beam/provenance.h"



/* ── Finalize: the hierarchical prior ────────────────────────── */

/*
 * Every row is the posterior mean of a Dirichlet centred on its parent:
 *
 *     P_k(x) = (n_k(x) + alpha[k] * P_{k-1}(x)) / (n_k + alpha[k])
 *
 * where level k keeps the k residues NEAREST the scored one, level 0 is the
 * depth alone, and P_{-1} is the uniform 1/R. `n_k` is the observed counts
 * summed over the residues level k drops, so no count beyond what the model
 * already keeps is ever stored, and a model stays exactly as expandable as it
 * was.
 *
 * A row nothing was observed at is exactly its parent. The sparse form stores
 * only observed rows, at every level, and `beam_lp_row` resolves the rest by
 * walking to the nearest observed ancestor; the dense form writes that
 * ancestor's row into every unobserved slot. The two are the same numbers.
 *
 * Worked depth by depth. Every level of one depth is a function of that
 * depth's top rows alone, so the scratch below is one depth's worth -- about
 * 3 MB at order 4 -- rather than a table's, and the rows come out in the
 * ascending order the finalized payloads must be written in.
 */

/* One depth's lower levels, in COUNTS packing (most-distant-first), so the
 * level-k context of a top context `c` is `c % lo_ctx[k]` in either
 * direction. Converted to a direction's finalized packing only on output. */
typedef struct {
    double *cnt[BEAM_MAX_ORDER];    /* [lo_ctx[k] * R] summed counts          */
    double *tot[BEAM_MAX_ORDER];    /* [lo_ctx[k]]     row totals             */
    double *prob[BEAM_MAX_ORDER];   /* [lo_ctx[k] * R] log P_k, where tot > 0 */
} HierScratch;

static void hier_scratch_free(HierScratch *h, uint32_t order) {
    for (uint32_t k = 0; k < order; ++k) {
        free(h->cnt[k]); free(h->tot[k]); free(h->prob[k]);
    }
}

static BeamError hier_scratch_alloc(HierScratch *h, const BeamModel *m) {
    memset(h, 0, sizeof *h);
    const uint32_t R = m->n_residues;
    for (uint32_t k = 0; k < m->order; ++k) {
        const size_t nc = m->lo_ctx[k];
        h->cnt[k]  = (double *)malloc(nc * R * sizeof(double));
        h->tot[k]  = (double *)malloc(nc * sizeof(double));
        h->prob[k] = (double *)malloc(nc * R * sizeof(double));
        if (!h->cnt[k] || !h->tot[k] || !h->prob[k]) {
            hier_scratch_free(h, m->order);
            return BEAM_EALLOC("the hierarchical prior's per-depth scratch");
        }
    }
    return BEAM_OK;
}

static void hier_scratch_clear(HierScratch *h, const BeamModel *m) {
    const uint32_t R = m->n_residues;
    for (uint32_t k = 0; k < m->order; ++k) {
        memset(h->cnt[k], 0, (size_t)m->lo_ctx[k] * R * sizeof(double));
        memset(h->tot[k], 0, (size_t)m->lo_ctx[k] * sizeof(double));
    }
}

/* Add one observed top row (counts packing `c`) into every lower level. */
static void hier_accumulate(HierScratch *h, const BeamModel *m, uint32_t c,
                            const double *counts) {
    const uint32_t R = m->n_residues;
    double tot = 0.0;
    for (uint32_t x = 0; x < R; ++x) tot += counts[x];
    for (uint32_t k = 0; k < m->order; ++k) {
        const uint32_t ck = c % m->lo_ctx[k];
        double *dst = h->cnt[k] + (size_t)ck * R;
        for (uint32_t x = 0; x < R; ++x) dst[x] += counts[x];
        h->tot[k][ck] += tot;
    }
}

/*
 * One cell of the rule, in logs:
 *
 *     log P_k(x) = log(n(x) + alpha * P_{k-1}(x)) - log(n + alpha)
 *
 * and for an unobserved residue, n(x) = 0, the same as
 * log(alpha) + log P_{k-1}(x) - log(n + alpha). Written that way because the
 * linear form underflows: a residue unobserved at every level carries
 * alpha^(k+1) / prod(n) of mass, which a small alpha drives below the smallest
 * double within a few levels -- and a cell that underflows to 0 is the closed
 * world back, silently. In logs it is an exact sum of finite terms for every
 * alpha > 0.
 */
static inline double prior_cell_log(double n_x, double a, double log_a,
                                    double log_parent, double log_z) {
    return n_x > 0.0 ? log(n_x + a * exp(log_parent)) - log_z
                     : log_a + log_parent - log_z;
}

/* log P_k for every observed lower row of this depth, bottom-up, for the
 * levels below `upto`. */
static void hier_solve(HierScratch *h, const BeamModel *m, uint32_t upto) {
    const uint32_t R = m->n_residues;
    for (uint32_t k = 0; k < upto; ++k) {
        const double a = m->cfg.alpha[k], log_a = log(a);
        for (uint32_t ck = 0; ck < m->lo_ctx[k]; ++ck) {
            const double n = h->tot[k][ck];
            if (!(n > 0.0)) continue;
            const double log_z = log(n + a);
            const double *cnt = h->cnt[k] + (size_t)ck * R;
            const double *par = k ? h->prob[k - 1]
                                    + (size_t)(ck % m->lo_ctx[k - 1]) * R
                                  : m->base_row;
            double *out = h->prob[k] + (size_t)ck * R;
            for (uint32_t x = 0; x < R; ++x)
                out[x] = prior_cell_log(cnt[x], a, log_a, par[x], log_z);
        }
    }
}

/*
 * The nearest observed ancestor of a top context `c` (counts packing), as a
 * log row, or NULL when even the depth was never observed and the answer is
 * the uniform row.
 */
static const double *hier_ancestor(const HierScratch *h, const BeamModel *m,
                                   uint32_t c) {
    for (uint32_t k = m->order; k-- > 0; ) {
        const uint32_t ck = c % m->lo_ctx[k];
        if (h->tot[k][ck] > 0.0)
            return h->prob[k] + (size_t)ck * m->n_residues;
    }
    return NULL;
}

/* Finalized packing of a level-k context: most-distant-first forward, the
 * digits reversed (nearest-first) backward. */
static inline uint32_t hier_fin_ctx(const BeamModel *m, BeamDir dir,
                                    uint32_t ck, uint32_t k) {
    return dir == BEAM_BWD ? beam_ctx_reverse(ck, k, m->n_alphabet) : ck;
}

/* Write this depth's observed lower rows into their finalized tables, in
 * ascending finalized row order. */
static BeamError hier_emit_lower(const HierScratch *h, BeamModel *st,
                                 BeamDir dir, uint32_t d) {
    const uint32_t R = st->n_residues;
    for (uint32_t k = 0; k < st->order; ++k) {
        BeamSparseRows *out = &st->sp_lo[dir][k];
        for (uint32_t j = 0; j < st->lo_ctx[k]; ++j) {
            /* j is the FINALIZED index; its counts index is the same digits
             * reversed backward, and reversal is its own inverse. */
            const uint32_t ck = hier_fin_ctx(st, dir, j, k);
            if (!(h->tot[k][ck] > 0.0)) continue;
            double *lp = beam_sparse_row_mut(out, d * st->lo_ctx[k] + j, 0u, true);
            if (!lp) return BEAM_EALLOC("a hierarchical prior row");
            const double *p = h->prob[k] + (size_t)ck * R;
            for (uint32_t x = 0; x < R; ++x) lp[x] = p[x];
        }
    }
    return BEAM_OK;
}

static int cmp_row_u32(const void *a, const void *b) {
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/*
 * The observed top rows of one direction, as DESTINATION rows sorted
 * ascending, which is depth-major. `cnt` is a locally thawed count table or
 * NULL for the model's own.
 */
static BeamError list_top_rows(const BeamModel *m, BeamDir dir,
                               const BeamSparseRows *cnt,
                               uint32_t **rows_out, uint32_t *n_out) {
    *rows_out = NULL; *n_out = 0;
    const BeamSparseRows *ct = cnt ? cnt : &m->sp_cnt[dir];
    if (!(ct && ct->row_ids && ct->size)) return BEAM_OK;
    uint64_t cap = 0;
    for (uint32_t part = 0; part < ct->n_parts; ++part) cap += ct->size[part];
    if (!cap) return BEAM_OK;
    uint32_t *rows = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!rows) return BEAM_EALLOC("the occupied-row list");
    uint32_t n = 0;
    if (!beam_sparse_occupied_rows(ct, rows, cap, &n)) {
        free(rows);
        return BEAM_FAIL(BEAM_ERR_INVALID_ARG,
                         "the count table cannot list its occupied rows, so "
                         "the finalized payload cannot be built in "
                         "destination order");
    }
    if (dir == BEAM_BWD)
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t d = rows[i] / m->n_ctx, c = rows[i] % m->n_ctx;
            rows[i] = d * m->n_ctx + beam_ctx_reverse(c, m->order, m->n_alphabet);
        }
    qsort(rows, n, sizeof(uint32_t), cmp_row_u32);
    *rows_out = rows; *n_out = n;
    return BEAM_OK;
}

/* The count row behind a destination row: its source row and counts. */
static const double *top_counts(const BeamModel *m, BeamDir dir,
                                const BeamSparseRows *cnt, uint32_t dst_row,
                                uint32_t *c_out) {
    const uint32_t d = dst_row / m->n_ctx, j = dst_row % m->n_ctx;
    const uint32_t c = dir == BEAM_BWD
        ? beam_ctx_reverse(j, m->order, m->n_alphabet) : j;
    const uint32_t src = d * m->n_ctx + c;
    *c_out = c;
    return cnt ? beam_sparse_row(cnt, src, beam_part_for_row(m, src))
               : beam_cnt_row(m, dir, src);
}

static double row_total(const double *counts, uint32_t R) {
    double t = 0.0;
    for (uint32_t x = 0; x < R; ++x) t += counts[x];
    return t;
}

/* One observed top row, blended with its level order-1 parent, as logs. */
static void blend_top(const BeamModel *m, const HierScratch *h, uint32_t c,
                      const double *counts, double tot, double *lp) {
    const uint32_t R = m->n_residues;
    const uint32_t k = m->order - 1u;
    const double *par = h->prob[k] + (size_t)(c % m->lo_ctx[k]) * R;
    if (beam_top_is_parent(m)) {            /* the limit of the rule below */
        memcpy(lp, par, (size_t)R * sizeof(double));
        return;
    }
    const double a = m->cfg.alpha[m->order], log_a = log(a);
    const double log_z = log(tot + a);
    for (uint32_t x = 0; x < R; ++x)
        lp[x] = prior_cell_log(counts[x], a, log_a, par[x], log_z);
}

/* One observed top row waiting to be blended: where its counts are, where
 * its logs go, its total and its counts-packed context. */
typedef struct {
    const double *counts;
    double       *lp;
    double        tot;
    uint32_t      c;
} TopBlend;

static BeamError finalize_sparse_hier(BeamModel *st, BeamDir dir,
                                      const BeamSparseRows *cnt) {
    const uint32_t R = st->n_residues;
    const uint32_t nr = beam_count_n_rows(st);
    BeamError err = beam_sparse_init(&st->sp_lp[dir], nr, 1u, R, false);
    for (uint32_t k = 0; k < st->order && err == BEAM_OK; ++k)
        err = beam_sparse_init(&st->sp_lo[dir][k], st->max_len * st->lo_ctx[k],
                               1u, R, false);
    if (err != BEAM_OK) return err;

    uint32_t *rows = NULL, n_rows = 0;
    err = list_top_rows(st, dir, cnt, &rows, &n_rows);
    if (err != BEAM_OK) return err;
    if (n_rows) {
        err = beam_sparse_reserve(&st->sp_lp[dir], 0u, n_rows);
        if (err != BEAM_OK) { free(rows); return err; }
    }
    HierScratch h;
    err = hier_scratch_alloc(&h, st);
    if (err != BEAM_OK) { free(rows); return err; }

    /* One depth's rows to blend, sized for the fullest depth. */
    uint32_t widest = 0;
    for (uint32_t a = 0; a < n_rows; ) {
        const uint32_t d = rows[a] / st->n_ctx;
        uint32_t b = a;
        while (b < n_rows && rows[b] / st->n_ctx == d) ++b;
        if (b - a > widest) widest = b - a;
        a = b;
    }
    TopBlend *todo = (TopBlend *)malloc((widest ? widest : 1u) * sizeof *todo);
    if (!todo) {
        hier_scratch_free(&h, st->order);
        free(rows);
        return BEAM_EALLOC("a depth's rows to blend");
    }

    for (uint32_t a = 0; a < n_rows && err == BEAM_OK; ) {
        const uint32_t d = rows[a] / st->n_ctx;
        uint32_t b = a;
        while (b < n_rows && rows[b] / st->n_ctx == d) ++b;

        hier_scratch_clear(&h, st);
        for (uint32_t i = a; i < b; ++i) {
            uint32_t c;
            const double *counts = top_counts(st, dir, cnt, rows[i], &c);
            if (counts && row_total(counts, R) > 0.0)
                hier_accumulate(&h, st, c, counts);
        }
        hier_solve(&h, st, st->order);
        err = hier_emit_lower(&h, st, dir, d);
        /*
         * The rows' places first, serially and in destination order, because
         * a slot is the next free one and the order rows are created in IS
         * the table's layout. Then the cells, every row at once: a row is
         * blended from its own counts and its parent, which the solve above
         * has finished, into its own place, so the rows of a depth share
         * nothing but things they only read. The table was reserved at its
         * final size before the first depth, so no place moves while another
         * row is being written.
         */
        uint32_t n_todo = 0;
        for (uint32_t i = a; i < b && err == BEAM_OK; ++i) {
            uint32_t c;
            const double *counts = top_counts(st, dir, cnt, rows[i], &c);
            if (!counts) continue;
            const double tot = row_total(counts, R);
            if (!(tot > 0.0)) continue;
            double *lp = beam_sparse_row_mut(&st->sp_lp[dir], rows[i], 0u, true);
            if (!lp) { err = BEAM_EALLOC("a sparse probability row"); break; }
            todo[n_todo++] = (TopBlend){ counts, lp, tot, c };
        }
        if (err == BEAM_OK) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
            for (int64_t j = 0; j < (int64_t)n_todo; ++j)
                blend_top(st, &h, todo[j].c, todo[j].counts, todo[j].tot,
                          todo[j].lp);
            st->top_rows[dir] += n_todo;
        }
        a = b;
    }
    free(todo);
    hier_scratch_free(&h, st->order);
    free(rows);
    if (err != BEAM_OK) return err;

    beam_sparse_shrink(&st->sp_lp[dir]);
    for (uint32_t k = 0; k < st->order; ++k) {
        beam_sparse_shrink(&st->sp_lo[dir][k]);
        err = beam_sparse_compact_finalized(&st->sp_lo[dir][k],
                                            st->max_len * st->lo_ctx[k],
                                            false, NULL);
        if (err != BEAM_OK) return err;
    }
    /*
     * Compaction is `storage/compaction.c`: four transforms whose order is
     * load-bearing. The lower levels above skip the plane transpose, which is
     * laid out for the edge kernel's backward sweep over the TOP table only.
     */
    return beam_sparse_compact_finalized(&st->sp_lp[dir], nr, dir == BEAM_BWD,
                                         NULL);
}

static BeamError finalize_sparse_direction(BeamModel *st, BeamDir dir) {
    /*
     * One expanded count table alive at a time, when the model arrives
     * frozen -- a load, or a re-finalize after freezing. A model whose counts
     * are already mutable has nothing to expand.
     */
    if (st->counts_frozen) {
        BeamSparseRows local;
        BeamError err = beam_model_thaw_count_table(st, dir, &local);
        if (err != BEAM_OK) return err;
        err = finalize_sparse_hier(st, dir, &local);
        beam_sparse_destroy(&local);
        return err;
    }
    return finalize_sparse_hier(st, dir, NULL);
}

/*
 * The dense form: every one of `max_len * n_ctx` rows written, observed ones
 * blended with their parent and the rest copied from their nearest observed
 * ancestor. Bit-identical to what the sparse lookup resolves. The lower
 * levels are kept as well, so both forms carry the same finalized state.
 */
static BeamError finalize_dense_direction(BeamModel *st, BeamDir dir) {
    const uint32_t R = st->n_residues, nc = st->n_ctx;
    BeamError err = BEAM_OK;
    for (uint32_t k = 0; k < st->order && err == BEAM_OK; ++k)
        err = beam_sparse_init(&st->sp_lo[dir][k], st->max_len * st->lo_ctx[k],
                               1u, R, false);
    if (err != BEAM_OK) return err;
    HierScratch h;
    err = hier_scratch_alloc(&h, st);
    if (err != BEAM_OK) return err;

    for (uint32_t d = 0; d < st->max_len && err == BEAM_OK; ++d) {
        hier_scratch_clear(&h, st);
        for (uint32_t c = 0; c < nc; ++c) {
            const double *counts = beam_cnt_row(st, dir, d * nc + c);
            if (row_total(counts, R) > 0.0) hier_accumulate(&h, st, c, counts);
        }
        hier_solve(&h, st, st->order);
        err = hier_emit_lower(&h, st, dir, d);
        for (uint32_t j = 0; j < nc && err == BEAM_OK; ++j) {
            uint32_t c;
            const double *counts = top_counts(st, dir, NULL, d * nc + j, &c);
            double *lp = st->lp[dir] + ((size_t)d * nc + j) * R;
            const double tot = row_total(counts, R);
            if (tot > 0.0) {
                blend_top(st, &h, c, counts, tot, lp);
                st->top_rows[dir]++;
                continue;
            }
            const double *anc = hier_ancestor(&h, st, c);
            for (uint32_t x = 0; x < R; ++x)
                lp[x] = anc ? anc[x] : st->base_row[x];
        }
    }
    hier_scratch_free(&h, st->order);
    if (err != BEAM_OK) return err;
    for (uint32_t k = 0; k < st->order && err == BEAM_OK; ++k) {
        beam_sparse_shrink(&st->sp_lo[dir][k]);
        err = beam_sparse_compact_finalized(&st->sp_lo[dir][k],
                                            st->max_len * st->lo_ctx[k],
                                            false, NULL);
    }
    return err;
}

/* ── Empirical Bayes: the strengths from the counts ───────────── */

/*
 * When the caller names no strengths, each level's is the one that makes the
 * model's own counts most probable with the Dirichlet integrated out -- the
 * EVIDENCE, exact and in closed form -- under a weak hyperprior (below):
 *
 *     log p(counts | a) = sum_rows [ lnG(a) - lnG(n + a)
 *                          + sum_{x: n_x > 0} ( lnG(n_x + a m_x) - lnG(a m_x) ) ]
 *
 * with `m` the row's parent prediction. A row whose counts its parent already
 * predicts wants a large `a`; one its parent gets wrong wants a small one. The
 * levels are fitted bottom-up, level k against parents built with the
 * strengths already fitted below it, pooling both directions and every depth,
 * since the configuration holds one strength per level. Cells with no count
 * contribute exactly zero, which is what keeps this proportional to the
 * observed cells rather than to the table.
 *
 * The reads of one clone are not independent draws, and the evidence treats
 * them as if they were; `fit_alpha` against held-out reads is there for a
 * caller who wants the strengths chosen for a specific prediction instead.
 */

/*
 * lnG(x + n) - lnG(x) for x > 0, n >= 0: every term of the evidence is one.
 *
 * Taken as a difference, not as two log-gammas subtracted. At a strength of
 * 1e10 each log-gamma is near 2e11 and their difference is a few units, so the
 * subtraction keeps five significant digits, and summed over a million cells
 * that is enough rounding to invent a second maximum -- which is what it did,
 * a spurious rise of 460 nats at 1e12. Stirling's form puts the difference
 * where it can be taken exactly:
 *
 *     (x - 1/2) log1p(n/x) + n log(x + n) - n + S(x + n) - S(x)
 *
 * with S the tail of the series. Below x = 10 both arguments are shifted up
 * and the shift's product divided back out. `lgamma` is not used at all: it
 * writes `signgam`, a data race under OpenMP.
 */
static double stirling_tail(double y) {
    const double z = 1.0 / (y * y);
    return (1.0 / 12.0 - z * (1.0 / 360.0 - z * (1.0 / 1260.0
            - z * (1.0 / 1680.0 - z * (1.0 / 1188.0))))) / y;
}

static double ln_gamma_diff(double x, double n) {
    if (!(n > 0.0)) return 0.0;
    double shift = 0.0;
    if (x < 10.0) {
        double px = 1.0, pn = 1.0;
        while (x < 10.0) { px *= x; pn *= x + n; x += 1.0; }
        shift = log(px) - log(pn);
    }
    const double y = x + n;
    return (x - 0.5) * log1p(n / x) + n * log(y) - n
         + stirling_tail(y) - stirling_tail(x) + shift;
}

typedef struct {
    double   *row_n;          /* [n_rows]  row totals                   */
    double   *cell_n;         /* [n_cells] a positive count             */
    double   *cell_m;         /* [n_cells] its parent's probability     */
    uint64_t  n_rows, n_cells, cap_rows, cap_cells;
    /* The distinct row totals, and which of them each row has. See
     * `evidence_index_totals`. NULL until indexed, or if that ran out of
     * memory, and then every row's term is computed where it is needed. */
    double   *total;          /* [n_totals] in order of first appearance */
    uint32_t *row_total;      /* [n_rows]  index into `total`            */
    uint32_t  n_totals;
    /* The distinct (count, parent's probability) pairs, and which of them
     * each cell is. See `evidence_index_pairs`. NULL on the same terms. */
    double   *pair_n;         /* [n_pairs] in order of first appearance  */
    double   *pair_m;         /* [n_pairs]                               */
    uint32_t *cell_pair;      /* [n_cells] index into the pairs          */
    uint32_t  n_pairs;
    /* What one evaluation writes, held for all of them (`evidence_prepare`):
     * each distinct total's term, each distinct pair's, and the chunk sums.
     * `term` exists exactly when the totals are indexed and `pair_term` when
     * the pairs are; without `part` an evaluation allocates its own. */
    double   *term;           /* [n_totals] */
    double   *pair_term;      /* [n_pairs]  */
    double   *part;           /* [chunks]   */
} Evidence;

static void evidence_free(Evidence *e) {
    free(e->row_n); free(e->cell_n); free(e->cell_m);
    free(e->total); free(e->row_total);
    free(e->pair_n); free(e->pair_m); free(e->cell_pair);
    free(e->term); free(e->pair_term); free(e->part);
    memset(e, 0, sizeof *e);
}

/**
 * Find the distinct row totals, once the rows are all in.
 *
 * A row's term of the evidence, `lnG(a) - lnG(n + a)`, depends on the row
 * only through its total `n`, and the totals repeat: a donor's top level is
 * 280 thousand rows over 1,700 different totals, most of them 1, 2 or 3. The
 * strength is fitted by evaluating the evidence about ninety times, and each
 * evaluation computed the term again for every row.
 *
 * With this index an evaluation computes it once per distinct total and reads
 * it back for each row. What a row adds is the same double it added before --
 * the same function of the same two numbers -- and the rows are still summed
 * in their own order, so the evidence, the strength fitted to it and every
 * table after it are unchanged to the bit.
 *
 * Totals are matched by their bytes. Open addressing; an optimisation only,
 * so running out of memory leaves the index absent and nothing else changed.
 */
static bool g_share_row_terms = true;
void beam_finalize_share_row_terms(bool share) { g_share_row_terms = share; }

/* How many terms of the evidence the fit has computed: one `ln_gamma_diff`
 * each. Added to once per evaluation, so the count costs the fit nothing. */
static unsigned long long g_fit_terms = 0;
unsigned long long beam_finalize_fit_terms(void) { return g_fit_terms; }
static unsigned long long g_fit_evaluations, g_fast_searches, g_fast_fallbacks;
void beam_finalize_fit_terms_reset(void) {
    g_fit_terms = 0;
    g_fit_evaluations = 0;
    g_fast_searches = 0;
    g_fast_fallbacks = 0;
}
static void fit_terms_note(uint64_t n) {
#ifdef _OPENMP
    #pragma omp atomic
#endif
    g_fit_terms += n;
}

/* And how often it has evaluated the evidence, how many levels the fast
 * search has fitted, and how many of those it handed back to the standard
 * one. For the tests that hold the fast search to what it promises. */
unsigned long long beam_finalize_fit_evaluations(void) { return g_fit_evaluations; }
unsigned long long beam_finalize_fast_searches(void) { return g_fast_searches; }
unsigned long long beam_finalize_fast_fallbacks(void) { return g_fast_fallbacks; }
static void fit_count(unsigned long long *counter) {
#ifdef _OPENMP
    #pragma omp atomic
#endif
    *counter += 1ull;
}

static void evidence_index_totals(Evidence *e) {
    free(e->total); free(e->row_total); free(e->term);
    e->total = NULL; e->row_total = NULL; e->term = NULL; e->n_totals = 0;
    if (!g_share_row_terms) return;
    if (e->n_rows < 2u || e->n_rows > UINT32_MAX / 4u) return;

    size_t slots = 1u;
    while (slots < (size_t)e->n_rows * 2u) slots <<= 1;
    uint32_t *ht = (uint32_t *)malloc(slots * sizeof *ht);
    uint32_t *of = (uint32_t *)malloc((size_t)e->n_rows * sizeof *of);
    double *total = (double *)malloc((size_t)e->n_rows * sizeof *total);
    if (!ht || !of || !total) { free(ht); free(of); free(total); return; }
    memset(ht, 0xFF, slots * sizeof *ht);

    uint32_t n = 0;
    for (uint64_t i = 0; i < e->n_rows; ++i) {
        uint64_t bits;
        memcpy(&bits, &e->row_n[i], sizeof bits);
        bits ^= bits >> 33; bits *= 0xff51afd7ed558ccdULL; bits ^= bits >> 33;
        size_t j = (size_t)bits & (slots - 1u);
        for (;;) {
            const uint32_t held = ht[j];
            if (held == UINT32_MAX) {
                total[n] = e->row_n[i];
                ht[j] = n;
                of[i] = n++;
                break;
            }
            if (memcmp(&total[held], &e->row_n[i], sizeof(double)) == 0) {
                of[i] = held;
                break;
            }
            j = (j + 1u) & (slots - 1u);
        }
    }
    free(ht);
    /* Where an evaluation writes each total's term. Taken here, once, and
     * not by the evaluation: there are about ninety of those per level. */
    double *term = (double *)malloc((size_t)n * sizeof *term);
    if (!term) { free(of); free(total); return; }
    double *fit = (double *)realloc(total, (size_t)n * sizeof *total);
    e->total = fit ? fit : total;
    e->row_total = of;
    e->term = term;
    e->n_totals = n;
}

/**
 * Find the distinct cells, once the rows are all in.
 *
 * A cell's term of the evidence, `lnG(n + a m) - lnG(a m)`, depends on the
 * cell only through its count `n` and its parent's probability `m`, and the
 * pairs repeat for the reason the totals do and one more: every context that
 * backs off to the same parent has that parent's `m`. A clonal family whose
 * sequences are each counted ten times is a few hundred cells over a few
 * dozen pairs, and the fit of such a family is where this is all of the
 * work -- a method that assigns clones builds thousands of them.
 *
 * As with the totals: an evaluation computes the term once per distinct pair
 * and reads it back for each cell. What a cell adds is the same double it
 * added before, and the cells are still summed in their own order, so
 * nothing after it can tell.
 *
 * Pairs are matched by their sixteen bytes. The table grows with the pairs
 * found and not with the cells, and past the first few thousand cells the
 * index is given up as soon as more than half the cells seen were new -- the
 * top level of a large corpus, where it would be a copy of the cells that
 * saves little. An optimisation only: given up, or out of memory, every
 * cell's term is computed where it is needed, as it was.
 */
static bool g_share_cell_terms = true;
void beam_finalize_share_cell_terms(bool share) { g_share_cell_terms = share; }

static inline size_t pair_slot(double n, double m, size_t mask) {
    uint64_t a, b;
    memcpy(&a, &n, sizeof a);
    memcpy(&b, &m, sizeof b);
    a ^= a >> 33; a *= 0xff51afd7ed558ccdULL; a ^= a >> 33;
    b ^= a;
    b ^= b >> 33; b *= 0xc4ceb9fe1a85ec53ULL; b ^= b >> 33;
    return (size_t)b & mask;
}

#define EVIDENCE_PAIR_SLOTS 256u     /* the table's first size */
#define EVIDENCE_PAIR_SAMPLE 4096u   /* cells seen before the index can be given up */

static void evidence_index_pairs(Evidence *e) {
    free(e->pair_n); free(e->pair_m); free(e->cell_pair); free(e->pair_term);
    e->pair_n = NULL; e->pair_m = NULL; e->cell_pair = NULL;
    e->pair_term = NULL; e->n_pairs = 0;
    if (!g_share_cell_terms) return;
    if (e->n_cells < 2u || e->n_cells > UINT32_MAX / 4u) return;

    size_t slots = EVIDENCE_PAIR_SLOTS, cap = EVIDENCE_PAIR_SLOTS / 2u;
    uint32_t *ht = (uint32_t *)malloc(slots * sizeof *ht);
    uint32_t *of = (uint32_t *)malloc((size_t)e->n_cells * sizeof *of);
    double *pn = (double *)malloc(cap * sizeof *pn);
    double *pm = (double *)malloc(cap * sizeof *pm);
    bool ok = ht && of && pn && pm;
    if (ok) memset(ht, 0xFF, slots * sizeof *ht);

    uint32_t n = 0;
    for (uint64_t i = 0; ok && i < e->n_cells; ++i) {
        const double cn = e->cell_n[i], cm = e->cell_m[i];
        size_t j = pair_slot(cn, cm, slots - 1u);
        for (;;) {
            const uint32_t held = ht[j];
            if (held == UINT32_MAX) break;
            if (memcmp(&pn[held], &cn, sizeof(double)) == 0
                && memcmp(&pm[held], &cm, sizeof(double)) == 0) break;
            j = (j + 1u) & (slots - 1u);
        }
        if (ht[j] != UINT32_MAX) { of[i] = ht[j]; continue; }
        if (n == cap) {
            /* Half full. Past the first few thousand cells, not worth going
             * on if most so far were new; otherwise twice the table, every
             * pair put back in its slot. */
            if (i >= EVIDENCE_PAIR_SAMPLE && (uint64_t)n * 2u > i) {
                ok = false;
                break;
            }
            const size_t wider = slots * 2u;
            uint32_t *ht2 = (uint32_t *)malloc(wider * sizeof *ht2);
            double *pn2 = (double *)realloc(pn, cap * 2u * sizeof *pn);
            if (pn2) pn = pn2;
            double *pm2 = (double *)realloc(pm, cap * 2u * sizeof *pm);
            if (pm2) pm = pm2;
            if (!ht2 || !pn2 || !pm2) { free(ht2); ok = false; break; }
            memset(ht2, 0xFF, wider * sizeof *ht2);
            for (uint32_t u = 0; u < n; ++u) {
                size_t q = pair_slot(pn[u], pm[u], wider - 1u);
                while (ht2[q] != UINT32_MAX) q = (q + 1u) & (wider - 1u);
                ht2[q] = u;
            }
            free(ht);
            ht = ht2; slots = wider; cap *= 2u;
            j = pair_slot(cn, cm, slots - 1u);
            while (ht[j] != UINT32_MAX) j = (j + 1u) & (slots - 1u);
        }
        pn[n] = cn; pm[n] = cm;
        ht[j] = n;
        of[i] = n++;
    }
    free(ht);
    /* Kept only if it spares an evaluation an eighth of its terms or more:
     * below that it is a second copy of the cells. */
    if (ok && (uint64_t)n * 8u > e->n_cells * 7u) ok = false;
    double *pair_term = ok ? (double *)malloc((size_t)n * sizeof *pair_term)
                           : NULL;
    if (!pair_term) { free(of); free(pn); free(pm); return; }
    e->pair_n = pn;
    e->pair_m = pm;
    e->cell_pair = of;
    e->pair_term = pair_term;
    e->n_pairs = n;
}

/* One observed row: its counts and, as logs, its parent's prediction. */
static bool evidence_add(Evidence *e, const double *counts, double tot,
                         const double *parent_log, uint32_t R) {
    if (e->n_rows == e->cap_rows) {
        const uint64_t cap = e->cap_rows ? 2u * e->cap_rows : 1024u;
        double *p = (double *)realloc(e->row_n, cap * sizeof(double));
        if (!p) return false;
        e->row_n = p; e->cap_rows = cap;
    }
    e->row_n[e->n_rows++] = tot;
    for (uint32_t x = 0; x < R; ++x) {
        if (!(counts[x] > 0.0)) continue;
        if (e->n_cells == e->cap_cells) {
            const uint64_t cap = e->cap_cells ? 2u * e->cap_cells : 4096u;
            double *a = (double *)realloc(e->cell_n, cap * sizeof(double));
            if (!a) return false;
            e->cell_n = a;
            double *b = (double *)realloc(e->cell_m, cap * sizeof(double));
            if (!b) return false;
            e->cell_m = b; e->cap_cells = cap;
        }
        e->cell_n[e->n_cells] = counts[x];
        e->cell_m[e->n_cells] = exp(parent_log[x]);
        e->n_cells++;
    }
    return true;
}

/*
 * The log evidence at strength `a`. Summed in fixed chunks, each chunk in
 * order and the chunk totals in order, so the value -- and with it the fitted
 * strength and every table after it -- does not depend on the thread count.
 *
 * Nor on whether a team was formed at all, which it is only where there is
 * work to share. An evaluation over a family of a few sequences is some
 * dozens of terms, and entering three parallel regions for them cost more
 * than the terms: a region is entered through the runtime even when its team
 * is one thread, so the small case is a loop with no pragma on it, not a
 * clause on the pragma. A term is the same function of the same two numbers
 * whichever thread computes it, and the chunks are added in order either way.
 */
#define EVIDENCE_CHUNK 65536u
#define EVIDENCE_TEAM_TERMS 4096u    /* fewer terms than this: no team */

/* Build what an evaluation needs and every evaluation can share: the indexes
 * of what repeats, and the arrays an evaluation writes. `many` says the
 * evidence will be evaluated many times, which is what the pairs' index is
 * worth building for; a single evaluation is not. */
static void evidence_prepare(Evidence *e, bool many) {
    evidence_index_totals(e);
    if (many) evidence_index_pairs(e);
    const uint64_t n_chunks = (e->n_rows + EVIDENCE_CHUNK - 1) / EVIDENCE_CHUNK
                            + (e->n_cells + EVIDENCE_CHUNK - 1) / EVIDENCE_CHUNK;
    free(e->part);
    e->part = (double *)malloc((size_t)(n_chunks ? n_chunks : 1u)
                               * sizeof(double));
}

/* One chunk's sum: of the rows' terms, or of the cells'. */
static inline double evidence_chunk(const Evidence *e, double a, uint64_t c,
                                    uint64_t n_rc) {
    const double *const term = e->term, *const pair_term = e->pair_term;
    double s = 0.0;
    if (c < n_rc) {
        const uint64_t lo = c * EVIDENCE_CHUNK;
        const uint64_t hi = lo + EVIDENCE_CHUNK < e->n_rows ? lo + EVIDENCE_CHUNK
                                                            : e->n_rows;
        if (term)
            for (uint64_t i = lo; i < hi; ++i) s -= term[e->row_total[i]];
        else
            for (uint64_t i = lo; i < hi; ++i)
                s -= ln_gamma_diff(a, e->row_n[i]);
    } else {
        const uint64_t lo = (c - n_rc) * EVIDENCE_CHUNK;
        const uint64_t hi = lo + EVIDENCE_CHUNK < e->n_cells ? lo + EVIDENCE_CHUNK
                                                             : e->n_cells;
        if (pair_term)
            for (uint64_t i = lo; i < hi; ++i) s += pair_term[e->cell_pair[i]];
        else
            for (uint64_t i = lo; i < hi; ++i)
                s += ln_gamma_diff(a * e->cell_m[i], e->cell_n[i]);
    }
    return s;
}

static double evidence_at(const Evidence *e, double a) {
    const uint64_t n_rc = (e->n_rows + EVIDENCE_CHUNK - 1) / EVIDENCE_CHUNK;
    const uint64_t n_cc = (e->n_cells + EVIDENCE_CHUNK - 1) / EVIDENCE_CHUNK;
    const uint64_t n_chunks = n_rc + n_cc;
    double *own = NULL, *part = e->part;
    if (!part) {
        own = part = (double *)malloc((size_t)(n_chunks ? n_chunks : 1u)
                                      * sizeof(double));
        if (!part) return NAN;
    }
#ifdef _OPENMP
    const bool wide = beam_threads() > 1;
#else
    const bool wide = false;
#endif

    /* Each distinct total's term and each distinct pair's, once. Without an
     * index a term is computed in the chunk loop, as it was. */
    double *const term = e->term, *const pair_term = e->pair_term;
    if (term && wide && e->n_totals >= EVIDENCE_TEAM_TERMS) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
        for (int64_t u = 0; u < (int64_t)e->n_totals; ++u)
            term[u] = ln_gamma_diff(a, e->total[u]);
    } else if (term) {
        for (uint32_t u = 0; u < e->n_totals; ++u)
            term[u] = ln_gamma_diff(a, e->total[u]);
    }
    if (pair_term && wide && e->n_pairs >= EVIDENCE_TEAM_TERMS) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(beam_threads())
#endif
        for (int64_t u = 0; u < (int64_t)e->n_pairs; ++u)
            pair_term[u] = ln_gamma_diff(a * e->pair_m[u], e->pair_n[u]);
    } else if (pair_term) {
        for (uint32_t u = 0; u < e->n_pairs; ++u)
            pair_term[u] = ln_gamma_diff(a * e->pair_m[u], e->pair_n[u]);
    }

    /* Two chunks are the rows' one and the cells' one, which no team can
     * split; more than two is where a team has chunks to hand out. */
    if (wide && n_chunks > 2u) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(beam_threads())
#endif
        for (int64_t c = 0; c < (int64_t)n_chunks; ++c)
            part[c] = evidence_chunk(e, a, (uint64_t)c, n_rc);
    } else {
        for (uint64_t c = 0; c < n_chunks; ++c)
            part[c] = evidence_chunk(e, a, c, n_rc);
    }
    fit_terms_note((term ? e->n_totals : e->n_rows)
                   + (pair_term ? e->n_pairs : e->n_cells));
    double total = 0.0;
    for (uint64_t c = 0; c < n_chunks; ++c) total += part[c];
    free(own);
    return total;
}

/*
 * The strength the evidence prefers, over [1e-3, 1e12], under a weak
 * hyperprior: log a ~ Normal(log 10, (ln 100)^2), two decades either way at
 * one standard deviation. What is maximised is the evidence plus that log
 * density -- the strength's own posterior mode, one level of Bayes further up.
 *
 * The hyperprior is there for the corpora the evidence says nothing about. A
 * row holding one observation has the same evidence at every strength, so a
 * single training sequence leaves the evidence flat and its maximum anywhere
 * (it landed on 3.9e11, a model that ignores its data); five copies of one
 * sequence drive it to the floor, the closed world again. Under the hyperprior
 * both fall back towards 10. Against real data it is invisible: on a donor
 * model the evidence moves by hundreds of nats across a decade, and the
 * hyperprior by a fraction of one.
 *
 * A grid first, a quarter of a decade apart, and golden section only inside
 * the best cell. The evidence is not unimodal: at the top level of a donor
 * model it peaks at 135, falls by 1,200 nats by 1e4 and then climbs back to a
 * plateau 1,054 below the peak as the counts stop mattering, and a golden
 * section started across all of that converged on the plateau. The grid finds
 * the right basin; the refinement is exact within it.
 */
#define ALPHA_FIT_LO    -6.907755278982137   /* ln 1e-3  */
#define ALPHA_FIT_HI    27.631021115928547   /* ln 1e12  */
#define ALPHA_FIT_STEP   0.5756462732485115  /* ln 10 / 4 */
#define ALPHA_FIT_TOL    1e-6
#define ALPHA_HYPER_MU   2.302585092994046   /* ln 10    */
#define ALPHA_HYPER_SD   4.605170185988092   /* ln 100   */

static double evidence_posterior(const Evidence *e, double log_a) {
    fit_count(&g_fit_evaluations);
    const double z = (log_a - ALPHA_HYPER_MU) / ALPHA_HYPER_SD;
    return evidence_at(e, exp(log_a)) - 0.5 * z * z;
}

static double evidence_argmax(const Evidence *e) {
    const int n_grid = (int)((ALPHA_FIT_HI - ALPHA_FIT_LO) / ALPHA_FIT_STEP + 0.5) + 1;
    int best = 0;
    double best_f = -INFINITY;
    for (int i = 0; i < n_grid; ++i) {
        const double f = evidence_posterior(e, ALPHA_FIT_LO + i * ALPHA_FIT_STEP);
        if (f > best_f) { best_f = f; best = i; }
    }
    double lo = ALPHA_FIT_LO + (best > 0 ? best - 1 : 0) * ALPHA_FIT_STEP;
    double hi = ALPHA_FIT_LO + (best < n_grid - 1 ? best + 1 : n_grid - 1) * ALPHA_FIT_STEP;
    const double g = 0.61803398874989484820;
    double c = hi - g * (hi - lo), d = lo + g * (hi - lo);
    double fc = evidence_posterior(e, c), fd = evidence_posterior(e, d);
    while (hi - lo > ALPHA_FIT_TOL) {
        if (fc > fd) { hi = d; d = c; fd = fc; c = hi - g * (hi - lo); fc = evidence_posterior(e, c); }
        else         { lo = c; c = d; fc = fd; d = lo + g * (hi - lo); fd = evidence_posterior(e, d); }
    }
    return exp(0.5 * (lo + hi));
}

/* ── The fast search ─────────────────────────────────────────── */

/*
 * The same quantity, maximised with about a third of the evaluations, for a
 * model that was asked to (`BEAM_FIT_FAST`; see beam/model.h for what it is
 * for and what it gives up). `evidence_argmax` above is the standard search
 * and is not a party to this: nothing here is read by it, and a level this
 * search does not trust is simply handed to it.
 *
 * Three steps.
 *
 * A grid a decade apart: every fourth point of the standard grid, so its
 * sixteen points are sixteen of the standard search's own.
 *
 * One peak, or the standard search. The best cell of a grid this coarse is
 * the place to look only if the values rise once and fall once. They did on
 * every level of every clonal family measured (240 of 240); the standard grid
 * is as fine as it is for the top level of a donor-scale model, where the
 * evidence has two. So the peaks are counted, and anything but exactly one --
 * two, or none because the top is flat or a value is not a number -- goes to
 * `evidence_argmax`, whose answer the level's strength then is, to the bit.
 *
 * Brent's method inside the two cells around the best point, to the standard
 * search's own tolerance. Golden section shrinks its bracket by a fixed
 * ratio and takes about thirty steps to get there; Brent fits a parabola
 * through its last three points and takes about ten on a function this
 * smooth, falling back to a golden step whenever the parabola would leave
 * the bracket or fail to shrink it. Written out below as in Brent's
 * `localmin` (1973), on the negated function.
 *
 * It keeps nothing between calls: the same evidence gives the same strength,
 * whatever was fitted before and however the model came to hold its counts.
 */
#define ALPHA_FAST_STRIDE 4          /* points of the standard grid per step */
#define ALPHA_FAST_MOST   32         /* more than the coarse grid can hold   */
#define ALPHA_FAST_STEPS  200        /* far beyond what Brent takes          */

uint32_t beam_fit_peaks(const double *values, uint32_t n) {
    uint32_t peaks = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const bool above_left  = i == 0u      || values[i] > values[i - 1u];
        const bool above_right = i + 1u == n  || values[i] > values[i + 1u];
        if (above_left && above_right) ++peaks;
    }
    return peaks;
}

static bool g_fast_always_falls_back = false;
void beam_finalize_fast_always_falls_back(bool always) {
    g_fast_always_falls_back = always;
}

static double evidence_argmax_fast(const Evidence *e) {
    fit_count(&g_fast_searches);
    const int n_grid = (int)((ALPHA_FIT_HI - ALPHA_FIT_LO) / ALPHA_FIT_STEP + 0.5) + 1;
    double f[ALPHA_FAST_MOST];
    int n = 0, best = 0;
    for (int i = 0; i < n_grid && n < ALPHA_FAST_MOST; i += ALPHA_FAST_STRIDE) {
        f[n] = evidence_posterior(e, ALPHA_FIT_LO + i * ALPHA_FIT_STEP);
        if (f[n] > f[best]) best = n;
        ++n;
    }
    if (g_fast_always_falls_back || beam_fit_peaks(f, (uint32_t)n) != 1u) {
        fit_count(&g_fast_fallbacks);
        return evidence_argmax(e);
    }
    const double cell = ALPHA_FAST_STRIDE * ALPHA_FIT_STEP;
    double a = ALPHA_FIT_LO + (best > 0 ? best - 1 : 0) * cell;
    double b = ALPHA_FIT_LO + (best < n - 1 ? best + 1 : n - 1) * cell;

    /* Brent's bounded minimisation of -f on [a, b]. `xf` is the best point
     * so far, `nfc` the next best and `fulc` the one before; `rat` is the
     * step being taken and `step` the one before the last. */
    const double sqrt_eps = 1.4901161193847656e-08;     /* sqrt(2^-52) */
    const double golden = 0.3819660112501051;           /* (3 - sqrt 5) / 2 */
    double xf = a + golden * (b - a), nfc = xf, fulc = xf;
    double rat = 0.0, step = 0.0;
    double fx = -evidence_posterior(e, xf), fnfc = fx, ffulc = fx;
    double xm = 0.5 * (a + b);
    double tol1 = sqrt_eps * fabs(xf) + ALPHA_FIT_TOL / 3.0, tol2 = 2.0 * tol1;
    for (int it = 0; it < ALPHA_FAST_STEPS
                     && fabs(xf - xm) > tol2 - 0.5 * (b - a); ++it) {
        bool take_golden = true;
        if (fabs(step) > tol1) {
            /* The parabola through the three points, if it is to be trusted. */
            double r = (xf - nfc) * (fx - ffulc);
            double q = (xf - fulc) * (fx - fnfc);
            double p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = fabs(q);
            r = step;
            step = rat;
            if (fabs(p) < fabs(0.5 * q * r) && p > q * (a - xf)
                && p < q * (b - xf)) {
                rat = p / q;
                const double x = xf + rat;
                if (x - a < tol2 || b - x < tol2)
                    rat = xm >= xf ? tol1 : -tol1;
                take_golden = false;
            }
        }
        if (take_golden) {
            step = xf >= xm ? a - xf : b - xf;
            rat = golden * step;
        }
        const double move = fabs(rat) >= tol1 ? rat : (rat >= 0.0 ? tol1 : -tol1);
        const double x = xf + move;
        const double fu = -evidence_posterior(e, x);
        if (fu <= fx) {
            if (x >= xf) a = xf; else b = xf;
            fulc = nfc; ffulc = fnfc;
            nfc = xf;   fnfc = fx;
            xf = x;     fx = fu;
        } else {
            if (x < xf) a = x; else b = x;
            if (fu <= fnfc || nfc == xf) {
                fulc = nfc; ffulc = fnfc;
                nfc = x;    fnfc = fu;
            } else if (fu <= ffulc || fulc == xf || fulc == nfc) {
                fulc = x;   ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * fabs(xf) + ALPHA_FIT_TOL / 3.0;
        tol2 = 2.0 * tol1;
    }
    return exp(xf);
}

/* The strength the evidence prefers, by the search this model uses. */
static double fit_argmax(const BeamModel *st, const Evidence *e) {
    return st->fit_mode == BEAM_FIT_FAST ? evidence_argmax_fast(e)
                                         : evidence_argmax(e);
}

/* Level k's observed rows of one direction, against parents built with the
 * strengths already fitted for the levels below it. */
static BeamError evidence_collect(BeamModel *st, BeamDir dir, uint32_t k,
                                  Evidence *e) {
    const uint32_t R = st->n_residues, nc = st->n_ctx;
    BeamSparseRows local;
    const BeamSparseRows *cnt = NULL;
    bool thawed = false;
    if (st->cfg.sparse && st->counts_frozen) {
        BeamError err = beam_model_thaw_count_table(st, dir, &local);
        if (err != BEAM_OK) return err;
        cnt = &local; thawed = true;
    }
    uint32_t *rows = NULL, n_rows = 0;
    BeamError err = BEAM_OK;
    if (st->cfg.sparse) err = list_top_rows(st, dir, cnt, &rows, &n_rows);
    HierScratch h;
    if (err == BEAM_OK) err = hier_scratch_alloc(&h, st);
    if (err != BEAM_OK) { free(rows); if (thawed) beam_sparse_destroy(&local); return err; }

    const uint32_t n_depth_rows = st->cfg.sparse ? n_rows : st->max_len * nc;
    for (uint32_t a = 0; a < n_depth_rows && err == BEAM_OK; ) {
        const uint32_t d = st->cfg.sparse ? rows[a] / nc : a / nc;
        uint32_t b = a;
        if (st->cfg.sparse) { while (b < n_rows && rows[b] / nc == d) ++b; }
        else b = a + nc;
        hier_scratch_clear(&h, st);
        for (uint32_t i = a; i < b; ++i) {
            uint32_t c;
            const double *counts = top_counts(st, dir, cnt,
                                              st->cfg.sparse ? rows[i] : i, &c);
            if (counts && row_total(counts, R) > 0.0)
                hier_accumulate(&h, st, c, counts);
        }
        hier_solve(&h, st, k);
        if (k < st->order) {
            for (uint32_t ck = 0; ck < st->lo_ctx[k] && err == BEAM_OK; ++ck) {
                const double tot = h.tot[k][ck];
                if (!(tot > 0.0)) continue;
                const double *par = k ? h.prob[k - 1]
                                        + (size_t)(ck % st->lo_ctx[k - 1]) * R
                                      : st->base_row;
                if (!evidence_add(e, h.cnt[k] + (size_t)ck * R, tot, par, R))
                    err = BEAM_EALLOC("the evidence of a prior level");
            }
        } else {
            for (uint32_t i = a; i < b && err == BEAM_OK; ++i) {
                uint32_t c;
                const double *counts = top_counts(st, dir, cnt,
                                                  st->cfg.sparse ? rows[i] : i, &c);
                if (!counts) continue;
                const double tot = row_total(counts, R);
                if (!(tot > 0.0)) continue;
                const double *par = h.prob[k - 1]
                                  + (size_t)(c % st->lo_ctx[k - 1]) * R;
                if (!evidence_add(e, counts, tot, par, R))
                    err = BEAM_EALLOC("the evidence of the top level");
            }
        }
        a = b;
    }
    hier_scratch_free(&h, st->order);
    free(rows);
    if (thawed) beam_sparse_destroy(&local);
    return err;
}

/* Fill in whichever strengths the caller left to the data. */
static BeamError estimate_prior(BeamModel *st) {
    if (st->cfg.alpha_auto) {
        for (uint32_t k = 0; k <= st->order; ++k) {
            /* A level pinned to its parent has no strength to estimate. */
            if (k == st->order && beam_top_is_parent(st)) continue;
            Evidence e;
            memset(&e, 0, sizeof e);
            BeamError err = BEAM_OK;
            for (uint32_t d = 0; d < BEAM_DIRS && err == BEAM_OK; ++d)
                err = evidence_collect(st, d, k, &e);
            if (err == BEAM_OK && e.n_rows == 0)
                err = BEAM_FAIL(BEAM_ERR_EMPTY_INPUT, "finalize: level %u of the "
                                "prior has no observed row to fit a strength "
                                "to", (unsigned)k);
            if (err == BEAM_OK) {
                evidence_prepare(&e, true);
                st->cfg.alpha[k] = fit_argmax(st, &e);
            }
            evidence_free(&e);
            if (err != BEAM_OK) return err;
        }
    }
    if (st->lengths_mode == BEAM_LENGTHS_OBSERVED) {
        /* The empirical prior has no strength to estimate. */
    } else if (st->cfg.alpha_length_auto
               && st->lengths_mode == BEAM_LENGTHS_LISTED) {
        /* The same one row, over the listed lengths: their counts against
         * the even distribution over them. */
        Evidence e;
        memset(&e, 0, sizeof e);
        double *lm = (double *)malloc(st->max_len * sizeof(double));
        double *cn = (double *)malloc(st->max_len * sizeof(double));
        if (!lm || !cn) { free(lm); free(cn);
            return BEAM_EALLOC("the length prior's evidence"); }
        uint32_t k = 0;
        double tot = 0.0;
        for (uint32_t L = 1; L < st->n_len_slots; ++L) {
            if (!beam_model_lists_length(st, L)) continue;
            cn[k++] = st->cnt_length[L];
            tot += st->cnt_length[L];
        }
        for (uint32_t j = 0; j < k; ++j) lm[j] = -log((double)k);
        const bool ok = evidence_add(&e, cn, tot, lm, k);
        free(lm); free(cn);
        if (!ok) { evidence_free(&e); return BEAM_EALLOC("the length prior's evidence"); }
        evidence_prepare(&e, true);
        st->cfg.alpha_length = fit_argmax(st, &e);
        evidence_free(&e);
    } else if (st->cfg.alpha_length_auto) {
        /* One row: the length histogram against the even distribution. */
        Evidence e;
        memset(&e, 0, sizeof e);
        double *lm = (double *)malloc(st->max_len * sizeof(double));
        if (!lm) return BEAM_EALLOC("the length prior's evidence");
        double tot = 0.0;
        for (uint32_t L = 1; L < st->n_len_slots; ++L) tot += st->cnt_length[L];
        for (uint32_t L = 0; L < st->max_len; ++L) lm[L] = -log((double)st->max_len);
        const bool ok = evidence_add(&e, st->cnt_length + 1, tot, lm, st->max_len);
        free(lm);
        if (!ok) { evidence_free(&e); return BEAM_EALLOC("the length prior's evidence"); }
        evidence_prepare(&e, true);
        st->cfg.alpha_length = fit_argmax(st, &e);
        evidence_free(&e);
    }
    return BEAM_OK;
}

/**
 * Build a complete set of log-probability tables into `st`, which must be a
 * shallow copy of the model carrying its dimensions and its COUNTS but with
 * every table pointer NULL.
 *
 * Nothing here touches the caller's model, which is the point: the tables it
 * already has stay readable and stay correct until a full replacement set
 * exists. See `beam_model_finalize` for why that matters.
 */
static BeamError finalize_tables(BeamModel *st) {
    bool ok = true;
    if (!st->cfg.sparse) {
        for (uint32_t d = 0; d < BEAM_DIRS && ok; ++d) {
            st->lp[d] = (double *)malloc(beam_n_table(st) * sizeof(double));
            ok = st->lp[d] != NULL;
        }
    }
    st->log_pi = (double *)malloc(st->n_len_slots * sizeof(double));
    st->log_z  = (double *)malloc(st->n_len_slots * sizeof(double));
    if (!ok || !st->log_pi || !st->log_z)
        return BEAM_FAIL(BEAM_ERR_ALLOC,
                        "finalize: out of memory allocating the "
                        "log-probability tables (%llu cells)",
                        (unsigned long long)beam_model_n_cells(st));

    /* Strengths the caller left to the data, before anything reads them. */
    {
        const BeamError pe = estimate_prior(st);
        if (pe != BEAM_OK) return pe;
    }

    /*
     * Length prior: the same Dirichlet smoothing as the tables, centred on the
     * even distribution over every length the model represents,
     *
     *     P(L) = (n_L + alpha_length / max_len) / (N + alpha_length),
     *
     * so a length the corpus never produced is improbable, not impossible.
     */
    double tot = 0.0;
    for (uint32_t L = 0; L < st->n_len_slots; ++L) tot += st->cnt_length[L];
    if (!(tot > 0.0))
        return BEAM_FAIL(BEAM_ERR_EMPTY_INPUT,
                        "finalize: the length histogram is empty, so there is "
                        "nothing to build a length prior from");
    if (st->lengths_mode == BEAM_LENGTHS_OBSERVED) {
        /* The empirical prior, n_L / N: the limit of the one above as its
         * strength goes to zero, and what a strength too small to add to a
         * count already gave. A length nothing was observed at gets log 0,
         * and so no partition function below. */
        st->log_pi[0] = -INFINITY;
        for (uint32_t L = 1; L < st->n_len_slots; ++L)
            st->log_pi[L] = log(st->cnt_length[L] / tot);
    } else if (st->lengths_mode == BEAM_LENGTHS_LISTED) {
        /* The same smoothing, centred on the even distribution over the
         * listed lengths; the rest have no mass. */
        uint32_t k = 0;
        for (uint32_t L = 1; L < st->n_len_slots; ++L) {
            if (beam_model_lists_length(st, L)) { ++k; continue; }
            if (st->cnt_length[L] > 0.0)
                return BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE,
                                "finalize: the counts hold sequences of "
                                "length %u, which is not one of the lengths "
                                "this model lists", (unsigned)L);
        }
        const double a = st->cfg.alpha_length;
        const double even = a / (double)k;
        st->log_pi[0] = -INFINITY;
        for (uint32_t L = 1; L < st->n_len_slots; ++L)
            st->log_pi[L] = beam_model_lists_length(st, L)
                          ? log((st->cnt_length[L] + even) / (tot + a))
                          : -INFINITY;
    } else {
        const double a = st->cfg.alpha_length;
        const double even = a / (double)st->max_len;
        st->log_pi[0] = -INFINITY;
        for (uint32_t L = 1; L < st->n_len_slots; ++L)
            st->log_pi[L] = log((st->cnt_length[L] + even) / (tot + a));
    }

    /* Every cell of every level is positive: each is a blend with a parent
     * whose cells are positive, down to the uniform row. */
    st->tables_all_finite = true;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        st->top_rows[d] = 0u;
        BeamError e = st->cfg.sparse
                   ? finalize_sparse_direction(st, d)
                   : finalize_dense_direction(st, d);
        if (e != BEAM_OK)
            return BEAM_FAIL(e, "finalize: smoothing the %s tables failed",
                            d == BEAM_FWD ? "N-anchored" : "C-anchored");
    }

    /* Partition functions last: they read the finished tables. */
    st->finalized = true;         /* beam_compute_log_z reads the tables */
    {
        uint32_t *work = (uint32_t *)malloc((size_t)st->n_len_slots
                                            * sizeof(uint32_t));
        if (!work) return BEAM_EALLOC("the per-length work list");
        uint32_t nw = 0;
        /* Longest first: these are independent dynamic programs whose cost
         * grows with the length, and the longest one handed out last is the
         * one every other thread ends up waiting for. */
        for (uint32_t L = st->n_len_slots; L-- > 1; ) {
            if (isfinite(st->log_pi[L])) work[nw++] = L;
            else st->log_z[L] = -INFINITY;
        }
        st->log_z[0] = -INFINITY;

        /* Every length's partition function, by the driver every caller
         * that needs them all shares (dp/partition.c). */
        const BeamError ze = beam_partition_functions(st, work, nw, st->log_z,
                                                      "finalize");
        free(work);
        if (ze != BEAM_OK) return ze;
    }

    /*
     * Restrict the length prior to lengths that actually have a partition
     * function, and renormalise.
     *
     * A length whose trellis has no path would otherwise keep its prior mass
     * while contributing nothing, so `sum_s P(s)` would silently stop being a
     * probability and every downstream identity (the Mellin transform at
     * q = 1, the generated spectrum, the entropy) would be wrong by exactly
     * the missing mass. With every cell positive this is a no-op, which is
     * the point: it costs one pass and removes a whole class of silent error.
     */
    double live = 0.0;
    for (uint32_t L = 1; L < st->n_len_slots; ++L)
        if (isfinite(st->log_pi[L]) && isfinite(st->log_z[L]))
            live += exp(st->log_pi[L]);
    if (!(live > 0.0))
        return BEAM_FAIL(BEAM_ERR_NO_LIVE_PATHS,
                        "finalize: no length has a finite partition function, "
                        "so the model can generate nothing");
    const double shift = log(live);
    for (uint32_t L = 0; L < st->n_len_slots; ++L) {
        if (L >= 1 && isfinite(st->log_pi[L]) && isfinite(st->log_z[L]))
            st->log_pi[L] -= shift;
        else
            st->log_pi[L] = -INFINITY;
    }
    return BEAM_OK;
}

/**
 * Smooth the counts into log-probability tables.
 *
 * The new tables are built in full before the old ones are released, so a
 * finalize that fails leaves the model exactly as it was rather than stripped
 * of its tables with `finalized` clear — a state in which `log_pseq` silently
 * returns -inf and every analytic entry point errors. That mattered most on
 * the path this exists for: `subtract` followed by `finalize`, where the
 * counts are already the only copy.
 *
 * The cost is that peak resident memory during a finalize holds two table
 * sets rather than one. See `beam_model_memory_bytes()` for the figure.
 *
 * NOT safe to call while another thread is reading the model. Building before
 * freeing removes the long window in which the tables were absent, but the
 * commit below is a run of ordinary pointer stores followed by a free, so a
 * concurrent reader can still observe a half-installed table set or a pointer
 * that has just been released. Callers that release the GIL must serialise
 * this against every reader.
 */
static BeamError finalize_body(BeamModel *m) {
    if (!m) return BEAM_FAIL(BEAM_ERR_NULL_ARG, "finalize: model must not be NULL");
    /* The live cache is a projection of the finalized tables; anything
     * that changes the counts or rebuilds the tables makes it a record of
     * a model that no longer exists. Dropped BEFORE the change, so a
     * failure part-way through cannot leave a stale one behind. */
    beam_live_cache_drop(m);
    if (m->compacted)
        return BEAM_FAIL(BEAM_ERR_NOT_BUILT,
                        "finalize: the model is compacted, so its counts are "
                        "gone and it cannot be re-finalized");
    /* Re-finalizing reads the counts, so restore the mutable form first.
     * A no-op on the first finalize, which is the only one most models see. */
    {
        /* Left frozen when `finalize_sparse_direction` will expand one table
         * at a time; expanding both here is what made the peak 2.4x the
         * finished model. */
        if (!m->cfg.sparse) {
            const BeamError thaw = beam_model_thaw_counts(m);
            if (thaw != BEAM_OK) return thaw;
        }
    }
    if (m->n_observed == 0)
        return BEAM_FAIL(BEAM_ERR_EMPTY_INPUT,
                        "finalize: no usable sequence was observed (%llu were "
                        "skipped)", (unsigned long long)m->n_skipped);

    /* Dimensions and counts are shared with `m`; the tables are not. */
    BeamModel st = *m;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        st.lp[d] = NULL;
        memset(&st.sp_lp[d], 0, sizeof(st.sp_lp[d]));
        memset(st.sp_lo[d], 0, sizeof(st.sp_lo[d]));
    }
    st.log_pi = NULL; st.log_z = NULL; st.finalized = false;

    BeamError err = finalize_tables(&st);
    if (err != BEAM_OK) { beam_free_tables(&st); return err; }

    /* Commit: install the new set, then release the old one. */
    BeamModel prev = *m;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
        m->lp[d] = st.lp[d];
        m->sp_lp[d] = st.sp_lp[d];
        memcpy(m->sp_lo[d], st.sp_lo[d], sizeof(st.sp_lo[d]));
    }
    m->log_pi = st.log_pi;
    m->log_z  = st.log_z;
    m->cfg    = st.cfg;              /* the strengths finalize estimated */
    m->tables_all_finite = st.tables_all_finite;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) m->top_rows[d] = st.top_rows[d];
    m->finalized = true;
    beam_free_tables(&prev);
    /* Keep growth slack while a builder is ingesting repeated batches; doing
     * an exact shrink after every observe/add would recopy all accumulated
     * rows and turn one-row streaming into quadratic work. Finalization is
     * the natural once-per-snapshot boundary at which to release that slack. */
    if (m->cfg.sparse) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            beam_sparse_shrink(&m->sp_cnt[d]);
        }
    }

    /*
     * Observation is over, so the counts move to the shape their remaining
     * consumers actually want: sorted, no directory, cells that are zero
     * costing a bit rather than eight bytes. Measured 16.4x smaller on a
     * 197,139-sequence repertoire.
     *
     * Failing to freeze is not a reason to fail the finalize. The tables are
     * built and correct at this point, and the mutable counts are a valid
     * thing to keep carrying -- it is exactly what every model did before.
     * So the error is cleared and the model keeps the larger form.
     */
    if (beam_model_freeze_counts(m) != BEAM_OK) beam_clear_error();

    /*
     * Release the mutable count tables when the frozen ones are authoritative.
     *
     * Nothing wrote them on the path above -- each table was expanded into a
     * local and destroyed with it -- but the loader allocates their
     * directories, four bytes per dense row whether or not a row exists, and
     * `beam_model_freeze_counts` returns early on an already-frozen model
     * rather than clearing them. That left 42,007,896 B of empty directory on
     * the foundation, which is exactly what the thaw-then-freeze cycle used to
     * dispose of as a side effect. Zeroed is the state that cycle left them
     * in, and what `beam_model_thaw_counts` overwrites.
     */
    if (m->cfg.sparse && m->counts_frozen) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            beam_sparse_destroy(&m->sp_cnt[d]);
        }
    }
    return BEAM_OK;
}

/*
 * The public entry, which exists only to time the body. Aggregated across
 * re-finalizes, because re-finalizing is work the model has had done to it.
 */
BeamError beam_model_finalize(BeamModel *m) {
    const int64_t t0 = beam_now_nanos();
    const BeamError e = finalize_body(m);
    if (m) m->finalize_nanos += beam_now_nanos() - t0;
    return e;
}

/* ── The evidence, for a caller ──────────────────────────────── */

/* One row against an even prediction over `k` cells, at strength `a`: the
 * length histogram's term. Where `a / k` underflows it is the limit as the
 * strength vanishes -- a row with one occupied cell is predicted by the even
 * prior alone, and a row with several is infinitely unlikely. */
static BeamError length_row_evidence(const double *cnt, uint32_t k, double a,
                                     double *out) {
    double tot = 0.0;
    uint32_t occupied = 0;
    for (uint32_t j = 0; j < k; ++j)
        if (cnt[j] > 0.0) { tot += cnt[j]; ++occupied; }
    if (occupied == 0) { *out = 0.0; return BEAM_OK; }
    if (!(a / (double)k > 0.0)) {
        *out = occupied == 1 ? -log((double)k) : -INFINITY;
        return BEAM_OK;
    }
    Evidence e;
    memset(&e, 0, sizeof e);
    double *lm = (double *)malloc((size_t)k * sizeof(double));
    if (!lm) return BEAM_EALLOC("the length prior's evidence");
    for (uint32_t j = 0; j < k; ++j) lm[j] = -log((double)k);
    const bool ok = evidence_add(&e, cnt, tot, lm, k);
    free(lm);
    if (!ok) { evidence_free(&e); return BEAM_EALLOC("the length prior's evidence"); }
    *out = evidence_at(&e, a);
    evidence_free(&e);
    return isnan(*out) ? BEAM_EALLOC("the length prior's evidence") : BEAM_OK;
}

/*
 * What `estimate_prior` maximises, at any strengths: level by level, through
 * the functions it is fitted with. A level's evidence is collected on a
 * shallow copy of the model carrying the strengths asked for, because the
 * centres of level k are built from the strengths below it; nothing of the
 * model is written.
 */
BeamError beam_model_log_evidence(const BeamModel *m, const double *alpha,
                                  const double *alpha_length,
                                  double *out_levels, double *out_length) {
    if (!m || !out_levels || !out_length)
        return BEAM_ENULL(!m ? "model" : "output buffer");
    if (!m->finalized) return BEAM_ENOTBUILT();
    BeamModel st = *m;
    const bool pinned = beam_top_is_parent(m);
    for (uint32_t k = 0; alpha && k <= m->order; ++k) {
        if (pinned && k == m->order) continue;       /* not a strength */
        if (!(alpha[k] > 0.0) || !isfinite(alpha[k]))
            return BEAM_ERANGE("%s: alpha[%u] must be finite and positive, "
                               "got %g", __func__, (unsigned)k, alpha[k]);
        st.cfg.alpha[k] = alpha[k];
    }
    if (alpha_length && (!(*alpha_length > 0.0) || !isfinite(*alpha_length)))
        return BEAM_ERANGE("%s: alpha_length must be finite and positive, got "
                           "%g", __func__, *alpha_length);
    if (alpha_length && m->lengths_mode == BEAM_LENGTHS_OBSERVED)
        return BEAM_ERANGE("%s: this model takes the observed lengths as its "
                           "length prior, which has no strength and no "
                           "evidence", __func__);

    for (uint32_t k = 0; k <= m->order; ++k) {
        /* A level pinned to its parent is not part of the model. */
        if (pinned && k == m->order) { out_levels[k] = 0.0; continue; }
        Evidence e;
        memset(&e, 0, sizeof e);
        BeamError err = BEAM_OK;
        for (uint32_t d = 0; d < BEAM_DIRS && err == BEAM_OK; ++d)
            err = evidence_collect(&st, d, k, &e);
        if (err == BEAM_OK) {
            evidence_prepare(&e, false);
            out_levels[k] = evidence_at(&e, st.cfg.alpha[k]);
            if (isnan(out_levels[k]))
                err = BEAM_EALLOC("the evidence of a prior level");
        }
        evidence_free(&e);
        if (err != BEAM_OK) return err;
    }

    *out_length = 0.0;
    if (m->lengths_mode == BEAM_LENGTHS_OBSERVED) return BEAM_OK;
    const double a = alpha_length ? *alpha_length : m->cfg.alpha_length;
    if (m->lengths_mode == BEAM_LENGTHS_LISTED) {
        double *cn = (double *)malloc(m->max_len * sizeof(double));
        if (!cn) return BEAM_EALLOC("the length prior's evidence");
        uint32_t k = 0;
        for (uint32_t L = 1; L < m->n_len_slots; ++L)
            if (beam_model_lists_length(m, L)) cn[k++] = m->cnt_length[L];
        const BeamError err = length_row_evidence(cn, k, a, out_length);
        free(cn);
        return err;
    }
    return length_row_evidence(m->cnt_length + 1, m->max_len, a, out_length);
}
