/**
 * @file test_model.c
 * @brief Tests for BEAM — Ensemble of Dual Graph Experts.
 *
 * The checks that carry weight here are the ones that would fail if the two
 * anchors were confused with each other:
 *
 *   - the context packings are asserted against hand-computed indices, in both
 *     directions, because swapping them yields a model that trains, scores and
 *     normalises perfectly while being wrong. Reading the DAG state forwards
 *     instead of backwards leaves every other test in this file green;
 *   - the direct scorer and the DAG's own edge weights are required to agree,
 *     because otherwise the analytics would describe a different model from
 *     the one being scored;
 *   - the partition function is checked by exhaustive enumeration, which is
 *     the only test here that cannot be passed by accident.
 *
 * Every model here carries the hierarchical prior, so every string over the
 * alphabet up to `max_length` has positive probability. The enumerations
 * therefore run over the WHOLE alphabet at every length the model admits,
 * which is why their fixtures stop at length 3 for amino acids.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"
#include "beam/mixture.h"
#include "beam/crc32c.h"
#include "beam/crc32c.h"

/*
 * The context packings and the DAG's edge weights are internal, and they are
 * exactly the things this file exists to pin down: a swapped packing produces
 * a model that trains, normalises and scores perfectly while being wrong, and
 * no public entry point can distinguish it. Reaching into the implementation
 * header is the price of testing them at all.
 */
#include "../../src/native/internal/beam/internal.h"
/* The config validator and its sentence, which internal.h does not pull in. */
#include "beam/model_build.h"


#include "test_utils.h"

#define A   BEAM_AA_RADIX
#define R   BEAM_AA_RESIDUES
#define NON BEAM_AA_NONE

/* ── A small, CDR3-shaped training corpus ────────────────────── */

#define N_TRAIN 12
static const char *TRAIN[N_TRAIN] = {
    "CASSLGEQYF",  "CASSLGEQFF",  "CASSQGEQYF",  "CASSPGEQYF",
    "CASSLAEQYF",  "CASSLGETQYF", "CASSVGEQYF",  "CASSLGNTIYF",
    "CASSLREQYF",  "CASSLGEQYFF", "CASSDGEQYF",  "CASSLGEQY",
};
static const double WEIGHT[N_TRAIN] = {
    50, 30, 20, 15, 12, 25, 18, 22, 9, 7, 11, 6
};

/** True when the thread-local error context carries a non-empty message. */
static bool beam_model_error_is_reported(void) {
    return beam_error_message()[0] != '\0';
}

/* ── Injected allocation failure ─────────────────────────────── */

/*
 * `finalize` builds a complete replacement table set before releasing the one
 * the model already has, so that a failure part-way through leaves a model
 * that still scores rather than one stripped of its tables with `finalized`
 * clear. That is the whole reason the function is shaped the way it is, and
 * nothing exercises it: allocation does not fail on a machine with 125 GB free.
 *
 * The link line wraps `malloc` (see the Makefile) so a test can arm the Nth
 * call to fail. The wrapper is inert until armed, so every other test in this
 * binary allocates normally.
 */
void *__real_malloc(size_t n);
static long g_alloc_fail_at = -1;      /* -1 = never fail */
static long g_alloc_refused = 0;       /* how many calls it has failed */
static bool g_alloc_counting = false;  /* sum what is asked for, when set */
static unsigned long long g_alloc_asked = 0;
static unsigned long long g_alloc_calls = 0;   /* and how many times */

void *__wrap_malloc(size_t n) {
    if (g_alloc_counting) { g_alloc_asked += n; g_alloc_calls++; }
    if (g_alloc_fail_at >= 0) {
        if (g_alloc_fail_at == 0) { g_alloc_refused++; return NULL; }
        g_alloc_fail_at--;
    }
    return __real_malloc(n);
}

static BeamModel *build(uint8_t order, uint8_t max_length) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = order;
    cfg.max_length = max_length;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* Three sequences at order 2 and length 6. Small enough to hold densely,
 * for the tests that compare the two storage layouts, and cheap to sweep, for
 * the analytic identities: under the prior every analytic walks every state
 * at every length, and an identity does not need more states to hold. */
static const char *SMALL_TRAIN[] = { "CASSF", "CASSY", "CTTGW" };

static BeamModel *build_small(bool sparse) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 2;
    cfg.max_length = 6;
    cfg.sparse = sparse;

    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, SMALL_TRAIN, NULL, 3) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static const char AMINO[] = "ACDEFGHIKLMNPQRSTVWY";

/**
 * Score every string of length 1..`max_len` over `letters`, which under the
 * hierarchical prior is the model's whole support.
 *
 * Returns the scores in odometer order, shortest length first, and fills
 * `*n` and, if asked, each string's length. The caller frees both. The
 * enumerations below all go through this, so none of them can quietly
 * enumerate a letter pool instead of the alphabet.
 */
static double *score_every_string(const BeamModel *m, const char *letters,
                                  uint32_t max_len, uint32_t *n,
                                  uint8_t **lens) {
    const uint32_t nl = (uint32_t)strlen(letters);
    uint64_t total = 0, per = 1;
    for (uint32_t L = 1; L <= max_len; ++L) { per *= nl; total += per; }
    double *lp = (double *)malloc((size_t)total * sizeof(double));
    uint8_t *ln = (uint8_t *)malloc((size_t)total);
    if (!lp || !ln) { free(lp); free(ln); *n = 0; return NULL; }

    char buf[16];
    uint32_t idx[16];
    uint64_t k = 0;
    for (uint32_t L = 1; L <= max_len; ++L) {
        for (uint32_t i = 0; i < L; ++i) idx[i] = 0u;
        buf[L] = '\0';
        for (;;) {
            for (uint32_t i = 0; i < L; ++i) buf[i] = letters[idx[i]];
            ln[k] = (uint8_t)L;
            lp[k++] = beam_model_log_pseq(m, buf);
            uint32_t j = L;
            while (j > 0u && ++idx[j - 1u] == nl) idx[--j] = 0u;
            if (j == 0u) break;
        }
    }
    *n = (uint32_t)k;
    if (lens) *lens = ln; else free(ln);
    return lp;
}

/* A model of `seqs` at the given shape, with the prior at its defaults. */
static BeamModel *build_tiny(uint8_t order, uint8_t max_length,
                             const char *const *seqs, const double *w,
                             uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = order;
    cfg.max_length = max_length;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs, w, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* ── Configuration ───────────────────────────────────────────── */

static void test_defaults_are_the_measured_ones(void) {
    BeamModelConfig c;
    beam_model_config_default(&c);
    ASSERT_MSG(c.order == 4, "default order should be 4");
    ASSERT_MSG(c.weight_forward == c.weight_backward,
               "the two anchors are weighted equally by default");
    /* Dense costs gigabytes at order 4 and holds the same model bit for bit,
     * so the C default matches the Python one rather than the layout that
     * only equivalence checks want. */
    ASSERT_MSG(c.sparse, "the C default stores rows sparsely");
    /* Every level of the prior is filled, including the ones past `order`,
     * so raising the order of a default config never leaves a level at the
     * zero that would bring the closed world back. */
    for (uint32_t k = 0; k <= BEAM_MAX_ORDER; ++k)
        ASSERT_MSG(c.alpha[k] == 10.0, "every prior level defaults to 10");
    ASSERT_MSG(c.alpha_length == 10.0, "the length prior defaults to 10");
    PASS();
}

static void test_provenance_is_recorded_and_aggregated(void) {
    /* Three facts a finished model cannot recompute about itself. The build
     * time has to AGGREGATE: a model observed in chunks must report what the
     * whole build cost, not what the last chunk did. */
    const char *s[] = {"CASSLGEQYF", "CASSQDTQYF", "CASSLGTEAFF"};
    double w[] = {3.0, 1.0, 2.0};
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.max_length = 12u; c.order = 3u;
    BeamModel *m = beam_model_new(&c);
    ASSERT_MSG(m != NULL, "model did not build");

    int64_t created = 0, obs0 = 0, fin0 = 0;
    ASSERT_MSG(beam_model_provenance(m, &created, &obs0, &fin0) == BEAM_OK,
               "provenance");
    ASSERT_MSG(created > 1600000000, "a creation stamp from this century");
    ASSERT_MSG(fin0 == 0, "nothing has been finalized yet");

    ASSERT_MSG(beam_model_observe(m, s, w, 3u) == BEAM_OK, "observe");
    int64_t obs1 = 0;
    beam_model_provenance(m, NULL, &obs1, NULL);
    ASSERT_MSG(beam_model_observe(m, s, w, 3u) == BEAM_OK, "observe again");
    int64_t obs2 = 0;
    beam_model_provenance(m, NULL, &obs2, NULL);
    ASSERT_MSG(obs2 >= obs1, "a second observe cannot shrink the total");

    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalize");
    int64_t created2 = 0, fin1 = 0;
    beam_model_provenance(m, &created2, NULL, &fin1);
    ASSERT_MSG(created2 == created, "the creation stamp does not move");
    ASSERT_MSG(fin1 > 0, "finalizing was timed");

    /* NULL means "do not want it", not "no answer". */
    ASSERT_MSG(beam_model_provenance(m, NULL, NULL, NULL) == BEAM_OK,
               "every output is optional");

    /*
     * A round trip returns all three unchanged -- INCLUDING the finalize
     * total, which is the part that is easy to get wrong.
     *
     * A file stores counts rather than finalized tables, so every load
     * rebuilds them. Charging that rebuild to the model made the reported
     * build time rise each time the model was opened, and stay risen once
     * such a model was saved again: the foundation model would accrue a
     * load's finalize per session for ever. So the load's own finalize is
     * not counted, while one the caller asks for still is.
     */
    const char *path = "/tmp/beam_provenance_rt.beam";
    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save");
    BeamModel *back = beam_model_load(path);
    remove(path);
    ASSERT_MSG(back != NULL, "load");
    int64_t created3 = 0, obs3 = 0, fin3 = 0;
    beam_model_provenance(back, &created3, &obs3, &fin3);
    ASSERT_MSG(created3 == created, "a loaded model was built when it was built");
    ASSERT_MSG(obs3 == obs2, "observing is not redone by a load");
    ASSERT_MSG(fin3 == fin1, "a load's own finalize is not charged");

    /* And the exclusion does not widen into "finalize is never timed". */
    ASSERT_MSG(beam_model_finalize(back) == BEAM_OK, "explicit re-finalize");
    int64_t fin4 = 0;
    beam_model_provenance(back, NULL, NULL, &fin4);
    ASSERT_MSG(fin4 > fin3, "a finalize the caller asks for is still timed");

    beam_model_destroy(back);
    beam_model_destroy(m);
    PASS();
}

/**
 * Occupancy is read from the COUNTS, in both storage layouts.
 *
 * Under the hierarchical prior every finalized cell is positive, so a reading
 * of the finalized tables saturates: a three-sequence model would report
 * every row and every cell as reached while `n_nonzero_cells` beside it said
 * thirty. That is the defect this identity caught when the add-one of the old
 * open world first made every cell finite, and the prior makes it the only
 * world there is. The two layouts keep their counts in different structures
 * (a flat block, and sparse rows frozen at finalize), so both are asked.
 */
static void check_depth_occupancy(bool sparse) {
    const char *s[] = {"CASSLGEQYF", "CASSQDTQYF", "CASSLGTEAFF"};
    double w[] = {3.0, 1.0, 2.0};
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.max_length = 12u; c.order = 3u;
    c.sparse = sparse;
    BeamModel *m = beam_model_new(&c);
    ASSERT_MSG(m != NULL, "model did not build");

    uint64_t rows[2u * 12u], cells[2u * 12u];
    ASSERT_MSG(beam_model_depth_occupancy(m, rows, cells) == BEAM_ERR_NOT_BUILT,
               "an unfinalized model has no tables to count");

    ASSERT_MSG(beam_model_observe(m, s, w, 3u) == BEAM_OK, "observe");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalize");
    ASSERT_MSG(beam_model_depth_occupancy(m, rows, cells) == BEAM_OK,
               "depth occupancy");

    uint64_t tr = 0, tc = 0;
    for (uint32_t i = 0; i < 2u * 12u; ++i) {
        tr += rows[i];
        tc += cells[i];
        ASSERT_MSG(cells[i] >= rows[i],
                   "an occupied row holds at least one live cell");
        ASSERT_MSG(cells[i] <= rows[i] * 20u,
                   "and at most one per residue");
    }
    ASSERT_MSG(tc == beam_model_n_nonzero_cells(m),
               "the per-depth cells must sum to n_nonzero_cells exactly");
    ASSERT_MSG(tr > 0, "the model observed something");
    /* Three short sequences cannot reach a meaningful share of a 21^3 table,
     * so a reading that saturated would be caught here even if the identity
     * above were somehow satisfied. */
    ASSERT_MSG(tc < (uint64_t)beam_count_n_rows(m) * 20u / 100u,
               "a three-sequence model cannot have reached the table");

    /* No sequence is longer than max_length, so the deepest depth a
     * length-12 model can reach is 11 and slot 11 of each direction is the
     * last that may be occupied. */
    ASSERT_MSG(rows[11u] <= tr && rows[12u + 11u] <= tr, "in range");

    beam_model_destroy(m);
}

static void test_log_z_splits_across_its_layers(void) {
    /*
     * `log Z(L)` is a forward sum over the trellis, and a forward sum
     * factorises by layer. What this pins is that the factorisation is EXACT
     * rather than approximate: the last running mass IS `log Z(L)` to the
     * bit, so a caller distributing `-log Z(L)` over positions takes the
     * trellis's own split instead of choosing one.
     *
     * The even split it replaces is not a small correction. On the fixture
     * below, at length 8 the last layer carries 12.0 of the 20.2 nats of
     * `-log Z` and the first three carry under 0.1 each, where `1/L` would
     * have put 2.5 on every one. Shares can even be of the other sign: a
     * layer can raise the running mass that an earlier one lowered.
     */
    const char *s[] = {"CASSLGEQYF", "CASSQDTQYF", "CASSLGTEAFF",
                       "CASSPGTGFF", "CASRDTQYF", "CASSLGEQYW"};
    double w[] = {40.0, 25.0, 18.0, 15.0, 12.0, 10.0};
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.order = 3u; c.max_length = 12u;
    BeamModel *m = beam_model_new(&c);
    ASSERT_MSG(m != NULL, "model did not allocate");
    ASSERT_MSG(beam_model_observe(m, s, w, 6u) == BEAM_OK, "observe");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalize");

    double lm[12];
    ASSERT_MSG(beam_model_log_partition_by_layer(m, 0u, lm) != BEAM_OK,
               "length 0 has no layers and must be refused");
    ASSERT_MSG(beam_model_log_partition_by_layer(m, 99u, lm) != BEAM_OK,
               "a length past the model must be refused");
    ASSERT_MSG(beam_model_log_partition_by_layer(m, 10u, NULL) != BEAM_OK,
               "a NULL destination must be refused");

    uint32_t checked = 0, uneven = 0;
    for (uint32_t L = 8; L <= 11; ++L) {
        ASSERT_MSG(beam_model_log_partition_by_layer(m, L, lm) == BEAM_OK,
                   "per-layer partition");
        const double z = beam_model_log_partition(m, L);
        ASSERT_MSG(isfinite(z), "every length has a finite partition function");
        /* The telescoping end point, bit for bit. */
        ASSERT_MSG(lm[L - 1u] == z,
                   "the last running mass must BE log Z, not approximate it");
        /* Differencing recovers it to rounding over L terms. */
        double sum = 0.0, prev = 0.0, biggest = 0.0;
        for (uint32_t i = 0; i < L; ++i) {
            const double d = lm[i] - prev;
            prev = lm[i];
            sum += d;
            if (fabs(d) > biggest) biggest = fabs(d);
        }
        ASSERT_MSG(fabs(sum - z) < 1e-12,
                   "the per-layer shares must sum back to log Z");
        /* And the split is NOT the even one it replaces. */
        if (biggest > 4.0 * fabs(z) / (double)L) uneven++;
        checked++;
    }
    ASSERT_MSG(checked == 4u, "every length was checked");
    ASSERT_MSG(uneven > 0u,
               "every layer carried an even share, so the split this exists "
               "to replace would have done just as well");
    beam_model_destroy(m);
    PASS();
}

/*
 * The same answer whichever way the counts are held.
 *
 * Frozen counts name their rows in one of two ways: a list of row ids when
 * few rows are occupied, a bitmap of the dense table otherwise. The models
 * above are three sequences and take the list. A production model takes the
 * bitmap, and its depth occupancy is read by walking that bitmap -- which
 * nothing here had ever done. So build a model dense enough to take it, ask
 * the frozen counts, thaw them, and ask again: the thawed table is read by a
 * different loop, and the two must agree at every depth in both directions.
 */
static void test_depth_occupancy_reads_a_bitmap_as_it_reads_thawed_counts(void) {
    enum { N = 120, W = 12 };
    static char buf[N][W + 1];
    const char *s[N];
    double w[N];
    const char aa[] = "ACDEFGHIKLMNPQRSTVWY";
    uint32_t x = 12345u;
    for (uint32_t i = 0; i < N; ++i) {
        x = x * 1664525u + 1013904223u;
        const uint32_t len = 4u + (x >> 16) % (W - 3u);
        for (uint32_t j = 0; j < len; ++j) {
            x = x * 1664525u + 1013904223u;
            buf[i][j] = aa[(x >> 16) % 20u];
        }
        buf[i][len] = '\0';
        s[i] = buf[i]; w[i] = 1.0 + (double)(i % 3u);
    }
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.max_length = W; c.order = 2u; c.sparse = true;
    BeamModel *m = beam_model_new(&c);
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(beam_model_observe(m, s, w, N) == BEAM_OK, "observe");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalize");

    ASSERT_MSG(m->counts_frozen, "finalize leaves the counts frozen");
    for (uint32_t d = 0; d < 2u; ++d) {
        const BeamFrozenCounts *f = beam_model_frozen_table(m, (BeamDir)d);
        ASSERT_MSG(f && f->row_id == NULL && f->present != NULL,
                   "this model was meant to be dense enough for the bitmap");
        ASSERT_MSG(f->n_rows > 64u,
                   "and to span more than one word of it");
    }

    uint64_t fr[2u * W], fc[2u * W], tr[2u * W], tc[2u * W];
    ASSERT_MSG(beam_model_depth_occupancy(m, fr, fc) == BEAM_OK,
               "depth occupancy from frozen counts");
    ASSERT_MSG(beam_model_thaw_counts(m) == BEAM_OK, "thaw");
    ASSERT_MSG(!m->counts_frozen, "the counts are thawed");
    ASSERT_MSG(beam_model_depth_occupancy(m, tr, tc) == BEAM_OK,
               "depth occupancy from thawed counts");

    uint64_t total = 0;
    for (uint32_t i = 0; i < 2u * W; ++i) {
        ASSERT_MSG(fr[i] == tr[i], "rows per depth differ between the forms");
        ASSERT_MSG(fc[i] == tc[i], "cells per depth differ between the forms");
        total += fc[i];
    }
    ASSERT_MSG(total > 0, "the model observed something");
    beam_model_destroy(m);
    PASS();
}

static void test_depth_occupancy_sums_to_the_nonzero_cells(void) {
    const int before = fail_count;
    check_depth_occupancy(true);
    if (fail_count != before) return;
    check_depth_occupancy(false);
    if (fail_count != before) return;
    PASS();
}

/**
 * A compacted model refuses to report occupancy rather than saturating.
 *
 * `compact` releases the counts, and every finalized cell is positive under
 * the prior, so nothing left in the model says which cells the corpus
 * reached. The only honest answer is a refusal; the dishonest one is the
 * saturated reading of the tables, which looks like a model that discovered
 * the whole dictionary.
 */
static void test_a_compacted_model_cannot_report_depth_occupancy(void) {
    const char *s[] = {"CASSLGEQYF", "CASSQDTQYF", "CASSLGTEAFF"};
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.max_length = 12u; c.order = 3u;
    BeamModel *m = beam_model_new(&c);
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(beam_model_observe(m, s, NULL, 3u) == BEAM_OK
               && beam_model_finalize(m) == BEAM_OK, "build");

    uint64_t rows[2u * 12u], cells[2u * 12u];
    ASSERT_MSG(beam_model_depth_occupancy(m, rows, cells) == BEAM_OK,
               "the uncompacted model answers");
    const double score = beam_model_log_pseq(m, s[0]);
    ASSERT_MSG(beam_model_compact(m) == BEAM_OK, "compact");
    beam_clear_error();
    const BeamError e = beam_model_depth_occupancy(m, rows, cells);
    const int named = strstr(beam_error_message(), "compact") != NULL;
    const double after = beam_model_log_pseq(m, s[0]);
    beam_model_destroy(m);

    ASSERT_MSG(e == BEAM_ERR_NOT_BUILT,
               "a compacted model must refuse occupancy, not saturate it");
    ASSERT_MSG(named, "and the refusal must say compaction is why");
    ASSERT_MSG(after == score, "the refusal is about counts, not scoring");
    PASS();
}

static void test_single_anchor_weights_are_accepted(void) {
    /* The anchor weights SHOULD sum to 1 and are deliberately not refused
     * when they do not. With one anchor's chain alone the partition function
     * is exactly 1, which is the baseline that makes a partition function
     * below 1 measurable as the two chains disagreeing. A refusal here would
     * take that baseline away.
     *
     * The baseline is checked, not just the configuration: each chain alone
     * is a product of per-position distributions that each sum to one, so
     * summing it over every string of a length gives exactly one. */
    for (int anchor = 0; anchor < 2; ++anchor) {
        BeamModelConfig c;
        beam_model_config_default(&c);
        c.order = 2u; c.max_length = 12u;
        c.weight_forward = anchor == 0 ? 1.0 : 0.0;
        c.weight_backward = anchor == 0 ? 0.0 : 1.0;
        BeamModel *m = beam_model_new(&c);
        ASSERT_MSG(m != NULL, "a single-anchor configuration must build");
        ASSERT_MSG(beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) == BEAM_OK
                   && beam_model_finalize(m) == BEAM_OK, "and finalize");
        double worst = 0.0;
        for (uint32_t L = 1; L <= 12u; ++L) {
            const double z = beam_model_log_partition(m, L);
            if (!(fabs(z) <= worst)) worst = fabs(z);
        }
        beam_model_destroy(m);
        ASSERT_MSG(worst < 1e-12,
                   "one anchor's chain alone must normalise exactly");
    }
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.order = 5;
    ASSERT_MSG(beam_model_new(&c) == NULL, "order 5 should be rejected");
    PASS();
}

static void test_either_storage_layout_is_a_valid_configuration(void) {
    /* Sparse storage used to be refused outside the closed world, because an
     * omitted row there was a dead row and the add-one gave every row mass.
     * Under the prior an omitted row is exactly its parent, resolved at
     * lookup, so both layouts describe the same model and both must build
     * and report the layout they were given. */
    for (int sparse = 0; sparse <= 1; ++sparse) {
        BeamModelConfig c;
        beam_model_config_default(&c);
        c.order = 2u; c.max_length = 6u;
        c.sparse = sparse != 0;
        BeamModel *m = beam_model_new(&c);
        ASSERT_MSG(m != NULL, "both storage layouts must be valid");
        const bool reported = beam_model_config(m)->sparse;
        beam_model_destroy(m);
        ASSERT_MSG(reported == (sparse != 0),
                   "the resolved configuration must report the layout asked "
                   "for");
    }
    PASS();
}

/*
 * `max_length` is a uint32_t, so the type is no longer the bound.
 *
 * It was a uint8_t, and config.c cited that AS the bound -- nothing tested an
 * upper limit because nothing could exceed 255. Widening the field deleted
 * that bound, so a cap had to go back in its place, and this is what pins
 * that the refusal still happens and still says enough to act on: the field,
 * the value it was given, and which alphabet's cap it broke.
 */
static void test_a_config_past_its_alphabets_ceiling_is_refused_by_name(void) {
    char why[BEAM_CONFIG_REASON_MAX];
    BeamModelConfig c;
    beam_model_config_default_for(BEAM_ALPHABET_AA, &c);
    c.order = 2u;
    c.max_length = 300u;

    const char *r = beam_config_invalid_reason(&c, why, sizeof why);
    ASSERT_MSG(r != NULL, "300 is past the amino-acid cap and must be refused");
    ASSERT_MSG(strstr(r, "max_length") != NULL, "the refusal names the field");
    ASSERT_MSG(strstr(r, "300") != NULL, "and the value it was given");
    ASSERT_MSG(strstr(r, "aa") != NULL,
               "and the alphabet whose cap it broke, because the cap is "
               "per-alphabet and the caller cannot otherwise tell which one "
               "applied");
    PASS();
}

/*
 * The cap is per-alphabet, and that is the whole reason it lives in the
 * descriptor rather than in a macro.
 *
 * 300 residues is an ordinary nucleotide read and is accepted; 300 amino
 * acids is refused at EVERY order the amino-acid alphabet allows, so the
 * refusal cannot be mistaken for the order-dependent row rule finding a
 * cheaper order. Validation only, deliberately: an nt model at order 6 over
 * 300 positions is a real build and not something a unit test should wait
 * for.
 */
static void test_an_amino_acid_ceiling_is_not_the_nucleotide_one(void) {
    char why[BEAM_CONFIG_REASON_MAX];

    BeamModelConfig nt;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &nt);
    nt.order = 6u;
    nt.max_length = 300u;
    ASSERT_MSG(beam_config_invalid_reason(&nt, why, sizeof why) == NULL,
               "300 bases at order 6 is the configuration this widening "
               "exists for");

    const BeamAlphabetInfo *a = beam_alphabet_info(BEAM_ALPHABET_AA);
    for (uint32_t order = 2; order <= a->max_order; ++order) {
        BeamModelConfig aa;
        beam_model_config_default_for(BEAM_ALPHABET_AA, &aa);
        aa.order = (uint8_t)order;
        aa.max_length = 300u;
        ASSERT_MSG(beam_config_invalid_reason(&aa, why, sizeof why) != NULL,
                   "300 amino acids is refused at every legal order");
    }
    PASS();
}

/* ── The file format word ──────────────────────────────────── */

/* Builds a small model, saves it, and returns the format word read back from
 * bytes 4..8 of the file; -1 when the model or file could not be made. */
static long saved_format_word(BeamAlphabet alpha, uint32_t order,
                              uint32_t max_length, const char *path) {
    BeamModelConfig c;
    beam_model_config_default_for(alpha, &c);
    c.order = (uint8_t)order;
    c.max_length = max_length;
    BeamModel *m = beam_model_new(&c);
    if (!m) return -1;
    const char *s[] = {alpha == BEAM_ALPHABET_NT ? "ACGTACGTAC" : "CASSLGQYF"};
    double w[] = {1.0};
    long word = -1;
    if (beam_model_observe(m, s, w, 1u) == BEAM_OK
        && beam_model_finalize(m) == BEAM_OK
        && beam_model_save(m, path) == BEAM_OK) {
        FILE *f = fopen(path, "rb");
        unsigned char b[8];
        if (f && fread(b, 1, 8, f) == 8)
            word = (long)b[4] | ((long)b[5] << 8) | ((long)b[6] << 16)
                 | ((long)b[7] << 24);
        if (f) fclose(f);
    }
    beam_model_destroy(m);
    return word;
}

static void test_a_short_model_is_still_written_as_format_9(void) {
    /* A 0.9.0 build must still open it, and the bytes must not move. */
    const char *path = "/tmp/beam_fmt_short.beam";
    long word = saved_format_word(BEAM_ALPHABET_AA, 2u, 27u, path);
    remove(path);
    ASSERT_MSG(word == 9, "a model of at most 255 residues is stamped format 9");
    PASS();
}

static void test_a_long_model_is_written_as_format_10(void) {
    const char *path = "/tmp/beam_fmt_long.beam";
    long word = saved_format_word(BEAM_ALPHABET_NT, 2u, 400u, path);
    remove(path);
    ASSERT_MSG(word == 10, "a model longer than 255 residues is stamped 10");
    PASS();
}

static void test_both_formats_load(void) {
    const char *ps = "/tmp/beam_fmt_both_short.beam";
    const char *pl = "/tmp/beam_fmt_both_long.beam";
    const long ws = saved_format_word(BEAM_ALPHABET_AA, 2u, 27u, ps);
    const long wl = saved_format_word(BEAM_ALPHABET_NT, 2u, 400u, pl);
    BeamModel *a = beam_model_load(ps);
    BeamModel *b = beam_model_load(pl);
    remove(ps);
    remove(pl);
    const int ok = a != NULL && b != NULL;
    const uint32_t la = a ? beam_model_config(a)->max_length : 0u;
    const uint32_t lb = b ? beam_model_config(b)->max_length : 0u;
    beam_model_destroy(a);
    beam_model_destroy(b);
    ASSERT_MSG(ws == 9, "short");
    ASSERT_MSG(wl == 10, "long");
    ASSERT_MSG(ok, "both a format 9 and a format 10 file load");
    ASSERT_MSG(la == 27u, "the short model reports its own max_length");
    ASSERT_MSG(lb == 400u, "the long model reports its own max_length");
    PASS();
}

static void test_a_format_11_file_says_upgrade_beam(void) {
    /* The format word is read before the checksum, so patching it alone is
     * enough: a newer file must say "upgrade", not "header corrupt". For a
     * library whose claim is reproducibility, a false data-loss diagnosis is
     * the worst available failure. */
    const char *path = "/tmp/beam_fmt_11.beam";
    const long word = saved_format_word(BEAM_ALPHABET_AA, 2u, 27u, path);
    int patched = 0;
    FILE *f = fopen(path, "r+b");
    if (f) {
        const unsigned char eleven[4] = {11, 0, 0, 0};
        patched = fseek(f, 4, SEEK_SET) == 0 && fwrite(eleven, 1, 4, f) == 4;
        fclose(f);
    }
    BeamModel *m = beam_model_load(path);
    remove(path);
    const int loaded = m != NULL;
    const BeamError code = beam_last_error();
    const char *msg = beam_error_message();
    const int upgrade = msg && strstr(msg, "Upgrade BEAM") != NULL;
    const int corrupt = msg && strstr(msg, "corrupt") != NULL;
    beam_model_destroy(m);
    ASSERT_MSG(word == 9 && patched, "save, then patch the format word");
    ASSERT_MSG(!loaded, "a format 11 file must not load");
    ASSERT_MSG(code == BEAM_ERR_IO_VERSION,
               "it is a version error, not a corruption error");
    ASSERT_MSG(upgrade, "and it says to upgrade");
    ASSERT_MSG(!corrupt, "and does not say corrupt");
    PASS();
}

/* ── Sparse row storage, directly ───────────────────────────── */

static void test_sparse_rows_boundaries_and_erase(void) {
    BeamSparseRows rows = {0};
    ASSERT_MSG(beam_sparse_init(&rows, 8u, 2u, R, true) == BEAM_OK,
               "initialise mutable sparse rows");
    ASSERT_MSG(beam_sparse_n_rows(&rows) == 0u, "the store starts empty");
    for (uint32_t row = 0; row < 8u; ++row)
        ASSERT_MSG(beam_sparse_row(&rows, row, row & 1u) == NULL,
                   "every directory entry starts missing");

    double *r0 = beam_sparse_row_mut(&rows, 0u, 0u, true);
    ASSERT_MSG(r0 != NULL, "the first logical row is insertable");
    for (uint32_t x = 0; x < R; ++x)
        ASSERT_MSG(r0[x] == 0.0, "a new payload row is exactly zeroed");
    r0[3] = 3.25;

    double *r2 = beam_sparse_row_mut(&rows, 2u, 0u, true);
    double *r7 = beam_sparse_row_mut(&rows, 7u, 1u, true);
    ASSERT_MSG(r2 && r7, "interior and final logical rows are insertable");
    r2[4] = 24.0;
    r7[19] = 719.0;
    ASSERT_MSG(beam_sparse_n_rows(&rows) == 3u,
               "occupancy counts rows rather than cells");
    ASSERT_MSG(beam_sparse_row(&rows, 0u, 0u)[3] == 3.25,
               "the first boundary row round-trips");
    ASSERT_MSG(beam_sparse_row(&rows, 7u, 1u)[19] == 719.0,
               "the final boundary row round-trips");
    ASSERT_MSG(beam_sparse_row(&rows, 7u, 0u) == NULL,
               "a mutable row cannot be read through the wrong partition");
    ASSERT_MSG(beam_sparse_row_mut(&rows, 8u, 1u, true) == NULL,
               "one-past-the-end insertion is refused");
    ASSERT_MSG(beam_sparse_row_mut(&rows, 0u, 2u, true) == NULL,
               "one-past-the-end partition is refused");

    /* Row 2 is not the only row in partition 0. Erasing it swap-moves row 0,
     * so this checks both the deletion and the moved row's directory repair. */
    ASSERT_MSG(beam_sparse_erase(&rows, 2u, 0u), "erase an occupied row");
    ASSERT_MSG(beam_sparse_row(&rows, 2u, 0u) == NULL,
               "an erased row becomes missing");
    ASSERT_MSG(beam_sparse_row(&rows, 0u, 0u)[3] == 3.25,
               "swap-delete rewrites the moved row's directory entry");
    ASSERT_MSG(beam_sparse_n_rows(&rows) == 2u,
               "occupancy shrinks after erase");
    ASSERT_MSG(!beam_sparse_erase(&rows, 2u, 0u),
               "erasing a missing row is a clean no-op");

    const uint64_t before = beam_sparse_memory_bytes(&rows);
    beam_sparse_shrink(&rows);
    ASSERT_MSG(beam_sparse_memory_bytes(&rows) <= before,
               "shrink never increases allocation");
    ASSERT_MSG(beam_sparse_row(&rows, 0u, 0u)[3] == 3.25
               && beam_sparse_row(&rows, 7u, 1u)[19] == 719.0,
               "shrinking preserves every surviving value");
    beam_sparse_destroy(&rows);

    BeamSparseRows finalized = {0};
    ASSERT_MSG(beam_sparse_init(&finalized, 8u, 1u, R, false) == BEAM_OK,
               "initialise immutable finalized rows");
    double *last = beam_sparse_row_mut(&finalized, 7u, 0u, true);
    ASSERT_MSG(last != NULL, "finalization may populate an immutable store");
    last[0] = -7.0;
    ASSERT_MSG(!beam_sparse_erase(&finalized, 7u, 0u),
               "finalized rows cannot be erased");
    ASSERT_MSG(beam_sparse_row(&finalized, 7u, 0u)[0] == -7.0,
               "a refused erase leaves immutable data intact");
    beam_sparse_destroy(&finalized);
    PASS();
}

static void test_sparse_growth_failure_is_atomic(void) {
    BeamSparseRows rows = {0};
    ASSERT_MSG(beam_sparse_init(&rows, 16u, 1u, R, true) == BEAM_OK,
               "initialise sparse rows");
    for (uint32_t row = 0; row < 8u; ++row) {
        double *values = beam_sparse_row_mut(&rows, row, 0u, true);
        ASSERT_MSG(values != NULL, "fill the initial payload capacity");
        values[row] = (double)row + 0.5;
    }

    g_alloc_fail_at = 0;
    double *failed = beam_sparse_row_mut(&rows, 8u, 0u, true);
    g_alloc_fail_at = -1;
    ASSERT_MSG(failed == NULL, "the injected payload growth must fail");
    ASSERT_MSG(beam_sparse_n_rows(&rows) == 8u,
               "failed growth cannot publish a row");
    ASSERT_MSG(beam_sparse_row(&rows, 8u, 0u) == NULL,
               "the failed row's directory entry stays missing");
    for (uint32_t row = 0; row < 8u; ++row)
        ASSERT_MSG(beam_sparse_row(&rows, row, 0u)[row]
                   == (double)row + 0.5,
                   "failed growth leaves existing payloads untouched");

    g_alloc_fail_at = 1;  /* values succeeds; the parallel row-id map fails */
    failed = beam_sparse_row_mut(&rows, 8u, 0u, true);
    g_alloc_fail_at = -1;
    ASSERT_MSG(failed == NULL && beam_sparse_n_rows(&rows) == 8u,
               "a row-id allocation failure cannot half-commit growth");
    ASSERT_MSG(beam_sparse_row_mut(&rows, 8u, 0u, true) != NULL,
               "the table remains growable after an allocation failure");

    beam_sparse_destroy(&rows);
    PASS();
}

/**
 * Sparse storage is the dense model, bit for bit.
 *
 * A sparse table stores only the rows something was observed at and resolves
 * every other row through its nearest observed ancestor at lookup; a dense
 * one materialises that resolution into every row. The two must therefore
 * agree to the bit on every quantity, and most of all on the strings the
 * corpus never spelled, which the sparse model scores entirely through the
 * resolution.
 */
static void test_sparse_matches_dense_bit_for_bit(void) {
    BeamModel *dense = build_small(false);
    BeamModel *sparse = build_small(true);
    ASSERT_MSG(dense && sparse, "build dense and sparse models");
    ASSERT_MSG(!dense->cfg.sparse && sparse->cfg.sparse,
               "the two models must use different storage backends");
    ASSERT_MSG(dense->tables_all_finite && sparse->tables_all_finite,
               "under the prior no finalized cell is -inf in either layout");

    const char *probe[] = {
        "CASSF", "CASSY", "CTTGW", "CASSW", "WWWWW", "CTTGF"
    };
    for (uint32_t i = 0; i < 6u; ++i)
        ASSERT_MSG(beam_model_log_pseq(dense, probe[i])
                   == beam_model_log_pseq(sparse, probe[i]),
                   "dense and sparse scalar scores must be bit-identical");
    /* An omitted transition is improbable, not impossible: CASSW takes W
     * where the corpus only ever ended CASS with F or Y. */
    ASSERT_MSG(isfinite(beam_model_log_pseq(sparse, "CASSW"))
               && beam_model_log_pseq(sparse, "CASSW")
                  < beam_model_log_pseq(sparse, "CASSF"),
               "an omitted transition scores finite and below an observed one");

    /* Every string up to length 3, over the whole alphabet: almost all of
     * them are scored purely through rows the sparse model does not hold. */
    {
        uint32_t nd = 0, ns = 0, differ = 0;
        double *ld = score_every_string(dense, AMINO, 3, &nd, NULL);
        double *ls = score_every_string(sparse, AMINO, 3, &ns, NULL);
        ASSERT_MSG(ld && ls && nd == ns && nd == 8420u, "enumerate");
        for (uint32_t i = 0; i < nd; ++i) if (ld[i] != ls[i]) differ++;
        free(ld); free(ls);
        ASSERT_MSG(differ == 0u,
                   "every short string must score bit-identically");
        for (uint32_t L = 1; L <= 6u; ++L)
            ASSERT_MSG(beam_model_log_partition(dense, L)
                       == beam_model_log_partition(sparse, L)
                       && beam_model_log_length_prior(dense, L)
                          == beam_model_log_length_prior(sparse, L),
                       "partition functions and length priors must be "
                       "bit-identical");
    }

    /* One table per direction: max_length depth slots, A^order contexts,
     * twenty residues. Was three tables of three different shapes. */
    {
        const BeamModelConfig *dc = beam_model_config(dense);
        uint64_t want = 2ull * dc->max_length * 20ull;
        for (uint32_t j = 0; j < dc->order; ++j) want *= A;
        ASSERT_MSG(beam_model_n_cells(dense) == want,
                   "n_cells is the logical dense capacity");
    }
    ASSERT_MSG(beam_model_n_cells(sparse) == beam_model_n_cells(dense),
               "storage must not change logical capacity");
    ASSERT_MSG(beam_model_n_nonzero_cells(sparse)
               == beam_model_n_nonzero_cells(dense),
               "cell occupancy is independent of row storage");
    ASSERT_MSG(beam_model_memory_bytes(dense)
               >= 20u * beam_model_memory_bytes(sparse),
               "a tiny corpus must be substantially smaller sparse");

    double hd = 0.0, hs = 0.0;
    ASSERT_MSG(beam_model_entropy(dense, &hd) == BEAM_OK
               && beam_model_entropy(sparse, &hs) == BEAM_OK,
               "compute both entropies");
    ASSERT_MSG(hd == hs, "entropy must be bit-identical");
    for (uint32_t q = 0; q <= 2u; ++q) {
        double dd = 0.0, ds = 0.0;
        ASSERT_MSG(beam_model_hill_number(dense, (double)q, &dd) == BEAM_OK
                   && beam_model_hill_number(sparse, (double)q, &ds)
                      == BEAM_OK,
                   "compute both Hill numbers");
        ASSERT_MSG(dd == ds, "Hill numbers must be bit-identical");
    }
    ASSERT_MSG(beam_model_path_count(dense, 5u)
               == beam_model_path_count(sparse, 5u),
               "path counts must be bit-identical");

    double nd = 0.0, ed = 0.0, ns = 0.0, es = 0.0;
    uint32_t ld[6] = {0}, ls[6] = {0};
    ASSERT_MSG(beam_model_topology(dense, 5u, &nd, &ed, ld) == BEAM_OK
               && beam_model_topology(sparse, 5u, &ns, &es, ls) == BEAM_OK,
               "compute both topologies");
    ASSERT_MSG(nd == ns && ed == es, "topology totals must be identical");
    for (uint32_t i = 0; i < 6u; ++i)
        ASSERT_MSG(ld[i] == ls[i], "topology layers must be identical");

    const uint32_t bins = 32u;
    double dc[32] = {0}, dg[32] = {0}, sc[32] = {0}, sg[32] = {0};
    double d_spacing = 0.0, s_spacing = 0.0;
    ASSERT_MSG(beam_model_spectrum_pair(dense, 5u, bins, 0.0,
                                             dc, dg, &d_spacing) == BEAM_OK
               && beam_model_spectrum_pair(sparse, 5u, bins, 0.0,
                                                sc, sg, &s_spacing) == BEAM_OK,
               "compute both spectra");
    ASSERT_MSG(d_spacing == s_spacing, "spectrum grids must be identical");
    for (uint32_t i = 0; i < bins; ++i)
        ASSERT_MSG(dc[i] == sc[i] && dg[i] == sg[i],
                   "both spectrum measures must be bit-identical");

    beam_model_destroy(dense);
    beam_model_destroy(sparse);
    PASS();
}

/* ── The DAG state is wider than the wide expert ─────────────── */

static void test_the_state_is_exactly_one_context_wide(void) {
    /* The state holds exactly the residues one context needs, no more.
     *
     * It used to be max(order, 3), because a second expert of fixed order 3
     * had a context the state had to cover whatever the wide expert's order
     * was; a narrower state would have made the order-3 index read a
     * neighbouring cell. With one table per direction there is nothing to be
     * wider than, and an order-2 model now carries a 2-residue state. */
    /* The state width is fixed at construction, so nothing needs observing:
     * an order-4 finalize now sweeps every one of its 194,481 states. */
    BeamModelConfig c;
    beam_model_config_default(&c);
    c.order = 2;
    BeamModel *m2 = beam_model_new(&c);
    c.order = 4;
    BeamModel *m4 = beam_model_new(&c);
    ASSERT_MSG(m2 && m4, "models should build");
    ASSERT_MSG(beam_model_n_states(m2) == A * A,
               "order 2 carries a 2-residue state");
    ASSERT_MSG(beam_model_n_states(m4) == A * A * A * A,
               "order 4 carries a 4-residue state");
    beam_model_destroy(m2);
    beam_model_destroy(m4);
    PASS();
}

/* ── Training bookkeeping ────────────────────────────────────── */

static void test_observe_counts_and_rejects(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    BeamModel *m = beam_model_new(&cfg);
    const char *seqs[] = { "CASSLGEQYF", "CASSXGEQYF", "",
                           "CASSLGEQYFCASSLGEQYFCASSLGEQYFCASSLGEQYF" };
    const double w[] = { 3.0, 1.0, 1.0, 1.0 };
    ASSERT_MSG(beam_model_observe(m, seqs, w, 4) == BEAM_OK, "observe");
    ASSERT_MSG(beam_model_n_observed(m) == 1, "only one usable sequence");
    ASSERT_MSG(beam_model_n_skipped(m) == 3, "X, empty and over-long skip");
    ASSERT_MSG(beam_model_total_weight(m) == 3.0, "weight");
    beam_model_destroy(m);
    PASS();
}

/* ── Context packing, against hand-computed indices ──────────── */

/*
 * Residue indices, from the table in build.c:
 *   A=0  C=1  D=2  E=3  F=4  G=5  H=6  I=7  K=8  L=9
 *   M=10 N=11 P=12 Q=13 R=14 S=15 T=16 V=17 W=18 Y=19   NONE=20
 *
 * "CASSL" is therefore { 1, 0, 15, 15, 9 }, and it is deliberately not a
 * palindrome: every index below changes if the two directions are swapped.
 */
static const uint8_t CASSL[5] = { 1, 0, 15, 15, 9 };

static void test_forward_context_packing(void) {
    /* c_j = s[pos - j], packed most-distant-first, so the index is
     * c_k * A^(k-1) + ... + c_1, sentinel-padded below zero. */

    /* pos 4 (L), order 3: c_3 = s[1] = A = 0, c_2 = s[2] = S = 15,
     *                     c_1 = s[3] = S = 15  ->  0*441 + 15*21 + 15 */
    ASSERT_MSG(beam_ctx_forward(CASSL, 4, 3u, A) == 0u * 441u + 15u * 21u + 15u,
               "forward order-3 context at position 4");

    /* pos 1 (A), order 3: two slots fall off the front and pad with NONE.
     *   c_3 = NONE = 20, c_2 = NONE = 20, c_1 = s[0] = C = 1 */
    ASSERT_MSG(beam_ctx_forward(CASSL, 1, 3u, A) == 20u * 441u + 20u * 21u + 1u,
               "forward order-3 context at position 1 is sentinel-padded");

    /* pos 0, order 2: nothing precedes it at all. */
    ASSERT_MSG(beam_ctx_forward(CASSL, 0, 2u, A) == 20u * 21u + 20u,
               "forward order-2 context at position 0 is all sentinel");

    /* A shorter context is a SUFFIX of a longer one, which is the property the
     * DAG relies on when it reads every forward order out of one state. */
    ASSERT_MSG(beam_ctx_forward(CASSL, 4, 2u, A)
               == beam_ctx_forward(CASSL, 4, 3u, A) % 441u,
               "a shorter forward context must be a suffix of a longer one");
    PASS();
}

static void test_backward_context_packing(void) {
    /* c_j = s[pos + j], packed most-distant-first, sentinel-padded past len. */

    /* pos 0 (C), order 3: c_3 = s[3] = S = 15, c_2 = s[2] = S = 15,
     *                     c_1 = s[1] = A = 0  ->  15*441 + 15*21 + 0 */
    ASSERT_MSG(beam_ctx_backward_counts(CASSL, 0, 5u, 3u, A)
               == 15u * 441u + 15u * 21u + 0u,
               "backward order-3 context at position 0");

    /* pos 4 (L) is the last residue: every right-context slot is off the end. */
    ASSERT_MSG(beam_ctx_backward_counts(CASSL, 4, 5u, 3u, A)
               == 20u * 441u + 20u * 21u + 20u,
               "backward order-3 context at the C terminus is all sentinel");

    /* pos 3 (S), order 2: c_2 = off the end = 20, c_1 = s[4] = L = 9. */
    ASSERT_MSG(beam_ctx_backward_counts(CASSL, 3, 5u, 2u, A) == 20u * 21u + 9u,
               "backward order-2 context one in from the C terminus");

    /*
     * The load-bearing assertion: at the same position the two directions read
     * DIFFERENT residues, so they cannot be each other's mirror image. A model
     * that swapped them would still train and still normalise.
     */
    ASSERT_MSG(beam_ctx_forward(CASSL, 1, 2u, A) == 20u * 21u + 1u
               && beam_ctx_backward_counts(CASSL, 1, 5u, 2u, A) == 15u * 21u + 15u,
               "the two directions must disagree at the same position");
    PASS();
}

static void test_backward_context_from_state_matches_the_sequence(void) {
    /*
     * `beam_ctx_backward_counts_from_state` is the one place the forward/backward
     * asymmetry lives, and the only place the digits come out of a state in
     * reverse. Two independent checks:
     *
     *   1. hand-computed indices for a known state;
     *   2. agreement with `beam_ctx_backward_counts` read off the sequence the
     *      state came from, which is the invariant the DAG actually needs.
     */
    const uint32_t K = 4u;                       /* state order */

    /* State holding "CASS" = s[i-4..i-1], oldest most significant. */
    const uint32_t state = 1u * 9261u + 0u * 441u + 15u * 21u + 15u;
    const uint32_t x = 9u;                       /* L, the residue emitted now */

    /* slot[0]=C(scored) slot[1]=A slot[2]=S slot[3]=S slot[4]=x=L, and
     * c_j = slot[j] packed most-distant-first. */
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 4u, A)
               == 9u * 9261u + 15u * 441u + 15u * 21u + 0u,
               "order-4 backward context out of a state");
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 3u, A)
               == 15u * 441u + 15u * 21u + 0u,
               "order-3 backward context out of a state");
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 2u, A)
               == 15u * 21u + 0u,
               "order-2 backward context out of a state");

    /*
     * Shortening the context drops the MOST DISTANT residue, which for the
     * backward direction is `x` — the residue just emitted — and for the
     * forward direction is the oldest one in the state. Both therefore read as
     * a modulo of their own longer form, and that is not what distinguishes
     * them; what does is which residue leaves.
     */
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 3u, A)
               == beam_ctx_backward_counts_from_state(state, x, K, 4u, A) % 9261u,
               "shortening a backward context must drop x, the most distant");
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 3u, A)
               == beam_ctx_backward_counts_from_state(state, 0u, K, 3u, A),
               "at order 3 the emitted residue is outside the context entirely");
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 4u, A)
               != beam_ctx_backward_counts_from_state(state, 0u, K, 4u, A),
               "at order 4 the emitted residue IS the most distant slot");

    /* The state is "CASS" and x is "L", so the scored residue is CASSL[0] and
     * its right context is exactly what the sequence form reports. */
    for (uint32_t k = 2u; k <= 3u; ++k) {
        ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, k, A)
                   == beam_ctx_backward_counts(CASSL, 0, 5u, k, A),
                   "the state form and the sequence form must agree");
    }

    /*
     * The distinguishing property, and the one that would silently break the
     * model: a FORWARD context index is a suffix of the state index, because
     * the state is packed oldest-first and the forward context runs the same
     * way. A backward context is not — the digits come out reversed. Reusing
     * the forward trick here would produce a model that trains, normalises and
     * scores perfectly while reading its right-hand context backwards.
     */
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 3u, A) != state % 9261u,
               "a backward context must not be a suffix of the state index");
    ASSERT_MSG(beam_ctx_backward_counts_from_state(state, x, K, 2u, A) != state % 441u,
               "the order-2 backward context is not a suffix of the state either");
    PASS();
}

static void test_backward_wide_context_matches_the_sequence(void) {
    /*
     * The finalized C-anchored WIDE table is the one table packed
     * NEAREST-first, so that a trellis sweep reads it front to back instead of
     * scattering half a gigabyte of lookups. Two helpers produce that index —
     * one from a sequence, one from a DAG state — and if they ever disagree
     * the model scores one thing and analyses another, with the partition
     * function normalising perfectly either way.
     *
     * Checked here against hand-computed indices, against each other, and
     * against the reversal of the common packing, which is what
     * `finalize_direction` applies when it relocates each row.
     */
    const uint32_t K = 4u;
    const uint32_t SK = 9261u;                   /* A^(K-1) */

    /* State holding "CASS", emitting "L": scored = C, c_1..c_4 = A,S,S,L. */
    const uint32_t state = 1u * 9261u + 0u * 441u + 15u * 21u + 15u;
    const uint32_t x = 9u;

    ASSERT_MSG(beam_ctx_backward_finalized_from_state(state, x, SK, K, 4u, A)
               == ((0u * A + 15u) * A + 15u) * A + 9u,
               "order-4 nearest-first backward context out of a state");
    /* Nearest-first makes the full-width index plain arithmetic on the state's
     * low digits, which is the whole point of the packing. */
    ASSERT_MSG(beam_ctx_backward_finalized_from_state(state, x, SK, K, 4u, A)
               == (state % SK) * A + x,
               "a full-width backward wide context is (state % shift) * A + x");
    /* There is no narrower context to ask for: the state holds exactly the
     * residues one context needs, so `order` and `state_order` are equal and
     * the full-width form above is the only one reachable. The narrowing
     * branch existed for a second expert of fixed order 3 and is gone with
     * it. */
    ASSERT_MSG(beam_ctx_backward_finalized_from_state(state, x, SK, K, K, A)
               != beam_ctx_backward_finalized_from_state(state, 0u, SK, K, K, A),
               "the emitted residue IS the last digit, so it must move the "
               "context; equality here would mean x is being dropped");

    /* The state is "CASS" and x is "L", so this is CASSL scored at position 0.
     *
     * Only at the full width, because that is the only width reachable: the
     * state holds exactly the residues one context needs. The sequence form
     * still takes a `k`, so the reversal identity below is checked across
     * widths even though the state form is not. */
    ASSERT_MSG(beam_ctx_backward_finalized_from_state(state, x, SK, K, K, A)
               == beam_ctx_backward_finalized(CASSL, 0, 5u, K, A),
               "the state form and the sequence form must agree");
    for (uint32_t k = 2u; k <= 4u; ++k) {
        /* The packing is exactly the common one with its digits reversed,
         * which is the relabelling finalize applies to the table. */
        ASSERT_MSG(beam_ctx_backward_finalized(CASSL, 0, 5u, k, A)
                   == beam_ctx_reverse(beam_ctx_backward_counts(CASSL, 0, 5u, k, A), k, A),
                   "nearest-first is most-distant-first with the digits reversed");
    }

    /* Reversal must be an involution on every index a table can hold, or the
     * relocation in finalize would drop rows on the floor. */
    for (uint32_t c = 0; c < 21u * 21u * 21u; ++c)
        ASSERT_MSG(beam_ctx_reverse(beam_ctx_reverse(c, 3u, A), 3u, A) == c,
                   "reversing an order-3 context twice must be the identity");
    PASS();
}

/**
 * A CRC-32C reference derived from the polynomial, with no table and no
 * hardware.
 *
 * The point of computing it here is that it shares nothing with the library.
 * The test this replaces compared the two library implementations against each
 * OTHER, which cannot distinguish "both right" from "both wrong the same way"
 * -- and they came from one polynomial constant that appeared in two files.
 */
static uint32_t crc32c_by_hand(uint32_t crc, const uint8_t *p, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b)
            c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
    }
    return ~c;
}

/**
 * Both CRC paths agree with the polynomial, at every alignment and length.
 *
 * `beam_crc32c_update` takes the SSE4.2 instruction where the CPU has one, and
 * `beam_crc32c_software` is the table. On this machine the first is the
 * hardware path, so without the second the fallback would go unexercised until
 * someone ran BEAM on a machine without the instruction -- which, since the
 * Python binding releases the GIL around save and load, is also the only
 * machine where the table's initialisation ever mattered.
 *
 * The sweep covers offsets 0-8 against every length up to 300, because the
 * unaligned head and the short tail are handled separately in the fast path
 * and that is exactly where a hand-written CRC goes wrong.
 */
/**
 * A top-k search cannot hold more than the budget by splitting the check.
 *
 * `top_k_one` charges the backward field and `beam_best_completions` charges
 * its layer of edge weights, and the layer is allocated INSIDE the field's
 * lifetime -- so the peak is the sum. While each checked the whole budget on
 * its own, a figure between `max(field, layer)` and `field + layer` admitted a
 * search that then held the sum: measured at 46.87 MB against a 33.65 MB
 * budget on an order-4 model, 39% over.
 *
 * The budget here is computed from the two figures rather than guessed, and
 * the test asserts both sides: at a budget that admits each part separately
 * but not both, the search must refuse; with room for the sum, it must answer.
 * Without the second half this would pass on a build that refused everything.
 */
static void test_a_top_k_search_cannot_split_its_way_past_the_budget(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "model built");
    const uint32_t n_states = beam_model_n_states(m);
    const uint32_t n_res = beam_model_n_residues(m);
    /* The length prior gives every length up to max_length mass, so the
     * longest search is at max_length. Searching exactly that length makes
     * the field computed below the one the search holds. */
    const uint32_t longest = 12u;
    ASSERT_MSG(isfinite(beam_model_log_length_prior(m, longest)),
               "the longest length must be one the model generates");

    const uint64_t field = ((uint64_t)longest + 1u) * n_states * sizeof(double)
                         + ((uint64_t)longest + 1u) * sizeof(double *)
                         + (uint64_t)n_res * sizeof(double);
    const uint64_t layer = (uint64_t)n_states * n_res * sizeof(double)
                         + n_states;
    const uint64_t each  = field > layer ? field : layer;
    ASSERT_MSG(each < field + layer, "the two parts are not distinguishable");

    const uint64_t before = beam_model_memory_budget();
    char buf[8 * 16];
    double lp[8];
    uint32_t n = 0;

    /* Above either part alone, below their sum. */
    beam_model_set_memory_budget(each + (field + layer - each) / 2u);
    const BeamError split = beam_model_top_k(m, 8u, longest, buf, lp, &n);

    /* And with room for the sum it still works, so the refusal above is the
     * budget binding and not the search being broken. */
    beam_model_set_memory_budget(0);
    uint32_t n2 = 0;
    const BeamError ample = beam_model_top_k(m, 8u, longest, buf, lp, &n2);

    beam_model_set_memory_budget(before);
    beam_model_destroy(m);

    ASSERT_MSG(split == BEAM_ERR_BUDGET,
               "a budget between one part and the sum admitted a search that "
               "holds the sum");
    ASSERT_MSG(ample == BEAM_OK && n2 > 0,
               "the search fails even with the whole budget available");
    PASS();
}

/**
 * The merge buffer is refused before it is allocated.
 *
 * `k * n_len * sizeof(Found)` had no guard of any kind. The Python binding
 * validates `k` and budgets the two buffers IT allocates, which says nothing
 * about this one, and a C caller has nothing between `k` and the `malloc` at
 * all. At the sizes a caller can legitimately ask for -- ten million is a
 * plausible "give me everything" -- that is a gigabyte and a half taken
 * without the budget hearing about it.
 *
 * The output buffers here are deliberately small: a correct implementation
 * refuses before it writes anything, and if that stops being true this test
 * smashes the stack rather than passing quietly.
 */
static void test_the_top_k_merge_buffer_is_refused_before_it_is_taken(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "model built");
    const uint64_t before = beam_model_memory_budget();

    char buf[64];
    double lp[4];
    uint32_t n = 0;
    /* 10M results x at least one length x 16 bytes each is >= 160 MB. */
    beam_model_set_memory_budget(64u << 20);
    const BeamError huge = beam_model_top_k(m, 10000000u, 0u, buf, lp, &n);

    beam_model_set_memory_budget(before);
    uint32_t n2 = 0;
    const BeamError small = beam_model_top_k(m, 4u, 5u, buf, lp, &n2);
    beam_model_destroy(m);

    ASSERT_MSG(huge == BEAM_ERR_BUDGET,
               "a ten-million-result merge buffer was allocated without the "
               "budget being consulted");
    ASSERT_MSG(small == BEAM_OK && n2 > 0,
               "an ordinary search stopped working");
    PASS();
}

static void test_both_crc_paths_match_the_polynomial(void) {
    uint8_t buf[300];
    for (size_t i = 0; i < sizeof buf; ++i) buf[i] = (uint8_t)(i * 37u + 11u);
    for (size_t off = 0; off < 9; ++off) {
        for (size_t len = 0; len + off <= sizeof buf; ++len) {
            const uint32_t want = crc32c_by_hand(0x1234u, buf + off, len);
            ASSERT_MSG(beam_crc32c_update(0x1234u, buf + off, len) == want,
                       "the dispatching CRC-32C disagrees with the polynomial");
            ASSERT_MSG(beam_crc32c_software(0x1234u, buf + off, len) == want,
                       "the table CRC-32C disagrees with the polynomial");
        }
    }
    PASS();
}

/**
 * The literal table is what the polynomial generates, all 256 entries.
 *
 * It became a literal so that it needs no initialisation and cannot be raced;
 * the cost of that is 256 constants nobody reads. This regenerates them. It
 * reaches the table through `beam_crc32c_software` on single bytes, because
 * `crc32c_table[i]` for a zero starting CRC is exactly the entry.
 */
static void test_crc32c_table_matches_the_polynomial(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t want = i;
        for (int j = 0; j < 8; ++j)
            want = (want >> 1) ^ ((want & 1u) ? 0x82F63B78u : 0u);
        /*
         * One byte through the table path is
         *     ~( table[0xFF ^ byte] ^ 0x00FFFFFF )
         * because the running CRC starts at ~0, so feeding `0xFF ^ i` and
         * undoing that recovers entry `i` exactly. Reading the entry through
         * the shipped function rather than the array keeps this a test of what
         * callers actually reach.
         */
        const uint8_t byte = (uint8_t)(0xFFu ^ i);
        const uint32_t got = (~beam_crc32c_software(0u, &byte, 1)) ^ 0x00FFFFFFu;
        ASSERT_MSG(got == want, "a CRC-32C table entry does not match the "
                                "polynomial it was generated from");
    }
    PASS();
}

static void test_threads_setting_round_trips(void) {
    const int before = beam_model_threads();
    beam_model_set_threads(3);
    ASSERT_MSG(beam_model_threads() == 3, "the cap must be readable back");
    ASSERT_MSG(beam_model_effective_threads() == 3,
               "with a cap set, that is what a region would start");
    beam_model_set_threads(-5);
    ASSERT_MSG(beam_model_threads() == 0,
               "a negative count means the default, not a negative cap");
    ASSERT_MSG(beam_model_effective_threads() >= 1,
               "the default must be at least one thread");
    beam_model_set_threads(before);
    PASS();
}

static void test_results_do_not_depend_on_the_thread_count(void) {
    /*
     * Every reduction in the implementation is either order-independent (a
     * maximum) or taken over a fixed number of chunks, so the answers must not
     * move when the thread count does. This is the test that would catch a
     * `reduction(+:)` slipping in.
     *
     * Order 3 so that a layer has thousands of states to split into chunks;
     * length 6, because more layers only repeat the same reductions.
     */
    static const char *SEQ[] = { "CASSLF", "CASSQF", "CASLAF", "CASSPF",
                                 "CTTGWF", "CASRDF" };
    static const double SW[] = { 9, 7, 5, 4, 3, 2 };
    const int before = beam_model_threads();
    BeamModel *m = build_tiny(3, 6, SEQ, SW, 6);
    ASSERT_MSG(m != NULL, "build");

    double h1 = 0.0, h4 = 0.0, d1 = 0.0, d4 = 0.0, s1 = 0.0, s4 = 0.0;
    double dep1[BEAM_LENGTH_BUFFER] = {0}, dep4[BEAM_LENGTH_BUFFER] = {0};

    beam_model_set_threads(1);
    ASSERT_MSG(beam_model_entropy(m, &h1) == BEAM_OK, "entropy at 1 thread");
    ASSERT_MSG(beam_model_hill_number(m, 2.0, &d1) == BEAM_OK, "hill at 1");
    s1 = beam_model_path_count_total(m);
    ASSERT_MSG(beam_model_surprisal_by_depth(m, 1.0, dep1, NULL) == BEAM_OK,
               "by_depth at 1 thread");

    beam_model_set_threads(4);
    ASSERT_MSG(beam_model_entropy(m, &h4) == BEAM_OK, "entropy at 4 threads");
    ASSERT_MSG(beam_model_hill_number(m, 2.0, &d4) == BEAM_OK, "hill at 4");
    s4 = beam_model_path_count_total(m);
    ASSERT_MSG(beam_model_surprisal_by_depth(m, 1.0, dep4, NULL) == BEAM_OK,
               "by_depth at 4 threads");

    ASSERT_MSG(h1 == h4, "the entropy must not depend on the thread count");
    ASSERT_MSG(d1 == d4, "a Hill number must not depend on the thread count");
    ASSERT_MSG(s1 == s4, "the path count must not depend on the thread count");
    /* Bounded by what the model actually writes, not by the buffer, which is
     * now sized for the longest sequence any alphabet could ask for. */
    for (uint32_t i = 0; i < beam_model_config(m)->max_length; ++i)
        ASSERT_MSG(dep1[i] == dep4[i],
                   "the depth profile must not depend on the thread count");

    beam_model_set_threads(before);
    beam_model_destroy(m);
    PASS();
}

/* ── Fused analytics must equal the unfused ones ─────────────── */

static void test_spectrum_pair_equals_two_spectra(void) {
    /*
     * The paired form exists to halve the cost of the pipeline's most-used
     * call, and the ONLY thing that makes it a legitimate substitute is that
     * it returns the same numbers. Not close: the same. Both measures ride one
     * transport with one shift and one pair of splitting fractions, so every
     * arithmetic operation is the one the single-measure form performed.
     */
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t bins = 256u;
    double *want_c = (double *)calloc(bins, sizeof(double));
    double *want_g = (double *)calloc(bins, sizeof(double));
    double *got_c  = (double *)calloc(bins, sizeof(double));
    double *got_g  = (double *)calloc(bins, sizeof(double));
    ASSERT_MSG(want_c && want_g && got_c && got_g, "alloc");

    double ds = 0.0, ds_pair = 0.0;
    ASSERT_MSG(beam_model_spectrum(m, true, 0, bins, 0.0, want_c, &ds)
               == BEAM_OK, "counting spectrum");
    ASSERT_MSG(beam_model_spectrum(m, false, 0, bins, ds, want_g, NULL)
               == BEAM_OK, "generated spectrum");
    ASSERT_MSG(beam_model_spectrum_pair(m, 0, bins, ds, got_c, got_g,
                                            &ds_pair) == BEAM_OK, "pair");
    ASSERT_MSG(ds_pair == ds, "the pair must land on the grid it was given");
    for (uint32_t b = 0; b < bins; ++b) {
        ASSERT_MSG(got_c[b] == want_c[b], "counting weights must be identical");
        ASSERT_MSG(got_g[b] == want_g[b], "generated weights must be identical");
    }

    /* And at one length, where the ratio per bin is what the discovery-curve
     * arithmetic actually consumes. */
    memset(want_c, 0, bins * sizeof(double));
    memset(want_g, 0, bins * sizeof(double));
    memset(got_c, 0, bins * sizeof(double));
    memset(got_g, 0, bins * sizeof(double));
    const uint32_t L = 5u;
    ASSERT_MSG(beam_model_spectrum(m, true, L, bins, ds, want_c, NULL)
               == BEAM_OK, "counting spectrum at one length");
    ASSERT_MSG(beam_model_spectrum(m, false, L, bins, ds, want_g, NULL)
               == BEAM_OK, "generated spectrum at one length");
    ASSERT_MSG(beam_model_spectrum_pair(m, L, bins, ds, got_c, got_g, NULL)
               == BEAM_OK, "pair at one length");
    for (uint32_t b = 0; b < bins; ++b) {
        ASSERT_MSG(got_c[b] == want_c[b], "counting must be identical at L");
        ASSERT_MSG(got_g[b] == want_g[b], "generated must be identical at L");
    }
    free(want_c); free(want_g); free(got_c); free(got_g);
    beam_model_destroy(m);
    PASS();
}

static void test_spectra_by_length_equal_one_at_a_time(void) {
    /*
     * Same standard as the pair: the fused sweep replaces one separate sweep
     * per length and has to return what they returned, row for row. The rows
     * must also sum to the pooled spectrum, which is what makes them a
     * decomposition of it rather than unrelated histograms. Order 2: under
     * the prior every state is live, and the question does not need more.
     */
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t bins = 256u;
    const uint32_t W = beam_model_config(m)->max_length;

    double ds = 0.0;
    double *pooled = (double *)calloc(bins, sizeof(double));
    double *rows   = (double *)calloc((size_t)(W + 1u) * bins, sizeof(double));
    double *one    = (double *)calloc(bins, sizeof(double));
    double *acc    = (double *)calloc(bins, sizeof(double));
    ASSERT_MSG(pooled && rows && one && acc, "alloc");

    ASSERT_MSG(beam_model_spectrum(m, false, 0, bins, 0.0, pooled, &ds)
               == BEAM_OK, "pooled spectrum");
    ASSERT_MSG(beam_model_spectra_by_length(m, false, 0, bins, ds, rows, NULL)
               == BEAM_OK, "spectra by length");

    /* Row 0 is the empty string, which no model generates. */
    for (uint32_t b = 0; b < bins; ++b)
        ASSERT_MSG(rows[b] == 0.0, "the length-0 row must be zero");
    for (uint32_t L = 1; L <= W; ++L) {
        memset(one, 0, bins * sizeof(double));
        /* The length prior gives every length mass, including the many the
         * twelve training sequences never produced, so every row is a real
         * sweep and none is skipped as dead. */
        ASSERT_MSG(isfinite(beam_model_log_length_prior(m, L)),
                   "every length up to max_length must be live");
        ASSERT_MSG(beam_model_spectrum(m, false, L, bins, ds, one, NULL)
                   == BEAM_OK, "single-length spectrum");
        for (uint32_t b = 0; b < bins; ++b) {
            ASSERT_MSG(rows[(size_t)L * bins + b] == one[b],
                       "a fused row must equal the single-length sweep");
            acc[b] += one[b];
        }
    }
    for (uint32_t b = 0; b < bins; ++b)
        ASSERT_MSG(fabs(acc[b] - pooled[b]) < 1e-15,
                   "the rows must decompose the pooled spectrum");

    /*
     * The memory budget changes the SCHEDULE, not the answer -- and below the
     * size of a single sweep it refuses rather than running anyway.
     *
     * This used to assert that a budget of one byte still returned BEAM_OK,
     * pinning the old promise that "one length always runs, however large".
     * That promise was never kept: `positional.c` and the query layer refused
     * above the budget from the same setter, so a call that worked at 4 GB
     * failed at 1 MB in exactly the paths the documentation said it could not.
     * The refusing half was kept, because one sweep reaches 6.6 GB on a
     * nucleotide model at the ceiling order and a budget that cannot say no to
     * that protects nothing.
     */
    const uint64_t before = beam_model_memory_budget();
    double *serial = (double *)calloc((size_t)(W + 1u) * bins, sizeof(double));
    ASSERT_MSG(serial != NULL, "alloc");

    /* Far below the 4 GB default, so concurrency drops, but comfortably above
     * one sweep of this order-2 model: the answer must not move. */
    beam_model_set_memory_budget(256ull << 20);
    ASSERT_MSG(beam_model_spectra_by_length(m, false, 0, bins, ds, serial,
                                                NULL) == BEAM_OK,
               "a reduced budget still runs, one length at a time");
    for (size_t i = 0; i < (size_t)(W + 1u) * bins; ++i)
        ASSERT_MSG(serial[i] == rows[i],
                   "the memory budget must not change the answer");

    /* Below one sweep: refused, and refused with a diagnosable message rather
     * than a bare code. The budget is process-global and ASSERT_MSG returns
     * from the middle of a test, so it is restored BEFORE the assertions --
     * leaving it starved made later, unrelated tests fail with "build". */
    beam_model_set_memory_budget(1u);
    const BeamError starved = beam_model_spectra_by_length(m, false, 0, bins,
                                                           ds, serial, NULL);
    const int named = strstr(beam_error_message(), "memory budget") != NULL;
    beam_model_set_memory_budget(before);

    ASSERT_MSG(starved != BEAM_OK,
               "a budget below a single sweep must refuse, not run anyway");
    ASSERT_MSG(named, "and the refusal must name the budget as the cause");
    ASSERT_MSG(beam_model_memory_budget() == before, "budget restored");

    free(pooled); free(rows); free(one); free(acc); free(serial);
    beam_model_destroy(m);
    PASS();
}

static void test_length_derivatives_mix_to_the_pooled_moments(void) {
    /*
     * The per-length jets are only useful if they are the components the
     * pooled moments are made of, so that is what is checked: the tilted
     * shares in slot 0 must sum to 1, and mixing each order's row by them must
     * reproduce `surprisal_moments` exactly. At q = 1 the shares are the
     * length prior, which pins the normalisation independently.
     */
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t W = beam_model_config(m)->max_length;
    const uint32_t order = 3u, NM = order + 1u;

    double *rows = (double *)calloc((size_t)(W + 1u) * NM, sizeof(double));
    double mu[4] = {0};
    ASSERT_MSG(rows != NULL, "alloc");

    for (uint32_t t = 0; t < 2; ++t) {
        const double q = t == 0 ? 1.0 : 0.7;
        ASSERT_MSG(beam_model_length_derivatives(m, q, order, rows) == BEAM_OK,
                   "length derivatives");
        ASSERT_MSG(beam_model_surprisal_moments(m, q, order, mu) == BEAM_OK,
                   "pooled moments");
        double share = 0.0;
        for (uint32_t L = 0; L <= W; ++L) share += rows[(size_t)L * NM];
        ASSERT_MSG(fabs(share - 1.0) < 1e-12,
                   "the tilted length shares must sum to 1");
        for (uint32_t k = 1; k < NM; ++k) {
            double mix = 0.0;
            for (uint32_t L = 0; L <= W; ++L)
                mix += rows[(size_t)L * NM] * rows[(size_t)L * NM + k];
            ASSERT_MSG(fabs(mix - mu[k]) <= 1e-9 * fabs(mu[k]) + 1e-12,
                       "mixing the per-length moments must give the pooled one");
        }
        if (t == 0) {
            for (uint32_t L = 1; L <= W; ++L) {
                const double want = exp(beam_model_log_length_prior(m, L));
                ASSERT_MSG(fabs(rows[(size_t)L * NM] - want) < 1e-12,
                           "at q = 1 the shares are the length prior");
            }
        }
    }
    free(rows);
    beam_model_destroy(m);
    PASS();
}

static void test_posterior_shrinks_towards_the_prior(void) {
    /*
     * The update is a Dirichlet-multinomial one, so it has two ends that can
     * be checked without trusting the middle: kappa = 0 must change nothing at
     * all, and a very large kappa must drive a thin model's scores towards the
     * prior's. In between, the identity that pins it is that adding kappa
     * pseudo-counts of a model to ITSELF is the same as scaling its counts,
     * which leaves every normalised row — and therefore every score — where it
     * was, up to the hierarchical prior's own strengths, which do not scale.
     */
    BeamModel *prior = build(3, 12);
    ASSERT_MSG(prior != NULL, "build");

    /* A thin individual: one sequence, so its own counts say almost nothing.
     * The probe is one the prior spelled and the individual did not. */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 3; cfg.max_length = 12;
    BeamModel *thin = beam_model_new(&cfg);
    const char *one[] = { "CASSLGEQYF" };
    ASSERT_MSG(thin && beam_model_observe(thin, one, NULL, 1) == BEAM_OK,
               "observe one");
    ASSERT_MSG(beam_model_finalize(thin) == BEAM_OK, "finalize thin");

    /*
     * The probe has to run through rows the prior OBSERVED. The update adds
     * the prior's normalised counts, not its smoothed rows, so on such a row
     * a heavy kappa makes the individual's row the prior's observed
     * frequencies. On a row the prior never observed there is nothing to add,
     * and the individual ends up SHARPER than the prior rather than closer to
     * it: its observed rows now carry kappa pseudo-counts, which leaves less
     * of the hierarchical prior's mass for an unseen continuation. Measured
     * on "CASSLGGEQFF": the prior scores it -18.7 and kappa = 1e5 takes the
     * individual from -26.0 to -50.3.
     */
    const char *probe = "CASSQGEQYF";
    const double before = beam_model_log_pseq(thin, probe);
    const double want   = beam_model_log_pseq(prior, probe);
    ASSERT_MSG(isfinite(before) && isfinite(want),
               "the individual never spelled the probe and still scores it");

    /* kappa = 0 leaves the counts alone. */
    ASSERT_MSG(beam_model_posterior(thin, prior, 0.0) == BEAM_OK, "kappa 0");
    ASSERT_MSG(beam_model_finalize(thin) == BEAM_OK, "refinalize");
    ASSERT_MSG(beam_model_log_pseq(thin, probe) == before,
               "kappa = 0 must be a no-op");

    /* A heavy prior pulls the thin model towards it. */
    ASSERT_MSG(beam_model_posterior(thin, prior, 1000.0) == BEAM_OK, "kappa");
    ASSERT_MSG(beam_model_is_finalized(thin) == false,
               "posterior must clear finalized, as add and subtract do");
    ASSERT_MSG(beam_model_finalize(thin) == BEAM_OK, "refinalize");
    const double after = beam_model_log_pseq(thin, probe);
    /* Most of the way, not merely closer: the individual's own one sequence
     * is outweighed a thousand to one on every row of the probe's path. */
    ASSERT_MSG(fabs(after - want) < 0.1 * fabs(before - want),
               "a heavy prior must move the score most of the way to the "
               "prior's");

    /* The sequence counters are observations, not pseudo-counts. */
    ASSERT_MSG(beam_model_n_observed(thin) == 1,
               "a pseudo-count is not an observed sequence");

    /* Shape and argument checks. The shape is refused before any count is
     * read, so the mismatched model needs no corpus and no finalize. */
    BeamModelConfig wcfg;
    beam_model_config_default(&wcfg);
    wcfg.order = 4; wcfg.max_length = 12;
    BeamModel *wide = beam_model_new(&wcfg);
    ASSERT_MSG(wide != NULL, "new order 4");
    ASSERT_MSG(beam_model_posterior(thin, wide, 1.0) == BEAM_ERR_VARIANT_MISMATCH,
               "a shape mismatch must be refused");
    ASSERT_MSG(beam_model_posterior(thin, prior, -1.0)
               == BEAM_ERR_PARAM_OUT_OF_RANGE, "a negative kappa must be refused");
    ASSERT_MSG(beam_model_posterior(NULL, prior, 1.0) == BEAM_ERR_NULL_ARG,
               "a NULL model must be refused");

    beam_model_destroy(wide);
    beam_model_destroy(thin);
    beam_model_destroy(prior);
    PASS();
}

static void test_posterior_of_a_model_with_itself_keeps_its_scores(void) {
    /*
     * Adding kappa pseudo-counts of a model's own belief back into it scales
     * every row by the same factor as long as the row's own mass is scaled
     * too — which is not exactly true here, because kappa is a fixed budget
     * spread by the row's SHARE rather than proportional to the row's mass.
     * What must hold is weaker and still worth pinning: the operation is
     * stable, the model still finalizes, and the scores move by far less than
     * folding in a different model's belief does.
     */
    BeamModel *a = build(3, 12);
    BeamModel *b = build(3, 12);
    ASSERT_MSG(a && b, "build");
    const char *probe = "CASSLGEQYF";
    const double before = beam_model_log_pseq(a, probe);

    ASSERT_MSG(beam_model_posterior(a, b, 5.0) == BEAM_OK, "self posterior");
    ASSERT_MSG(beam_model_finalize(a) == BEAM_OK, "refinalize");
    const double after = beam_model_log_pseq(a, probe);
    ASSERT_MSG(isfinite(after), "the posterior must still score");
    ASSERT_MSG(fabs(after - before) < 0.5,
               "folding a model into itself must barely move its scores");
    beam_model_destroy(a);
    beam_model_destroy(b);
    PASS();
}

/*
 * One storage layout's run of the experiment below. Returns NULL when every
 * check held and the failed check's message otherwise, so the caller can
 * restore the thread count before reporting.
 */
static const char *finalize_rollback_one(bool sparse, int *n_failed) {
    BeamModel *m = build_small(sparse);
    if (!m) return "build";
    /* A spelled sequence and one the corpus never saw: the second is scored
     * entirely through the prior's lower levels, which finalize rebuilds
     * alongside the top one. */
    const char *probe[2] = { SMALL_TRAIN[0], "WWKWW" };
    double want[2];
    for (int p = 0; p < 2; ++p) want[p] = beam_model_log_pseq(m, probe[p]);
    const char *why = NULL;
    if (!isfinite(want[0]) || !isfinite(want[1]))
        why = "the probes must score before the experiment";

    for (long n = 0; n < 24 && !why; ++n) {
        g_alloc_fail_at = n;
        const BeamError e = beam_model_finalize(m);
        g_alloc_fail_at = -1;
        if (e != BEAM_OK) {
            (*n_failed)++;
            if (!beam_model_is_finalized(m))
                why = "a failed finalize must leave the model finalized";
            else if (!beam_model_error_is_reported())
                why = "a failed finalize must say what ran out";
        }
        for (int p = 0; p < 2 && !why; ++p)
            if (beam_model_log_pseq(m, probe[p]) != want[p])
                why = e != BEAM_OK
                    ? "a failed finalize must leave the scores untouched"
                    : "a successful re-finalize must reproduce the scores";
    }

    /* And the model is still usable afterwards, not merely unbroken. */
    if (!why && beam_model_finalize(m) != BEAM_OK)
        why = "finalize after the storm";
    for (int p = 0; p < 2 && !why; ++p)
        if (beam_model_log_pseq(m, probe[p]) != want[p]) why = "scores survive";
    beam_model_destroy(m);
    return why;
}

static void test_finalize_rolls_back_on_allocation_failure(void) {
    /*
     * Fail the Nth allocation inside `finalize` for a range of N and demand
     * that the model come out of it unchanged: still finalized, still scoring
     * the same number. An error that left the model unusable would be worse
     * than the allocation failure itself, because the counts are the only copy
     * there is and the caller may have just subtracted a cohort out of them.
     *
     * The exact N at which each internal allocation happens is not the point
     * and is not asserted; what is asserted is that whenever finalize refuses,
     * it refuses cleanly. The final check that at least one N actually failed
     * is what stops this from passing vacuously if the wrapper is ever
     * disconnected.
     *
     * Both layouts, because they finalize through different code: the dense
     * one fills every row, the sparse one builds its observed rows and the
     * prior's lower levels as separate tables.
     */
    const int before_threads = beam_model_threads();
    beam_model_set_threads(1);          /* one thread, so N is meaningful */
    int failed_dense = 0, failed_sparse = 0;
    const char *why = finalize_rollback_one(false, &failed_dense);
    if (!why) why = finalize_rollback_one(true, &failed_sparse);
    beam_model_set_threads(before_threads);

    ASSERT_MSG(why == NULL, why);
    ASSERT_MSG(failed_dense > 0 && failed_sparse > 0,
               "the injected failure must actually reach finalize in both "
               "layouts, or this test proves nothing");
    PASS();
}

/* ── A sweep that runs out of memory part-way through a call ─── */

/*
 * The whole-model analytics run one sweep per length and keep the error of
 * whichever sweep failed (`BeamWorst`, error_macros.h). Nothing made a sweep
 * fail: with every one of those loops changed to DROP the error it was
 * handed, all 483 tests of this suite passed, and so did the Python tests
 * that exercise refusals. The failure such a loop can hide is the worst kind
 * this library has -- a length left out of a sum, returned as the answer.
 *
 * A probe calls one analytic and writes what it answered into `out`, zero
 * where it wrote nothing.
 */
enum { SWEEP_OUT = 512 };
typedef BeamError (*SweepProbe)(const BeamModel *m, double *out);

static BeamError probe_entropy(const BeamModel *m, double *out) {
    return beam_model_entropy(m, out);
}
static BeamError probe_hill(const BeamModel *m, double *out) {
    return beam_model_hill_number(m, 2.0, out);
}
static BeamError probe_path_count(const BeamModel *m, double *out) {
    beam_clear_error();
    out[0] = beam_model_path_count_total(m);
    return beam_last_error();
}
static BeamError probe_accumulator_max(const BeamModel *m, double *out) {
    beam_clear_error();
    out[0] = beam_model_accumulator_max(m);
    return beam_last_error();
}
static BeamError probe_surprisal_range(const BeamModel *m, double *out) {
    return beam_model_surprisal_range(m, out, out + 1);
}
static BeamError probe_length_marginals(const BeamModel *m, double *out) {
    return beam_model_length_marginals(m, out, out + 16, out + 32, out + 48);
}
static BeamError probe_surprisal_moments(const BeamModel *m, double *out) {
    return beam_model_surprisal_moments(m, 1.0, 3u, out);
}
static BeamError probe_length_derivatives(const BeamModel *m, double *out) {
    return beam_model_length_derivatives(m, 1.0, 2u, out);
}
static BeamError probe_surprisal_tilt(const BeamModel *m, double *out) {
    return beam_model_surprisal_tilt(m, 2.0, out, out + 1, out + 2);
}
static BeamError probe_surprisal_by_depth(const BeamModel *m, double *out) {
    return beam_model_surprisal_by_depth(m, 1.0, out, out + 16);
}
static BeamError probe_spectra_by_length(const BeamModel *m, double *out) {
    return beam_model_spectra_by_length(m, false, 0u, 32u, 0.0, out, out + 300);
}
static BeamError probe_log_mellin_many(const BeamModel *m, double *out) {
    static const double qs[3] = { 0.5, 2.0, 3.0 };
    return beam_model_log_mellin_many(m, qs, 3u, out);
}
static BeamError probe_log_mellin_complex(const BeamModel *m, double *out) {
    static const double re[2] = { 0.5, 1.5 }, im[2] = { 0.25, -1.0 };
    return beam_model_log_mellin_complex(m, re, im, 2u, out, out + 8);
}
static BeamError probe_log_mellin_line(const BeamModel *m, double *out) {
    return beam_model_log_mellin_line(m, 0.5, 0.0, 0.25, 4u, out, out + 8);
}
static BeamError probe_sample(const BeamModel *m, double *out) {
    enum { DRAWS = 8, WIDTH = 7 };              /* max_length 6, and the NUL */
    char text[DRAWS * WIDTH] = { 0 };
    BeamRng rng;
    beam_rng_seed(&rng, 20261125u);
    const BeamError e = beam_model_sample(m, DRAWS, 0u, &rng, text, NULL);
    if (e == BEAM_OK)
        for (int i = 0; i < DRAWS * WIDTH; ++i) out[i] = (double)text[i];
    return e;
}
static BeamError probe_mixture_by_length(const BeamModel *m, double *out) {
    const BeamModel *both[2] = { m, m };
    return beam_mixture_log_inner_product_by_length(both, 2u, out, out + 16);
}
static BeamError probe_mixture_gram(const BeamModel *m, double *out) {
    const BeamModel *both[2] = { m, m };
    return beam_mixture_gram(both, 2u, out);
}
static BeamError probe_mixture_pairs(const BeamModel *m, double *out) {
    const BeamModel *both[2] = { m, m };
    static const uint32_t pairs[4] = { 0u, 1u, 1u, 1u };
    return beam_mixture_power_pairs(both, 2u, 0.5, pairs, 2u, out);
}

static void test_a_sweep_that_runs_out_of_memory_is_never_a_silent_answer(void) {
    /*
     * From the Nth allocation of a call onwards, every allocation fails, for
     * every N the call reaches. Each time the call must either refuse or
     * return exactly what it returns undisturbed -- some allocations are for
     * a cache the answer does not need. What it may never do is return
     * `BEAM_OK` and a different number.
     *
     * The caches are dropped before every call, so each one does the whole of
     * its work and the Nth allocation is the same one each time. One thread,
     * for the same reason, and because the wrapper's counter is not atomic.
     * That leaves the concurrent branch of `beam_model_spectra_by_length`
     * unreached: on one thread it takes its serial one.
     *
     * "At least one N refused" per analytic is what stops this passing
     * vacuously if the wrapper is ever disconnected or a probe stops
     * allocating.
     */
    static const struct { const char *name; SweepProbe call; } PROBES[] = {
        { "entropy",                    probe_entropy },
        { "hill_number",                probe_hill },
        { "path_count_total",           probe_path_count },
        { "accumulator_max",            probe_accumulator_max },
        { "surprisal_range",            probe_surprisal_range },
        { "length_marginals",           probe_length_marginals },
        { "surprisal_moments",          probe_surprisal_moments },
        { "length_derivatives",         probe_length_derivatives },
        { "surprisal_tilt",             probe_surprisal_tilt },
        { "surprisal_by_depth",         probe_surprisal_by_depth },
        { "spectra_by_length",          probe_spectra_by_length },
        { "log_mellin_many",            probe_log_mellin_many },
        { "log_mellin_complex",         probe_log_mellin_complex },
        { "log_mellin_line",            probe_log_mellin_line },
        { "sample",                     probe_sample },
        { "mixture inner product by length", probe_mixture_by_length },
        { "mixture gram",               probe_mixture_gram },
        { "mixture power pairs",        probe_mixture_pairs },
    };
    enum { N_PROBES = (int)(sizeof PROBES / sizeof PROBES[0]), MOST = 100000 };

    const int before_threads = beam_model_threads();
    beam_model_set_threads(1);
    static char why[256];
    why[0] = '\0';

    for (int sparse = 0; sparse < 2 && !why[0]; ++sparse) {
        BeamModel *m = build_small(sparse != 0);
        if (!m) { snprintf(why, sizeof why, "the model did not build"); break; }
        for (int p = 0; p < N_PROBES && !why[0]; ++p) {
            double want[SWEEP_OUT] = { 0 }, got[SWEEP_OUT];
            beam_model_drop_caches(m);
            if (PROBES[p].call(m, want) != BEAM_OK) {
                snprintf(why, sizeof why, "%s refused before anything was "
                         "made to fail", PROBES[p].name);
                break;
            }
            long refusals = 0, n = 0;
            for (; n < MOST; ++n) {
                beam_model_drop_caches(m);
                memset(got, 0, sizeof got);
                g_alloc_refused = 0;
                g_alloc_fail_at = n;
                const BeamError e = PROBES[p].call(m, got);
                g_alloc_fail_at = -1;
                if (g_alloc_refused == 0) break;   /* the call ended first */
                if (e != BEAM_OK) {
                    refusals++;
                    if (!beam_model_error_is_reported()) {
                        snprintf(why, sizeof why, "%s refused at allocation "
                                 "%ld without saying what ran out",
                                 PROBES[p].name, n);
                        break;
                    }
                } else if (memcmp(got, want, sizeof want) != 0) {
                    snprintf(why, sizeof why, "%s (%s) lost allocation %ld and "
                             "returned BEAM_OK with a different answer",
                             PROBES[p].name, sparse ? "sparse" : "dense", n);
                    break;
                }
            }
            if (!why[0] && n == MOST)
                snprintf(why, sizeof why, "%s never finished allocating",
                         PROBES[p].name);
            if (!why[0] && refusals == 0)
                snprintf(why, sizeof why, "no failed allocation made %s "
                         "refuse, so this proves nothing about it",
                         PROBES[p].name);
            /* And it answers again afterwards. */
            if (!why[0]) {
                beam_model_drop_caches(m);
                memset(got, 0, sizeof got);
                if (PROBES[p].call(m, got) != BEAM_OK
                    || memcmp(got, want, sizeof want) != 0)
                    snprintf(why, sizeof why, "%s does not answer as before "
                             "once allocation works again", PROBES[p].name);
            }
        }
        beam_model_destroy(m);
    }
    beam_model_set_threads(before_threads);
    ASSERT_MSG(why[0] == '\0', why);
    PASS();
}

/* ── The scorer and the DAG must describe the same model ─────── */

static void test_layer_weights_reproduce_the_scorer(void) {
    /*
     * `beam_model_log_pseq` walks the sequence directly; the partition
     * function, the spectrum, the sampler and the top-k all consume
     * `beam_layer_weights` plus `beam_tail_weights` instead. If the two
     * ever diverge the analytics describe a different model from the one being
     * scored, and nothing else in this file would notice.
     *
     * Walk the trellis along one known sequence and add the edge weights up.
     */
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");

    const char *seq = "CASSLGEQYF";
    uint8_t buf[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    ASSERT_MSG(beam_encode(m, seq, buf, &len), "encode");

    const uint32_t S  = beam_model_n_states(m);
    const uint32_t SK = S / A;

    double *w    = (double *)malloc((size_t)S * R * sizeof(double));
    double *tail = (double *)malloc((size_t)S * sizeof(double));
    ASSERT_MSG(w && tail, "scratch");

    /* The walk starts in the all-sentinel state. */
    uint32_t state = S - 1u;
    double raw = 0.0;
    for (uint32_t i = 0; i < len; i++) {
        beam_layer_weights(m, i, len, w, NULL);
        raw += w[(size_t)state * R + buf[i]];
        state = (state % SK) * A + buf[i];
    }
    beam_tail_weights(m, len, tail);
    raw += tail[state];
    free(w); free(tail);

    const double want = raw + beam_model_log_length_prior(m, len)
                            - beam_model_log_partition(m, len);
    const double got = beam_model_log_pseq(m, seq);
    ASSERT_MSG(isfinite(got) && isfinite(want), "both must be finite");
    ASSERT_MSG(fabs(want - got) < 1e-9,
               "the DAG's edge weights must sum to the scorer's own answer");

    beam_model_destroy(m);
    PASS();
}

/* ── Scoring ─────────────────────────────────────────────────── */

static void test_scores_are_finite_and_ordered(void) {
    /* An ending the corpus never produced is improbable, not impossible:
     * the C-anchored row that scores it is resolved through its parents,
     * which carry the prior's mass. */
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const double seen = beam_model_log_pseq(m, "CASSLGEQYF");
    const double rare = beam_model_log_pseq(m, "CASSLGEQYW");
    ASSERT_MSG(isfinite(seen) && isfinite(rare), "both scoreable");
    ASSERT_MSG(seen > rare, "a trained sequence must beat an unseen ending");
    beam_model_destroy(m);
    PASS();
}

static void test_c_anchor_penalises_a_bad_terminus(void) {
    /* This is the property a single left-to-right chain cannot have: by the
     * final position it has no strong opinion, while the C-anchored expert
     * has a very strong one. */
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const double good = beam_model_log_pseq(m, "CASSLGEQYF");
    const double bad = beam_model_log_pseq(m, "CASSLGEQYW");
    ASSERT_MSG(isfinite(bad), "an unseen terminus is improbable, not impossible");
    ASSERT_MSG(good - bad > log(100.0),
               "swapping the terminal residue should cost orders of magnitude");

    /* And the C-anchored term at the last position carries that cost by
     * itself, which is the claim above. The total alone would also pass if
     * only the depth-indexed forward chain objected. */
    double fg[BEAM_LENGTH_BUFFER], bg[BEAM_LENGTH_BUFFER];
    double fb[BEAM_LENGTH_BUFFER], bb[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    ASSERT_MSG(beam_model_explain(m, "CASSLGEQYF", fg, bg, &len) == BEAM_OK
               && beam_model_explain(m, "CASSLGEQYW", fb, bb, &len) == BEAM_OK,
               "explain");
    ASSERT_MSG(bg[len - 1u] - bb[len - 1u] > log(100.0),
               "the C anchor alone must penalise the bad terminus");
    beam_model_destroy(m);
    PASS();
}

static void test_rejects_unusable_sequences(void) {
    /* The three things that are still impossible: a character outside the
     * alphabet, the empty string, and a length past max_length. A length the
     * corpus never produced is not among them -- the length prior gives it
     * mass -- and neither is junk spelled from the right alphabet. */
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    ASSERT_MSG(beam_model_log_pseq(m, "CASSBGEQYF") == -INFINITY, "not an AA");
    ASSERT_MSG(beam_model_log_pseq(m, "") == -INFINITY, "empty");
    ASSERT_MSG(beam_model_log_pseq(m, "CASSLGEQYFCAS") == -INFINITY,
               "13 residues is past max_length");
    const double short6 = beam_model_log_pseq(m, "CASSLG");
    ASSERT_MSG(isfinite(short6), "a length never observed is still possible");
    ASSERT_MSG(short6 < beam_model_log_pseq(m, "CASSLGEQYF"),
               "and less probable than a sequence the corpus spelled");
    ASSERT_MSG(isfinite(beam_model_log_pseq(m, "WWWWWWWWWWWW")),
               "and junk at max_length is improbable, not impossible");
    beam_model_destroy(m);
    PASS();
}

static void test_batch_matches_scalar(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    double out[N_TRAIN];
    ASSERT_MSG(beam_model_log_pseq_batch(m, TRAIN, N_TRAIN, out) == BEAM_OK,
               "batch");
    for (uint32_t i = 0; i < N_TRAIN; i++) {
        ASSERT_MSG(fabs(out[i] - beam_model_log_pseq(m, TRAIN[i])) < 1e-12,
                   "batch must match scalar exactly");
    }
    beam_model_destroy(m);
    PASS();
}

/* The packed form is log_pseq on each span of one buffer: bit for bit, for
 * the sequences it can read and the ones it cannot, and a NUL byte inside a
 * span makes it unreadable instead of ending it. Offsets outside the buffer
 * or running backwards are refused before a byte is read. */
static void test_packed_matches_scalar_and_refuses_bad_offsets(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *extra[] = {"", "CASSLGEQYFAAA", "CASSXF", "cassf", "C"};
    enum { NE = 5 };
    char data[4096];
    int64_t off[N_TRAIN + NE + 2];
    const char *seqs[N_TRAIN + NE];
    uint64_t n = 0, at = 0;
    off[0] = 0;
    for (uint32_t i = 0; i < N_TRAIN + NE; i++) {
        const char *s = i < N_TRAIN ? TRAIN[i] : extra[i - N_TRAIN];
        const size_t k = strlen(s);
        memcpy(data + at, s, k);
        at += k;
        seqs[n] = s;
        off[++n] = (int64_t)at;
    }
    /* one more span with a NUL inside it: "CAS\0SF" */
    memcpy(data + at, "CAS\0SF", 6);
    at += 6;
    off[n + 1] = (int64_t)at;
    double out[N_TRAIN + NE + 1];
    ASSERT_MSG(beam_model_log_pseq_packed(m, data, at, off, n + 1, out) == BEAM_OK,
               "packed");
    for (uint64_t i = 0; i < n; i++) {
        const double want = beam_model_log_pseq(m, seqs[i]);
        ASSERT_MSG(memcmp(&out[i], &want, sizeof want) == 0,
                   "packed must match scalar to the bit");
    }
    ASSERT_MSG(out[n] == -INFINITY, "a NUL inside a span makes it unreadable");

    int64_t bad[3] = {0, 8, 4};
    ASSERT_MSG(beam_model_log_pseq_packed(m, data, at, bad, 2, out)
               == BEAM_ERR_PARAM_OUT_OF_RANGE, "decreasing offsets are refused");
    int64_t past[2] = {0, (int64_t)at + 1};
    ASSERT_MSG(beam_model_log_pseq_packed(m, data, at, past, 1, out)
               == BEAM_ERR_PARAM_OUT_OF_RANGE, "a span past the data is refused");
    int64_t neg[2] = {-1, 3};
    ASSERT_MSG(beam_model_log_pseq_packed(m, data, at, neg, 1, out)
               == BEAM_ERR_PARAM_OUT_OF_RANGE, "a negative offset is refused");
    beam_model_destroy(m);
    PASS();
}

static void test_explain_reconstructs_the_score(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *seq = "CASSLGEQYF";
    double fwd[BEAM_LENGTH_BUFFER], bwd[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    ASSERT_MSG(beam_model_explain(m, seq, fwd, bwd, &len) == BEAM_OK, "explain");
    ASSERT_MSG(len == strlen(seq), "length");

    const BeamModelConfig *c = beam_model_config(m);
    double raw = 0.0;
    for (uint32_t i = 0; i < len; i++)
        raw += c->weight_forward * fwd[i] + c->weight_backward * bwd[i];
    const double want = raw + beam_model_log_length_prior(m, len)
                            - beam_model_log_partition(m, len);
    ASSERT_MSG(fabs(want - beam_model_log_pseq(m, seq)) < 1e-9,
               "the decomposition must reconstruct the score, not approximate it");

    /* Every training sequence starts with C, so the N-anchored expert must be
     * essentially certain at position 0. The mirror claim about the C anchor
     * at the last position needs a real corpus and is checked in the Python
     * suite, not against twelve hand-written strings. */
    ASSERT_MSG(fwd[0] > -0.05, "N anchor should be near-certain at position 0");
    beam_model_destroy(m);
    PASS();
}

/* ── The partition function, by exhaustive enumeration ───────── */

static void test_partition_normalises(void) {
    /* Sum P(s) over EVERY string the model admits: all 8,420 amino-acid
     * strings of length 1 to 3. Any error in a context packing, in the
     * backward lag, or in the sink weights shows up here and nowhere cheaper.
     *
     * Each length is checked on its own as well as in total, because the
     * total is also 1 when a length's conditional is wrong in a way the length
     * prior happens to cancel. Order 2 fills a whole context with residues at
     * length 3; order 3 never does, so its contexts always carry a sentinel.
     * Both are asked. */
    const char *tiny[] = { "CAS", "CAF", "GAS", "CQS", "CAS", "SAS", "CA" };
    const double tw[] = { 5, 3, 2, 4, 1, 2, 3 };
    for (uint8_t order = 2; order <= 3; ++order) {
        BeamModel *m = build_tiny(order, 3, tiny, tw, 7);
        ASSERT_MSG(m != NULL, "build");
        uint32_t n = 0;
        uint8_t *lens = NULL;
        double *lp = score_every_string(m, AMINO, 3, &n, &lens);
        ASSERT_MSG(lp && n == 8420u, "enumerate");
        double per[4] = {0}, total = 0.0;
        uint32_t infinite = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (!isfinite(lp[i])) { infinite++; continue; }
            total += exp(lp[i]);
            per[lens[i]] += exp(lp[i] - beam_model_log_length_prior(m, lens[i]));
        }
        free(lp); free(lens);
        beam_model_destroy(m);
        ASSERT_MSG(infinite == 0u, "every string over the alphabet has mass");
        for (uint32_t L = 1; L <= 3u; ++L)
            ASSERT_MSG(fabs(per[L] - 1.0) < 1e-9,
                       "P(s | L) must sum to 1 over every string of length L");
        ASSERT_MSG(fabs(total - 1.0) < 1e-9,
                   "P(s) must sum to 1 over the whole support");
    }
    PASS();
}

static void test_length_prior_normalises(void) {
    /* Checked against the documented formula, computed here from the corpus
     * itself rather than read back from the model:
     *
     *     P(L) = (n_L + alpha_length / max_length) / (N + alpha_length)
     *
     * with n_L the weight observed at length L and N the total. The order is
     * irrelevant to the length prior, so the cheapest one is used. */
    BeamModel *m = build(2, 27);
    ASSERT_MSG(m != NULL, "build");
    const double a = beam_model_config(m)->alpha_length;
    double nl[28] = {0}, big_n = 0.0;
    for (uint32_t i = 0; i < N_TRAIN; ++i) {
        nl[strlen(TRAIN[i])] += WEIGHT[i];
        big_n += WEIGHT[i];
    }
    ASSERT_MSG(beam_model_log_length_prior(m, 0) == -INFINITY,
               "length 0 has no mass");
    double total = 0.0, worst = 0.0;
    for (uint32_t L = 1; L <= 27; L++) {
        const double p = exp(beam_model_log_length_prior(m, L));
        const double want = (nl[L] + a / 27.0) / (big_n + a);
        const double rel = fabs(p - want) / want;
        if (!(rel <= worst)) worst = rel;
        total += p;
    }
    ASSERT_MSG(worst < 1e-12, "every length's prior must follow the formula");
    ASSERT_MSG(fabs(total - 1.0) < 1e-12, "length prior must sum to 1");
    beam_model_destroy(m);
    PASS();
}

/* ── Support size ────────────────────────────────────────────── */

static void test_support_is_all_of_sequence_space(void) {
    /* Documented, not desired, and the reason path_count carries a warning:
     * the hierarchical prior leaves every cell positive, so nothing is dead
     * and the support at length L is exactly 20^L whatever was observed. This
     * number describes the prior, not the grammar, and must never be quoted
     * as a diversity. */
    const char *tiny[] = { "CAS", "CAF", "GAS", "CQS" };
    const double tw[] = { 5, 3, 2, 4 };
    BeamModel *m = build_tiny(3, 5, tiny, tw, 4);
    ASSERT_MSG(m != NULL, "build");
    double want = 1.0, total = 0.0;
    for (uint32_t L = 1; L <= 5u; ++L) {
        want *= 20.0;
        total += want;
        ASSERT_MSG(fabs(beam_model_path_count(m, L) - want) <= 1e-12 * want,
                   "the support at length L is exactly 20^L");
    }
    ASSERT_MSG(fabs(beam_model_path_count_total(m) - total) <= 1e-12 * total,
               "and the total support is their sum");
    beam_model_destroy(m);
    PASS();
}


/* ── The live structure: its invariants and its cache ────────── */

/*
 * Under the hierarchical prior no cell is -inf, so every state a layer can
 * reach is live and every edge bit is set: the frontier is a function of the
 * alphabet, the order and the length alone. What these tests guard is that
 * the frontier still says so correctly at every order, and that the cache
 * holding it is managed correctly, because nothing downstream can tell a
 * stale frontier from a fresh one when both are complete.
 */

/**
 * The frontier's own claims, checked against the tables it read them from.
 *
 * The claim that matters is the edge mask: `path_count` and `topology` no
 * longer look at a single weight VALUE, they read the twenty bits the
 * frontier distilled while it was discovering reachability. A wrong bit on a
 * state that carries no mass changes no published number today, so nothing
 * downstream can catch it -- `beam_live_selfcheck` recomputes every one of
 * them from `beam_state_weights` and compares.
 *
 * ORDERS 2, 3 AND 4. Order 4 is the default and is where every reference
 * value in this project was captured, which is exactly why it cannot be the
 * only order tested: the last defect in this area was verified exhaustively
 * over all 194,481 states at order 4 and drove every partition function to
 * -inf at order 2.
 */
static void test_live_frontier_invariants_hold_at_every_order(void) {
    /* Length 6 is past every order's context, so every length from 5 on has
     * states holding four real residues; longer lengths repeat the same
     * layers at an order-4 cost that is now the whole state space. */
    static const char *SEQ[] = {
        "CASSLF", "CASSQF", "CASLAF", "CASSPF", "CTTGWF", "CASRDF",
    };
    for (uint8_t order = 2; order <= 4; ++order) {
        BeamModel *m = build_tiny(order, 6, SEQ, NULL, 6);
        ASSERT_MSG(m != NULL, "build");
        for (uint32_t L = 1; L <= 6; ++L) {
            /* The prior may not leave a length dead; one it did has no
             * frontier to check and fails here without a verdict. */
            const bool live = beam_length_live(m, L);
            const BeamLiveCheck rc = live ? beam_live_selfcheck(m, L)
                                          : BEAM_LIVE_OK;
            if (!live || rc != BEAM_LIVE_OK) {
                printf("FAIL: order %u length %u: %s\n",
                       (unsigned)order, (unsigned)L,
                       live ? beam_live_check_name(rc)
                            : "the prior left the length dead");
                fail_count++;
                beam_model_destroy(m);
                return;
            }
        }
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * The cache answers the same thing the uncached build does.
 *
 * Run every length twice: the first call fills the cache, the second reads
 * it. Exact `double` equality, because a cache that returns a slightly
 * different number is not a cache.
 */
static void test_live_cache_returns_identical_answers(void) {
    static const char *SEQ[] = { "CASSF", "CASSY", "CTTGW", "CASSW" };
    for (uint8_t order = 2; order <= 4; ++order) {
        BeamModel *m = build_tiny(order, 5, SEQ, NULL, 4);
        ASSERT_MSG(m != NULL, "build");
        for (uint32_t L = 1; L <= 5; ++L) {
            const double cold = beam_model_path_count(m, L);
            const double warm = beam_model_path_count(m, L);
            ASSERT_MSG(cold == warm, "cached path_count must be identical");
            double n0 = 0.0, e0 = 0.0, n1 = 0.0, e1 = 0.0;
            ASSERT_MSG(beam_model_topology(m, L, &n0, &e0, NULL) == BEAM_OK,
                       "topology");
            ASSERT_MSG(beam_model_topology(m, L, &n1, &e1, NULL) == BEAM_OK,
                       "topology again");
            ASSERT_MSG(n0 == n1 && e0 == e1,
                       "cached topology must be identical");
        }
        ASSERT_MSG(beam_live_cache_entries(m) > 0,
                   "something should have been cached");
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * Every mutation drops the cache, and the answer afterwards is the answer of
 * a model built that way from the start.
 *
 * The second half is what makes this a real test. Checking that the cache
 * emptied only proves a pointer was freed; checking that the analytics now
 * report what an independently built model reports proves they did not
 * quietly keep answering questions about the model as it used to be.
 *
 * The comparison is the entropy rather than `path_count`: every model's
 * support is now 20^L, so a count could not tell the old model from the new
 * one. The entropy sweeps through the same cached frontier and depends on
 * every weight, and the counts here are whole numbers, so a model grown by
 * `observe` or restored by `subtract` has the same counts as a fresh build
 * to the bit, and the same entropy.
 *
 * Order 3 and length 6, because the frontier is complete at every order
 * under the prior and an order-4 one costs 21 times as much to build for the
 * same question.
 */
/* ── The other model of an add, a subtract or a posterior ────── */

static const char *const OP_A[] = {
    "CASSLF", "CASSQF", "CASLAF", "CASSLGF", "CSARDF", "CASSPGQF",
};
static const char *const OP_B[] = {
    "CTTGWF", "CASSLF", "CASSYEQF", "CSVEDF",
};
static const double OP_WA[] = { 5, 3, 2, 4, 1, 2 };
static const double OP_WB[] = { 2, 1, 3, 1 };

typedef enum { OP_ADD, OP_SUBTRACT, OP_POSTERIOR } ModelOp;
static const char *const OP_NAME[] = { "add", "subtract", "posterior" };

/* The target is A alone, or A + B where the operation takes B away again. */
static BeamModel *op_target(ModelOp op) {
    BeamModel *m = build_tiny(3, 9, OP_A, OP_WA, 6);
    if (m && op == OP_SUBTRACT
        && (beam_model_observe(m, OP_B, OP_WB, 4) != BEAM_OK
            || beam_model_finalize(m) != BEAM_OK)) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static BeamError op_apply(ModelOp op, BeamModel *m, const BeamModel *o) {
    const BeamError e = op == OP_ADD ? beam_model_add(m, o)
                      : op == OP_SUBTRACT ? beam_model_subtract(m, o)
                      : beam_model_posterior(m, o, 7.5);
    return e != BEAM_OK ? e : beam_model_finalize(m);
}

/* Everything a finished model's numbers hang from, to be compared bitwise. */
typedef struct {
    double alpha[8], alpha_length, total_weight;
    double log_z[16], log_pi[16], score[10];
    uint64_t rows[2 * 9], cells[2 * 9];
    uint64_t n_observed;
} OpAnswer;

static bool op_answer(const BeamModel *m, OpAnswer *a) {
    memset(a, 0, sizeof *a);
    for (uint32_t k = 0; k <= m->order && k < 8u; ++k) a->alpha[k] = m->cfg.alpha[k];
    a->alpha_length = m->cfg.alpha_length;
    a->total_weight = m->total_weight;
    a->n_observed = m->n_observed;
    for (uint32_t L = 0; L < m->n_len_slots && L < 16u; ++L) {
        a->log_z[L] = m->log_z[L];
        a->log_pi[L] = m->log_pi[L];
    }
    for (uint32_t k = 0; k < 6u; ++k) a->score[k] = beam_model_log_pseq(m, OP_A[k]);
    for (uint32_t k = 0; k < 4u; ++k) a->score[6u + k] = beam_model_log_pseq(m, OP_B[k]);
    return beam_model_depth_occupancy(m, a->rows, a->cells) == BEAM_OK;
}

/* ── Expanding a frozen count table ──────────────────────────── */

/* Sequences random enough to put hundreds of contexts at every depth. */
static BeamModel *build_many_rows(void) {
    enum { N = 400, LMAX = 12 };
    static char text[N][LMAX + 1];
    static const char *seqs[N];
    static const char AAS[] = "ACDEFGHIKLMNPQRSTVWY";
    BeamRng rng;
    beam_rng_seed(&rng, 20261128u);
    for (int i = 0; i < N; ++i) {
        const uint32_t len = 6u + (uint32_t)(beam_rng_next(&rng) % 7u);
        for (uint32_t j = 0; j < len; ++j)
            text[i][j] = AAS[beam_rng_next(&rng) % 20u];
        text[i][len] = '\0';
        seqs[i] = text[i];
    }
    return build_tiny(2, LMAX, seqs, NULL, N);
}

/* The same kind of corpus under clone sizes: weights that repeat, as counts
 * do, and some that are not whole numbers. */
static BeamModel *build_many_rows_weighted(void) {
    enum { N = 400, LMAX = 12 };
    static char text[N][LMAX + 1];
    static const char *seqs[N];
    static double w[N];
    static const char AAS[] = "ACDEFGHIKLMNPQRSTVWY";
    BeamRng rng;
    beam_rng_seed(&rng, 20261129u);
    for (int i = 0; i < N; ++i) {
        const uint32_t len = 6u + (uint32_t)(beam_rng_next(&rng) % 7u);
        for (uint32_t j = 0; j < len; ++j)
            text[i][j] = AAS[beam_rng_next(&rng) % 20u];
        text[i][len] = '\0';
        seqs[i] = text[i];
        const uint32_t r = (uint32_t)(beam_rng_next(&rng) % 16u);
        w[i] = r < 9u ? 1.0 : r < 12u ? 2.0 : r < 14u ? 7.0 : r == 14u ? 2.5 : 131.0;
    }
    return build_tiny(2, LMAX, seqs, w, N);
}

/**
 * A thaw allocates each partition once, at its size.
 *
 * A frozen table knows how many rows it holds, and one pass over its row ids
 * says how many fall in each partition. Thawing used to ignore that: it
 * inserted row by row into partitions that started at eight rows and doubled,
 * copying what they held at every doubling, and then copied each once more
 * to trim the slack. On the foundation model that was 1.3 gigabytes asked of
 * the allocator, and copied, to build a 427 MB table, twice per load.
 *
 * What is asked for must be the table, its directory, and small change. And
 * the table must be the one the row-by-row insertion builds: the same rows
 * in the same slots, bit for bit.
 */
static void test_a_thaw_allocates_each_partition_once_at_its_size(void) {
    BeamModel *m = build_many_rows();
    ASSERT_MSG(m != NULL, "build");
    ASSERT_MSG(m->counts_frozen, "a finished model's counts are frozen");
    uint32_t wrong = 0;
    uint64_t largest = 0;
    for (int dir = 0; dir < 2; ++dir) {
        BeamSparseRows t;
        g_alloc_asked = 0;
        g_alloc_counting = true;
        const BeamError e = beam_model_thaw_count_table(m, (BeamDir)dir, &t);
        g_alloc_counting = false;
        const unsigned long long asked = g_alloc_asked;
        ASSERT_MSG(e == BEAM_OK, beam_error_message());

        /* The reference: every row inserted as it comes, nothing reserved. */
        BeamSparseRows ref;
        ASSERT_MSG(beam_sparse_init(&ref, t.n_dense_rows, t.n_parts, t.stride,
                                    true) == BEAM_OK, "reference table");
        BeamFrozenCursor c;
        beam_frozen_cursor_init(&c, &m->frz[dir]);
        double row[BEAM_MAX_RESIDUES];
        uint32_t id = 0;
        bool built = true;
        while (beam_frozen_cursor_next(&c, &id, row)) {
            double *dst = beam_sparse_row_mut(&ref, id, id / m->n_ctx, true);
            if (!dst) { built = false; break; }
            memcpy(dst, row, (size_t)t.stride * sizeof *row);
        }

        uint64_t table = 0;
        bool exact = true, same = built;
        for (uint32_t p = 0; p < t.n_parts; ++p) {
            const uint32_t n = t.size[p];
            if (n > largest) largest = n;
            table += (uint64_t)n * (t.stride * sizeof(double) + sizeof(uint32_t));
            exact = exact && t.capacity[p] == n;
            same = same && ref.size[p] == n
                && (n == 0u
                    || (memcmp(t.row_ids[p], ref.row_ids[p],
                               (size_t)n * sizeof(uint32_t)) == 0
                        && memcmp(t.values[p], ref.values[p],
                                  (size_t)n * t.stride * sizeof(double)) == 0));
        }
        same = same && memcmp(t.index, ref.index,
                              (size_t)t.n_dense_rows * sizeof(uint32_t)) == 0;
        const uint64_t directory = (uint64_t)t.n_dense_rows * sizeof(uint32_t);
        if (!exact || !same || asked > table + directory + 4096u) {
            printf("    direction %d: asked %llu bytes for a table of %llu and "
                   "a directory of %llu; exact=%d same=%d\n", dir, asked,
                   (unsigned long long)table, (unsigned long long)directory,
                   exact, same);
            wrong++;
        }
        beam_sparse_destroy(&ref);
        beam_sparse_destroy(&t);
    }
    beam_model_destroy(m);
    ASSERT_MSG(largest > 100u, "no partition outgrew its first allocation by "
                               "much, so there was no growth to save and this "
                               "proves nothing");
    ASSERT_MSG(wrong == 0, "a thaw asked for more than the table it built, or "
                           "built another table than row-by-row insertion");
    PASS();
}

/**
 * The strengths do not depend on how a row's term of the evidence is taken.
 *
 * The fit evaluates the evidence about ninety times per level, and a row's
 * term in it depends on the row only through its total. The totals repeat --
 * most rows of a repertoire hold one, two or three observations -- so the
 * term is computed once per distinct total and read back for each row. That
 * must change nothing: the same function of the same numbers, added in the
 * same order. One model is built each way, with whole and with fractional
 * weights, and the strengths, the partition functions and every finalized
 * row have to be the same bytes.
 */
static void test_the_strengths_do_not_depend_on_sharing_a_rows_term(void) {
    uint32_t wrong = 0;
    for (int weighted = 0; weighted < 2; ++weighted) {
        BeamModel *built[2] = { NULL, NULL };
        for (int share = 0; share < 2; ++share) {
            beam_finalize_share_row_terms(share == 1);
            built[share] = weighted ? build_many_rows_weighted()
                                    : build_many_rows();
        }
        beam_finalize_share_row_terms(true);
        ASSERT_MSG(built[0] && built[1], "build");
        const BeamModel *a = built[0], *b = built[1];
        ASSERT_MSG(a->cfg.alpha_auto, "the strengths were not fitted, so this "
                                      "proves nothing");
        const uint32_t nres = a->n_residues;
        if (memcmp(a->cfg.alpha, b->cfg.alpha, sizeof a->cfg.alpha) != 0
            || memcmp(&a->cfg.alpha_length, &b->cfg.alpha_length, sizeof(double)) != 0
            || memcmp(a->log_z, b->log_z, a->n_len_slots * sizeof(double)) != 0
            || memcmp(a->log_pi, b->log_pi, a->n_len_slots * sizeof(double)) != 0) {
            printf("    %s weights: strengths per row", weighted ? "fractional" : "whole");
            for (uint32_t k = 0; k <= a->order; ++k) printf(" %.17g", a->cfg.alpha[k]);
            printf(", shared");
            for (uint32_t k = 0; k <= b->order; ++k) printf(" %.17g", b->cfg.alpha[k]);
            printf("\n");
            wrong++;
        }
        for (int dir = 0; dir < 2; ++dir)
            for (uint32_t d = 0; d < a->max_len; ++d)
                for (uint32_t c = 0; c < a->n_ctx; ++c) {
                    const BeamLogRow ra = beam_lp_row(a, (BeamDir)dir, d, c);
                    const BeamLogRow rb = beam_lp_row(b, (BeamDir)dir, d, c);
                    double va[BEAM_MAX_RESIDUES], vb[BEAM_MAX_RESIDUES];
                    beam_log_row_into(&ra, nres, va);
                    beam_log_row_into(&rb, nres, vb);
                    if (memcmp(va, vb, (size_t)nres * sizeof(double)) != 0) wrong++;
                }
        beam_model_destroy(built[0]);
        beam_model_destroy(built[1]);
    }
    ASSERT_MSG(wrong == 0, "a strength or a finalized row changed with how a "
                           "row's term of the evidence was computed");
    PASS();
}

/* Whether two finalized models are the same bytes: the strengths, the length
 * prior, the partition functions and every row of both tables. */
static bool same_finalized_bytes(const BeamModel *a, const BeamModel *b) {
    if (memcmp(a->cfg.alpha, b->cfg.alpha, sizeof a->cfg.alpha) != 0
        || memcmp(&a->cfg.alpha_length, &b->cfg.alpha_length, sizeof(double)) != 0
        || memcmp(a->log_z, b->log_z, a->n_len_slots * sizeof(double)) != 0
        || memcmp(a->log_pi, b->log_pi, a->n_len_slots * sizeof(double)) != 0)
        return false;
    const uint32_t nres = a->n_residues;
    for (int dir = 0; dir < 2; ++dir)
        for (uint32_t d = 0; d < a->max_len; ++d)
            for (uint32_t c = 0; c < a->n_ctx; ++c) {
                const BeamLogRow ra = beam_lp_row(a, (BeamDir)dir, d, c);
                const BeamLogRow rb = beam_lp_row(b, (BeamDir)dir, d, c);
                double va[BEAM_MAX_RESIDUES], vb[BEAM_MAX_RESIDUES];
                beam_log_row_into(&ra, nres, va);
                beam_log_row_into(&rb, nres, vb);
                if (memcmp(va, vb, (size_t)nres * sizeof(double)) != 0)
                    return false;
            }
    return true;
}

/* One clonal family as a clone-assignment method builds it: copies of one
 * nucleotide sequence with a few substitutions each, every one counted ten
 * times. Counts and parents repeat from cell to cell, which is the case the
 * sharing of a cell's term is for. */
static BeamModel *build_one_family(void) {
    enum { N = 24, LEN = 36 };
    static char text[N][LEN + 1];
    static const char *seqs[N];
    static double w[N];
    static const char NTS[] = "ACGT";
    BeamRng rng;
    beam_rng_seed(&rng, 20261212u);
    for (uint32_t j = 0; j < LEN; ++j) text[0][j] = NTS[beam_rng_next(&rng) % 4u];
    for (int i = 0; i < N; ++i) {
        if (i) memcpy(text[i], text[0], LEN);
        for (int s = 0; i && s < 3; ++s)
            text[i][beam_rng_next(&rng) % LEN] = NTS[beam_rng_next(&rng) % 4u];
        text[i][LEN] = '\0';
        seqs[i] = text[i];
        w[i] = 10.0;
    }
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 3;
    cfg.max_length = LEN;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs, w, N) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/**
 * The strengths do not depend on how a cell's term of the evidence is taken,
 * and taking it once per distinct cell is less work.
 *
 * A cell's term depends on the cell only through its count and its parent's
 * probability, and those repeat as the row totals do: where every sequence
 * is counted ten times and most contexts back off to the same parent, a
 * family's few hundred cells are a few dozen distinct pairs. So the term is
 * computed once per pair and read back for each cell, added in the cells'
 * own order -- the same doubles in the same order, and so the same bytes.
 *
 * Both halves are held. The bytes alone would pass on a switch that did
 * nothing, so the terms the fit computed are counted too.
 */
static void test_the_strengths_do_not_depend_on_sharing_a_cells_term(void) {
    typedef BeamModel *(*Builder)(void);
    const Builder builders[3] = { build_one_family, build_many_rows,
                                  build_many_rows_weighted };
    const char *const names[3] = { "one family", "whole weights",
                                   "fractional weights" };
    uint32_t wrong = 0;
    unsigned long long family_terms[2] = { 0, 0 };
    for (int which = 0; which < 3; ++which) {
        BeamModel *built[2] = { NULL, NULL };
        for (int share = 0; share < 2; ++share) {
            beam_finalize_share_cell_terms(share == 1);
            beam_finalize_fit_terms_reset();
            built[share] = builders[which]();
            if (which == 0) family_terms[share] = beam_finalize_fit_terms();
        }
        beam_finalize_share_cell_terms(true);
        ASSERT_MSG(built[0] && built[1], "build");
        ASSERT_MSG(built[0]->cfg.alpha_auto, "the strengths were not fitted, "
                                             "so this proves nothing");
        if (!same_finalized_bytes(built[0], built[1])) {
            printf("    %s: strengths per cell", names[which]);
            for (uint32_t k = 0; k <= built[0]->order; ++k)
                printf(" %.17g", built[0]->cfg.alpha[k]);
            printf(", shared");
            for (uint32_t k = 0; k <= built[1]->order; ++k)
                printf(" %.17g", built[1]->cfg.alpha[k]);
            printf("\n");
            wrong++;
        }
        beam_model_destroy(built[0]);
        beam_model_destroy(built[1]);
    }
    ASSERT_MSG(wrong == 0, "a strength or a finalized row changed with how a "
                           "cell's term of the evidence was computed");
    ASSERT_MSG(family_terms[0] > 0, "the fit counted no terms at all, so the "
                                    "comparison below proves nothing");
    if (!(family_terms[1] * 2u <= family_terms[0]))
        printf("    one family: %llu terms per cell, %llu shared\n",
               family_terms[0], family_terms[1]);
    ASSERT_MSG(family_terms[1] * 2u <= family_terms[0],
               "sharing a cell's term did not halve the terms a family's fit "
               "computes");
    PASS();
}

/**
 * Finalizing a small model asks the allocator for a small model's worth.
 *
 * Every finalized table is offered the dictionary form, and the pass that
 * learns its distinct values used to take scratch for the worst case the
 * form allows -- 65,536 distinct values -- whatever the table held. A clonal
 * family's table is a few hundred cells, and a finalize packs eight tables,
 * so each build asked for four megabytes of dictionary to hold a few dozen
 * values, and a clone-assignment method builds thousands of them.
 *
 * Held as what one re-finalize asks `malloc` for in all, against four
 * worst-case dictionaries: it used to ask for eight of those on their own.
 * What is left is the model's own -- the count tables it thaws, the homes of
 * its rows, a layer of weights for each length it sums -- and comes to
 * about half the bound, which is loose because how the lengths are summed
 * is the thread plan's to say: 0.76 to 1.0 MB over the plans tried.
 */
static void test_a_small_finalize_asks_for_scratch_its_own_size(void) {
    BeamModel *m = build_one_family();
    ASSERT_MSG(m, "build");
    const BeamModelConfig cfg = m->cfg;
    g_alloc_asked = 0;
    g_alloc_counting = true;
    const BeamError e = beam_model_set_prior(m, cfg.alpha, cfg.order + 1u,
                                             cfg.alpha_length);
    g_alloc_counting = false;
    const unsigned long long asked = g_alloc_asked;
    const unsigned long long own = beam_model_memory_bytes(m);
    beam_model_destroy(m);
    ASSERT_MSG(e == BEAM_OK, "re-finalize");
    const unsigned long long one_dictionary =
        (unsigned long long)BEAM_PACK_MAX_DICT * sizeof(double);
    printf("    asked for %llu bytes; the model is %llu, one worst-case "
           "dictionary %llu\n", asked, own, one_dictionary);
    ASSERT_MSG(asked < 4u * one_dictionary,
               "a re-finalize of a small family asked for worst-case "
               "dictionaries of scratch");
    PASS();
}

/**
 * A finalized table does not depend on how many threads built it.
 *
 * Smoothing blends every observed row with its parent, and the rows of one
 * depth are blended at once. Each row is its own arithmetic, so the team
 * cannot change a bit of it -- but the rows are written into slots handed
 * out beforehand, and a row written to another's slot, or blended against
 * another depth's parents, is exactly what this would show. Every row of
 * every depth is read back, in both directions, with the strengths and the
 * partition functions that were computed from them.
 */
static void test_finalized_tables_do_not_depend_on_the_thread_count(void) {
    const int before = beam_model_threads();
    static const int TEAMS[3] = { 1, 4, 7 };
    BeamModel *built[3] = { NULL, NULL, NULL };
    for (int t = 0; t < 3; ++t) {
        beam_model_set_threads(TEAMS[t]);
        built[t] = build_many_rows();
    }
    beam_model_set_threads(before);
    ASSERT_MSG(built[0] && built[1] && built[2], "build");

    const BeamModel *ref = built[0];
    const uint32_t nres = ref->n_residues;
    uint32_t wrong = 0, rows = 0, present = 0;
    for (int t = 1; t < 3; ++t) {
        const BeamModel *m = built[t];
        if (memcmp(ref->cfg.alpha, m->cfg.alpha, sizeof ref->cfg.alpha) != 0
            || memcmp(ref->log_z, m->log_z, ref->n_len_slots * sizeof(double)) != 0
            || memcmp(ref->log_pi, m->log_pi, ref->n_len_slots * sizeof(double)) != 0)
            wrong++;
        for (int dir = 0; dir < 2; ++dir)
            for (uint32_t d = 0; d < ref->max_len; ++d)
                for (uint32_t c = 0; c < ref->n_ctx; ++c) {
                    const BeamLogRow a = beam_lp_row(ref, (BeamDir)dir, d, c);
                    const BeamLogRow b = beam_lp_row(m, (BeamDir)dir, d, c);
                    double va[BEAM_MAX_RESIDUES], vb[BEAM_MAX_RESIDUES];
                    beam_log_row_into(&a, nres, va);
                    beam_log_row_into(&b, nres, vb);
                    rows++;
                    if (a.present != b.present
                        || memcmp(va, vb, (size_t)nres * sizeof(double)) != 0)
                        wrong++;
                }
    }
    /* Observed rows, which are the ones that are blended. */
    uint64_t occ_rows[2 * 12], occ_cells[2 * 12];
    if (ref->max_len <= 12u
        && beam_model_depth_occupancy(ref, occ_rows, occ_cells) == BEAM_OK)
        for (uint32_t k = 0; k < 2u * ref->max_len; ++k)
            present += (uint32_t)occ_rows[k];
    for (int t = 0; t < 3; ++t) beam_model_destroy(built[t]);
    ASSERT_MSG(rows > 0u && present > 2000u,
               "too few observed rows were compared to mean anything");
    ASSERT_MSG(wrong == 0, "a finalized row, a strength or a partition "
                           "function changed with the thread count");
    PASS();
}

/**
 * The model that is read is left as it was.
 *
 * `add`, `subtract` and `posterior` take the other model as `const`, and
 * used to cast that away to thaw its counts -- and leave them thawed. A
 * finished model's counts are frozen, at a fraction of their thawed size, so
 * every model that had ever been an operand (and `copy()` makes its source
 * one) went on holding the thawed table: the foundation went from 994 MB to
 * 1,783 MB the first time it was copied. The operand must come back frozen
 * and no larger.
 */
static void test_an_operand_is_left_frozen_and_no_larger(void) {
    uint32_t wrong = 0;
    for (int op = OP_ADD; op <= OP_POSTERIOR; ++op) {
        BeamModel *m = op_target((ModelOp)op);
        BeamModel *o = build_tiny(3, 9, OP_B, OP_WB, 4);
        ASSERT_MSG(m && o, "build");
        ASSERT_MSG(o->counts_frozen, "a finished model's counts are frozen");
        const uint64_t before = beam_model_memory_bytes(o);
        const BeamError e = op_apply((ModelOp)op, m, o);
        const uint64_t after = beam_model_memory_bytes(o);
        if (e != BEAM_OK || !o->counts_frozen || after != before) {
            printf("    %s: err=%d, operand frozen=%d, bytes %llu -> %llu [%s]\n",
                   OP_NAME[op], (int)e, (int)o->counts_frozen,
                   (unsigned long long)before, (unsigned long long)after,
                   e != BEAM_OK ? beam_error_message() : "");
            wrong++;
        }
        beam_model_destroy(m);
        beam_model_destroy(o);
    }
    ASSERT_MSG(wrong == 0u, "an operation changed the model it only reads");
    PASS();
}

/**
 * And the result is the one a thawed operand gives.
 *
 * Reading the frozen counts where they lie is a second way to walk the same
 * rows in the same order. Each operation is run twice from identical
 * operands, once with the other model as finalize left it and once with its
 * counts thawed first -- the only form these loops used to read -- and
 * everything the finished model's numbers hang from is compared bitwise.
 */
static void test_a_frozen_operand_gives_what_a_thawed_one_gives(void) {
    uint32_t wrong = 0;
    for (int op = OP_ADD; op <= OP_POSTERIOR; ++op) {
        BeamModel *m1 = op_target((ModelOp)op), *m2 = op_target((ModelOp)op);
        BeamModel *frozen = build_tiny(3, 9, OP_B, OP_WB, 4);
        BeamModel *thawed = build_tiny(3, 9, OP_B, OP_WB, 4);
        ASSERT_MSG(m1 && m2 && frozen && thawed, "build");
        ASSERT_MSG(beam_model_thaw_counts(thawed) == BEAM_OK, "thaw");
        ASSERT_MSG(frozen->counts_frozen && !thawed->counts_frozen,
                   "one operand of each kind");
        OpAnswer a1, a2;
        const bool ok = op_apply((ModelOp)op, m1, frozen) == BEAM_OK
                     && op_apply((ModelOp)op, m2, thawed) == BEAM_OK
                     && op_answer(m1, &a1) && op_answer(m2, &a2);
        if (!ok || memcmp(&a1, &a2, sizeof a1) != 0) {
            printf("    %s: ok=%d, log_z[6] %a vs %a, score %a vs %a [%s]\n",
                   OP_NAME[op], (int)ok, a1.log_z[6], a2.log_z[6], a1.score[0],
                   a2.score[0], ok ? "" : beam_error_message());
            wrong++;
        }
        /* The operation did something: the target is not what it was. */
        BeamModel *ref = op_target((ModelOp)op);
        OpAnswer a0;
        ASSERT_MSG(ref && op_answer(ref, &a0), "reference");
        if (memcmp(&a0, &a1, sizeof a0) == 0) {
            printf("    %s left the target unchanged\n", OP_NAME[op]);
            wrong++;
        }
        beam_model_destroy(ref);
        beam_model_destroy(m1); beam_model_destroy(m2);
        beam_model_destroy(frozen); beam_model_destroy(thawed);
    }
    ASSERT_MSG(wrong == 0u, "an operation's result depends on how the other "
                            "model holds its counts");
    PASS();
}

/* ── A copy: an empty model that another is added into ───────── */

static BeamModel *blank_like(const BeamModel *o) {
    BeamModelConfig cfg = o->cfg;
    if (cfg.alpha_auto)
        for (uint32_t k = 0; k <= BEAM_MAX_ORDER; ++k) cfg.alpha[k] = 1.0;
    if (cfg.alpha_length_auto) cfg.alpha_length = 1.0;
    return beam_model_new(&cfg);
}

/**
 * A copy is finalized under the strengths its source estimated.
 *
 * Adding a finished model into an empty one configured the same gives a
 * model with exactly the source's counts, so the strengths the source
 * estimated are the estimates for it too -- and estimating them is most of a
 * finalize. The copy must carry the source's strengths rather than derive
 * its own. Shown by making the two differ: the source's strengths are
 * overwritten after its finalize, which no real model's are, and the copy
 * must come out with the overwritten values, still flagged as estimated.
 */
static void test_a_copy_is_finalized_under_its_sources_strengths(void) {
    BeamModel *src = build_tiny(3, 9, OP_A, OP_WA, 6);
    ASSERT_MSG(src != NULL, "build");
    ASSERT_MSG(src->cfg.alpha_auto && src->cfg.alpha_length_auto,
               "the default is to estimate both");
    BeamModel *copy = blank_like(src);
    ASSERT_MSG(copy != NULL, "blank");
    src->cfg.alpha[1] *= 1.5;
    src->cfg.alpha_length *= 0.75;
    ASSERT_MSG(beam_model_add_finalized(copy, src) == BEAM_OK, "copy");
    bool same = copy->cfg.alpha_length == src->cfg.alpha_length;
    for (uint32_t k = 0; k <= src->order; ++k)
        same = same && copy->cfg.alpha[k] == src->cfg.alpha[k];
    const bool flags = copy->cfg.alpha_auto && copy->cfg.alpha_length_auto;
    const bool done = copy->finalized && src->counts_frozen;
    beam_model_destroy(copy);
    beam_model_destroy(src);
    ASSERT_MSG(same, "the copy derived strengths of its own");
    ASSERT_MSG(flags, "the copy lost the flags that say they are estimated");
    ASSERT_MSG(done, "the copy is not finalized, or the source was thawed");
    PASS();
}

/**
 * And is, bitwise, the model the two separate calls build.
 *
 * `add` then `finalize` re-derives the strengths from the same counts and
 * arrives at the same ones, so every number of the copy must be the number
 * that route gives -- and the number the source itself has.
 */
static void test_a_copy_is_the_model_add_then_finalize_builds(void) {
    BeamModel *src = build_tiny(3, 9, OP_A, OP_WA, 6);
    ASSERT_MSG(src != NULL, "build");
    BeamModel *fast = blank_like(src), *slow = blank_like(src);
    ASSERT_MSG(fast && slow, "blank");
    ASSERT_MSG(beam_model_add_finalized(fast, src) == BEAM_OK, "one step");
    ASSERT_MSG(beam_model_add(slow, src) == BEAM_OK
               && beam_model_finalize(slow) == BEAM_OK, "two steps");
    OpAnswer a_src, a_fast, a_slow;
    ASSERT_MSG(op_answer(src, &a_src) && op_answer(fast, &a_fast)
               && op_answer(slow, &a_slow), "answers");
    const bool as_slow = memcmp(&a_fast, &a_slow, sizeof a_fast) == 0;
    const bool as_src  = memcmp(&a_fast, &a_src, sizeof a_fast) == 0;
    beam_model_destroy(fast); beam_model_destroy(slow); beam_model_destroy(src);
    ASSERT_MSG(as_slow, "the copy is not the model add then finalize builds");
    ASSERT_MSG(as_src, "the copy is not its source");
    PASS();
}

/**
 * Only a copy takes them. Everything else estimates as it did.
 *
 * The source's strengths are the estimates for the SOURCE's counts. A target
 * that already holds something, one given its own strengths, or a source
 * whose strengths were given rather than estimated, is not a copy in the
 * sense that matters, and must come out exactly as the two calls leave it.
 */
static void test_only_a_copy_takes_its_sources_strengths(void) {
    uint32_t wrong = 0;
    for (int which = 0; which < 3; ++which) {
        BeamModel *src = build_tiny(3, 9, OP_A, OP_WA, 6);
        ASSERT_MSG(src != NULL, "build");
        BeamModel *one = NULL, *two = NULL;
        if (which == 0) {                     /* the target holds something */
            one = build_tiny(3, 9, OP_B, OP_WB, 4);
            two = build_tiny(3, 9, OP_B, OP_WB, 4);
        } else if (which == 1) {              /* the target has its own */
            BeamModelConfig cfg = src->cfg;
            cfg.alpha_auto = false; cfg.alpha_length_auto = false;
            for (uint32_t k = 0; k <= BEAM_MAX_ORDER; ++k) cfg.alpha[k] = 2.0 + k;
            cfg.alpha_length = 3.0;
            one = beam_model_new(&cfg); two = beam_model_new(&cfg);
        } else {                              /* the source's were given */
            const double given[4] = {0.5, 4.0, 9.0, 30.0};
            ASSERT_MSG(beam_model_set_prior(src, given, 4u, 2.5) == BEAM_OK,
                       "explicit strengths on the source");
            BeamModelConfig cfg = src->cfg;
            cfg.alpha_auto = true; cfg.alpha_length_auto = true;
            one = beam_model_new(&cfg); two = beam_model_new(&cfg);
        }
        ASSERT_MSG(one && two, "targets");
        OpAnswer a1, a2;
        const bool ok = beam_model_add_finalized(one, src) == BEAM_OK
            && beam_model_add(two, src) == BEAM_OK
            && beam_model_finalize(two) == BEAM_OK
            && op_answer(one, &a1) && op_answer(two, &a2);
        if (!ok || memcmp(&a1, &a2, sizeof a1) != 0
            || one->cfg.alpha_auto != two->cfg.alpha_auto
            || one->cfg.alpha_length_auto != two->cfg.alpha_length_auto) {
            printf("    case %d: ok=%d, alpha[1] %a vs %a [%s]\n", which,
                   (int)ok, a1.alpha[1], a2.alpha[1],
                   ok ? "" : beam_error_message());
            wrong++;
        }
        beam_model_destroy(one); beam_model_destroy(two); beam_model_destroy(src);
    }
    ASSERT_MSG(wrong == 0u, "a model that is not a copy took, or lost, strengths");
    PASS();
}

static void test_live_cache_is_dropped_by_every_mutation(void) {
    static const char *A_SEQ[] = { "CASSLF", "CASSQF", "CASLAF" };
    static const char *B_SEQ[] = { "CTTGWF", "CASSLF" };
    const uint32_t LEN = 5u;

    /* observe */
    {
        BeamModel *m = build_tiny(3, 6, A_SEQ, NULL, 3);
        ASSERT_MSG(m != NULL, "build");
        (void)beam_model_path_count(m, LEN);
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        ASSERT_MSG(beam_model_observe(m, B_SEQ, NULL, 2) == BEAM_OK, "observe");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "observe must drop the live cache");
        ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "refinalize");
        const char *both[] = { "CASSLF", "CASSQF", "CASLAF", "CTTGWF",
                               "CASSLF" };
        BeamModel *ref = build_tiny(3, 6, both, NULL, 5);
        ASSERT_MSG(ref != NULL, "reference build");
        double hm = 0.0, hr = 0.0;
        ASSERT_MSG(beam_model_entropy(m, &hm) == BEAM_OK
                   && beam_model_entropy(ref, &hr) == BEAM_OK, "entropy");
        ASSERT_MSG(hm == hr,
                   "after observe the entropy must match a fresh build");
        beam_model_destroy(m);
        beam_model_destroy(ref);
    }
    /* add, then subtract back */
    {
        BeamModel *m = build_tiny(3, 6, A_SEQ, NULL, 3);
        BeamModel *o = build_tiny(3, 6, B_SEQ, NULL, 2);
        ASSERT_MSG(m && o, "build");
        double before = 0.0, grown = 0.0, back = 0.0;
        ASSERT_MSG(beam_model_entropy(m, &before) == BEAM_OK, "entropy");
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        ASSERT_MSG(beam_model_add(m, o) == BEAM_OK, "add");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "add must drop the live cache");
        ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "refinalize");
        ASSERT_MSG(beam_model_entropy(m, &grown) == BEAM_OK, "entropy");
        ASSERT_MSG(beam_model_subtract(m, o) == BEAM_OK, "subtract");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "subtract must drop the live cache");
        ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "refinalize");
        ASSERT_MSG(beam_model_entropy(m, &back) == BEAM_OK, "entropy");
        ASSERT_MSG(back == before,
                   "add then subtract must restore the entropy exactly");
        ASSERT_MSG(grown != before,
                   "the grown model's entropy must be its own, not the "
                   "cached model's");
        beam_model_destroy(m);
        beam_model_destroy(o);
    }
    /* posterior */
    {
        BeamModel *m = build_tiny(3, 6, A_SEQ, NULL, 3);
        BeamModel *p = build_tiny(3, 6, B_SEQ, NULL, 2);
        ASSERT_MSG(m && p, "build");
        (void)beam_model_path_count(m, LEN);
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        ASSERT_MSG(beam_model_posterior(m, p, 100.0) == BEAM_OK, "posterior");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "posterior must drop the live cache");
        beam_model_destroy(m);
        beam_model_destroy(p);
    }
    /* re-finalize on its own, a new prior, and compact */
    {
        BeamModel *m = build_tiny(3, 6, A_SEQ, NULL, 3);
        ASSERT_MSG(m != NULL, "build");
        (void)beam_model_path_count(m, LEN);
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "refinalize");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "finalize must drop the live cache");
        (void)beam_model_path_count(m, LEN);
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        const double alpha[4] = { 2.0, 4.0, 8.0, 16.0 };
        ASSERT_MSG(beam_model_set_prior(m, alpha, 4u, 3.0) == BEAM_OK,
                   "set_prior");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "a new prior re-finalizes, so it must drop the live cache");
        (void)beam_model_path_count(m, LEN);
        ASSERT_MSG(beam_live_cache_entries(m) > 0, "cache should be warm");
        ASSERT_MSG(beam_model_compact(m) == BEAM_OK, "compact");
        ASSERT_MSG(beam_live_cache_entries(m) == 0,
                   "compact must drop the live cache");
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * Over the memory bound the cache declines, and every answer is unchanged.
 *
 * The fallback is the code that ran before the cache existed, so this is the
 * test that the two paths have not drifted apart.
 */
static void test_live_cache_respects_the_memory_bound(void) {
    static const char *SEQ[] = { "CASSLF", "CASSQF", "CASLAF", "CTTGWF" };
    enum { W = 6 };
    const uint64_t saved = beam_model_memory_budget();
    BeamModel *m = build_tiny(3, W, SEQ, NULL, 4);
    ASSERT_MSG(m != NULL, "build");

    double cached[W + 1], nodes[W + 1], edges[W + 1];
    for (uint32_t L = 1; L <= W; ++L) {
        cached[L] = beam_model_path_count(m, L);
        nodes[L] = edges[L] = 0.0;
        (void)beam_model_topology(m, L, &nodes[L], &edges[L], NULL);
    }
    ASSERT_MSG(beam_live_cache_entries(m) == W,
               "at the default budget every length should be cached");
    ASSERT_MSG(beam_live_cache_bytes(m) > 0, "a warm cache holds bytes");

    /*
     * Two properties: the uncached path gives the cached answer, and a cap
     * too small for an entry declines it without changing any answer.
     *
     * The cache cap is a quarter of the budget, and the budget also REFUSES a
     * sweep too large to fit.
     *
     * Under the prior every state is live, and the cache would rather hold
     * the longest length's frontier, 72 kB here, and let every length read
     * a prefix of it. To decline anything the cap has to be below that, so
     * the budget below 288 kB, while a path-counting sweep needs 0.26 MB of
     * it at every length and a topology sweep 37 kB (measured on this
     * model). At 275 kB the cap is 69 kB: the longest does not fit, each
     * length is built for itself as before, the three shortest are kept,
     * the others declined, and both sweeps still run.
     */
    int ok_count = 1, ok_topo = 1, ok_ret = 1;

    /* The fallback path, at a budget where everything runs. Dropping the
     * cache forces the build path, which IS the code that ran before the
     * cache existed. */
    for (uint32_t L = 1; L <= W; ++L) {
        beam_live_cache_drop(m);
        if (beam_model_path_count(m, L) != cached[L]) ok_count = 0;
        beam_live_cache_drop(m);
        double n = 0.0, e = 0.0;
        if (beam_model_topology(m, L, &n, &e, NULL) != BEAM_OK) ok_ret = 0;
        else if (n != nodes[L] || e != edges[L]) ok_topo = 0;
    }

    /* The decline, at a budget whose cap is below the larger entries but
     * above both sweeps. */
    beam_model_set_memory_budget(275000u);
    beam_live_cache_drop(m);
    int ok_uncached = 1, ok_capped = 1;
    for (uint32_t L = 1; L <= W; ++L) {
        if (beam_model_path_count(m, L) != cached[L]) ok_uncached = 0;
        double n = 0.0, e = 0.0;
        if (beam_model_topology(m, L, &n, &e, NULL) != BEAM_OK
            || n != nodes[L] || e != edges[L]) ok_uncached = 0;
    }
    /*
     * The invariant is that the cache never exceeds its cap, not that it is
     * empty: entries vary in size, and the short lengths fit. What must also
     * hold is that something WAS declined, or this budget never exercised the
     * decline and the loop above only re-read the cache.
     */
    if (beam_live_cache_bytes(m) > beam_model_memory_budget() / 4u)
        ok_capped = 0;
    const uint32_t kept = beam_live_cache_entries(m);

    /*
     * Restored BEFORE the assertions. The budget is process-global, and an
     * ASSERT_MSG returns from the middle of the test: leaving it starved made
     * eight later, unrelated tests fail with "build", which is how this was
     * found.
     */
    beam_model_set_memory_budget(saved);

    ASSERT_MSG(ok_count, "the uncached path must give the identical count");
    ASSERT_MSG(ok_ret, "topology");
    ASSERT_MSG(ok_topo, "the uncached path must give the identical topology");
    ASSERT_MSG(ok_uncached,
               "declining to cache must not change the count or the topology");
    ASSERT_MSG(ok_capped, "the cache must stay within its cap");
    ASSERT_MSG(kept < W,
               "the starved cap must have declined at least one length");
    ASSERT_MSG(kept > 0u,
               "the starved cap was meant to keep the short lengths");
    ASSERT_MSG(beam_model_memory_budget() == saved, "budget restored");
    beam_model_destroy(m);
    PASS();
}

/* ── Hill numbers ────────────────────────────────────────────── */

static void test_hill_numbers(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    double h = 0.0, d1 = 0.0;
    ASSERT_MSG(beam_model_entropy(m, &h) == BEAM_OK, "entropy");
    ASSERT_MSG(beam_model_hill_number(m, 1.0, &d1) == BEAM_OK, "hill 1");
    ASSERT_MSG(fabs(d1 - exp(h)) < 1e-6 * d1, "D1 must equal exp(H)");

    double prev = INFINITY;
    const double alphas[] = { 0.0, 0.5, 1.0, 1.5, 2.0 };
    for (int i = 0; i < 5; i++) {
        double d = 0.0;
        ASSERT_MSG(beam_model_hill_number(m, alphas[i], &d) == BEAM_OK, "hill");
        ASSERT_MSG(d <= prev * (1.0 + 1e-9), "Hill numbers decrease in alpha");
        prev = d;
    }
    beam_model_destroy(m);
    PASS();
}

/* ── Spectrum ────────────────────────────────────────────────── */

static void test_spectrum_totals_and_identity(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t bins = 512;
    double *wc = (double *)calloc(bins, sizeof(double));
    double *wg = (double *)calloc(bins, sizeof(double));
    double ds = 0.0;
    ASSERT_MSG(beam_model_spectrum(m, true, 0, bins, 0.0, wc, &ds) == BEAM_OK,
               "counting spectrum");
    ASSERT_MSG(beam_model_spectrum(m, false, 0, bins, ds, wg, NULL) == BEAM_OK,
               "generated spectrum");

    double sc = 0.0, sg = 0.0, identity = 0.0;
    for (uint32_t b = 0; b < bins; b++) {
        sc += wc[b];
        sg += wg[b];
        if (wc[b] > 0.0 && wg[b] > 0.0) identity += wg[b];
    }
    const double d0 = beam_model_path_count_total(m);
    ASSERT_MSG(fabs(sc - d0) < 1e-6 * d0,
               "the counting measure must integrate to the support size");
    ASSERT_MSG(fabs(sg - 1.0) < 1e-9,
               "the generated measure must integrate to 1");
    ASSERT_MSG(fabs(identity - 1.0) < 1e-9,
               "every bin carrying probability must also carry sequences");
    /* Mass must not reach the top of the grid: the grid is sized from the
     * accumulator, which can exceed the largest surprisal. */
    ASSERT_MSG(wc[bins - 1] == 0.0 && wc[bins - 2] == 0.0,
               "spectrum overflowed its grid");
    free(wc); free(wg);
    beam_model_destroy(m);
    PASS();
}

static void test_accumulator_max_ignores_an_earlier_threads_error(void) {
    /*
     * A regression, and a subtle one. `beam_model_accumulator_max` runs its
     * per-length sweeps in parallel and asks `beam_last_error()` after each
     * one whether that sweep failed. `beam_set_error` is thread-local and
     * OpenMP reuses its threads, so a code left on a worker by an UNRELATED
     * earlier call was read back as this sweep's own failure: the function
     * returned 0.0 and reported "a per-length sweep failed" when every sweep
     * had succeeded.
     *
     * It only fired when the work reached a worker other than the caller,
     * which made it intermittent -- it surfaced as eight unrelated spectrum
     * tests failing in a full suite run and passing on a re-run of the same
     * command.
     *
     * The stale code is planted here rather than waited for. Anything that
     * reports a per-item refusal inside a parallel region leaves one behind;
     * what matters is that a later, successful call is not affected by it.
     */
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const double clean = beam_model_accumulator_max(m);
    ASSERT_MSG(clean > 0.0 && beam_last_error() == BEAM_OK,
               "the undisturbed call must succeed");

#ifdef _OPENMP
    #pragma omp parallel
    { beam_set_error(BEAM_ERR_INVALID_SEQUENCE, "stale, from an earlier call"); }
#endif

    /* The model remembers the first answer now, and a remembered answer
     * sweeps nothing: without this the second call would never reach a
     * worker, stale code or not, and the test would pass on the defect. */
    beam_live_cache_forget_sweeps(m);
    const double after = beam_model_accumulator_max(m);
    beam_model_destroy(m);
    ASSERT_MSG(beam_last_error() == BEAM_OK,
               "a stale error on a worker was reported as this call's failure");
    ASSERT_MSG(after == clean,
               "a stale error on a worker changed the answer");
    PASS();
}

static void test_accumulator_max_is_not_the_surprisal(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const double hi = beam_model_accumulator_max(m);
    ASSERT_MSG(hi > 0.0, "accumulator must reach somewhere");

    const uint32_t bins = 512;
    double *w = (double *)calloc(bins, sizeof(double));
    double ds = 0.0;
    ASSERT_MSG(beam_model_spectrum(m, true, 0, bins, 0.0, w, &ds) == BEAM_OK,
               "spectrum");
    uint32_t last = 0;
    for (uint32_t b = 0; b < bins; b++) if (w[b] > 0.0) last = b;
    /* Linear splitting can push a sliver one bin past the exact value per
     * layer, so the occupied range may run up to max_length+1 bins beyond the
     * bound. What must NOT happen is mass reaching the top of the grid, which
     * would mean it fell off. */
    const uint32_t slack = beam_model_config(m)->max_length + 1u;
    ASSERT_MSG((double)last * ds <= hi + (double)slack * ds,
               "surprisal ran far past the accumulator bound");
    ASSERT_MSG(w[bins - 1] == 0.0, "mass reached the top of the grid");
    free(w);
    beam_model_destroy(m);
    PASS();
}

/* ── Generation ──────────────────────────────────────────────── */

static void test_sampling(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t n = 200, stride = 13;   /* max_length + 1 */
    char *buf = (char *)calloc((size_t)n * stride + 1, 1);
    uint32_t *lens = (uint32_t *)calloc(n, sizeof(uint32_t));
    BeamRng rng;
    beam_rng_seed(&rng, 42);
    ASSERT_MSG(beam_model_sample(m, n, 10, &rng, buf, lens) == BEAM_OK, "sample");
    uint32_t c_first = 0;
    for (uint32_t i = 0; i < n; i++) {
        const char *s = buf + (size_t)i * stride;
        ASSERT_MSG(strlen(s) == 10, "fixed-length draws must have that length");
        ASSERT_MSG(isfinite(beam_model_log_pseq(m, s)),
                   "every draw must be scoreable by the model that made it");
        c_first += s[0] == 'C';
    }
    free(buf); free(lens);
    /* Scoreable is no longer a filter: every string of the alphabet is. What
     * says the draws come from THIS model is where they put their mass. Every
     * training sequence starts with C and the model gives position 0 to C
     * almost surely, where a sampler ignoring the tables would start one draw
     * in twenty with it. */
    ASSERT_MSG(c_first >= 190u, "the draws must follow the model's own first "
                                "residue");
    beam_model_destroy(m);
    PASS();
}

static void test_sampling_is_reproducible(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t n = 50, stride = 13;    /* max_length + 1 */
    char *a = (char *)calloc((size_t)n * stride + 1, 1);
    char *b = (char *)calloc((size_t)n * stride + 1, 1);
    BeamRng r1, r2;
    beam_rng_seed(&r1, 7);
    beam_rng_seed(&r2, 7);
    beam_model_sample(m, n, 0, &r1, a, NULL);
    beam_model_sample(m, n, 0, &r2, b, NULL);
    ASSERT_MSG(memcmp(a, b, (size_t)n * stride) == 0, "same seed, same draws");
    free(a); free(b);
    beam_model_destroy(m);
    PASS();
}

/* ── Counts are additive ─────────────────────────────────────── */

static void test_subtract_is_the_additive_inverse(void) {
    /* Holding a cohort out of a foundation model must be a subtraction rather
     * than a recount of the corpus. */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 3; cfg.max_length = 12;
    BeamModel *full = beam_model_new(&cfg);
    BeamModel *tail = beam_model_new(&cfg);
    BeamModel *head = beam_model_new(&cfg);
    beam_model_observe(full, TRAIN, WEIGHT, N_TRAIN);
    beam_model_observe(tail, TRAIN + 8, WEIGHT + 8, N_TRAIN - 8);
    beam_model_observe(head, TRAIN, WEIGHT, 8);
    beam_model_finalize(head);
    ASSERT_MSG(beam_model_subtract(full, tail) == BEAM_OK, "subtract");
    ASSERT_MSG(beam_model_finalize(full) == BEAM_OK, "refinalize");

    for (uint32_t i = 0; i < 8; i++) {
        const double a = beam_model_log_pseq(full, TRAIN[i]);
        const double b = beam_model_log_pseq(head, TRAIN[i]);
        ASSERT_MSG(fabs(a - b) < 1e-9, "subtracting must equal never adding");
    }
    beam_model_destroy(full);
    beam_model_destroy(tail);
    beam_model_destroy(head);
    PASS();
}

static void test_subtract_restores_the_sequence_counters(void) {
    /*
     * `add` adjusts total_weight, n_observed AND n_skipped, so the inverse has
     * to move all three. Adjusting only the weight left every
     * leave-one-cohort-out workflow reporting a corpus size that never shrank.
     */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 2;
    BeamModel *a = beam_model_new(&cfg);
    BeamModel *b = beam_model_new(&cfg);
    ASSERT_MSG(a && b, "new");

    /* "CASSXGEQYF" holds an X, so it lands in n_skipped rather than n_observed
     * and the skip counter has to round-trip too. */
    const char *extra[] = { "CASSLGEQYF", "CASSVGEQYF", "CASSXGEQYF" };
    const double ew[] = { 4.0, 5.0, 6.0 };
    beam_model_observe(a, TRAIN, WEIGHT, N_TRAIN);
    beam_model_observe(b, extra, ew, 3);

    const uint64_t n0 = beam_model_n_observed(a);
    const uint64_t s0 = beam_model_n_skipped(a);
    const double   w0 = beam_model_total_weight(a);

    ASSERT_MSG(beam_model_add(a, b) == BEAM_OK, "add");
    ASSERT_MSG(beam_model_n_observed(a) == n0 + beam_model_n_observed(b),
               "add must carry the observed count");
    ASSERT_MSG(beam_model_n_skipped(a) == s0 + beam_model_n_skipped(b),
               "add must carry the skipped count");

    ASSERT_MSG(beam_model_subtract(a, b) == BEAM_OK, "subtract");
    ASSERT_MSG(beam_model_n_observed(a) == n0,
               "subtract must restore the observed count exactly");
    ASSERT_MSG(beam_model_n_skipped(a) == s0,
               "subtract must restore the skipped count exactly");
    ASSERT_MSG(fabs(beam_model_total_weight(a) - w0) < 1e-9,
               "subtract must restore the total weight");

    beam_model_destroy(a);
    beam_model_destroy(b);
    PASS();
}

static void test_subtract_refuses_to_empty_the_model(void) {
    /*
     * The counts are the only copy there is. A subtraction that removes
     * everything used to succeed and leave a model whose re-finalize could
     * only fail, with the tables already freed and nothing to roll back to.
     * It must be refused up front, with the model left exactly as it was.
     */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 2;
    BeamModel *a = beam_model_new(&cfg);
    BeamModel *same = beam_model_new(&cfg);
    ASSERT_MSG(a && same, "new");
    beam_model_observe(a, TRAIN, WEIGHT, N_TRAIN);
    beam_model_observe(same, TRAIN, WEIGHT, N_TRAIN);
    ASSERT_MSG(beam_model_finalize(a) == BEAM_OK, "finalize");

    const double before = beam_model_log_pseq(a, TRAIN[0]);
    const uint64_t n0 = beam_model_n_observed(a);

    ASSERT_MSG(beam_model_subtract(a, same) != BEAM_OK,
               "subtracting an identical model must be refused");
    ASSERT_MSG(beam_model_error_is_reported(),
               "the refusal must carry a message");
    ASSERT_MSG(beam_model_n_observed(a) == n0,
               "a refused subtraction must not touch the counters");
    ASSERT_MSG(beam_model_log_pseq(a, TRAIN[0]) == before,
               "a refused subtraction must leave the model scoring as before");

    beam_model_destroy(a);
    beam_model_destroy(same);
    PASS();
}

static void test_failures_carry_a_message(void) {
    /*
     * Every BEAM failure used to reach Python as a bare code, so a caller was
     * told "invalid argument" and nothing else. `beam_error_message()` has to
     * come back non-empty and mention something the caller can act on.
     */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 99u;                           /* past every alphabet's max */
    beam_clear_error();
    ASSERT_MSG(beam_model_new(&cfg) == NULL, "bad config must be refused");
    ASSERT_MSG(strstr(beam_error_message(), "order") != NULL,
               "the config refusal must name the field it refused");

    /* A zero strength would let an unobserved residue reach probability
     * zero at that level, so it is refused, and by name -- when the caller
     * fixes the strengths, which is the only time the value is theirs. */
    beam_model_config_default(&cfg);
    cfg.alpha_auto = false;
    cfg.alpha[1] = 0.0;
    beam_clear_error();
    ASSERT_MSG(beam_model_new(&cfg) == NULL, "a zero prior strength");
    ASSERT_MSG(strstr(beam_error_message(), "alpha[1]") != NULL,
               "the prior refusal must name the level it refused");

    /* Order 2: nothing below depends on the order, and every finalize now
     * sweeps the whole state space for every length. */
    beam_model_config_default(&cfg);
    cfg.order = 2u;
    BeamModel *m = beam_model_new(&cfg);
    ASSERT_MSG(m != NULL, "new");
    beam_clear_error();
    ASSERT_MSG(beam_model_finalize(m) == BEAM_ERR_EMPTY_INPUT,
               "finalizing an unobserved model must fail");
    ASSERT_MSG(strstr(beam_error_message(), "observed") != NULL,
               "the finalize refusal must say nothing was observed");

    beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN);
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalize");
    beam_clear_error();
    double out = 0.0;
    ASSERT_MSG(beam_model_hill_number(NULL, 2.0, &out) != BEAM_OK, "null model");
    ASSERT_MSG(strstr(beam_error_message(), "NULL") != NULL,
               "a null argument must be named");

    /* Under the length prior every length up to max_length is generated,
     * so the length refused is the first one past it. */
    beam_clear_error();
    const uint32_t past = (uint32_t)beam_model_config(m)->max_length + 1u;
    ASSERT_MSG(beam_model_topology(m, past, NULL, NULL, NULL) != BEAM_OK,
               "a length the model never generates must be refused");
    char said[32];
    snprintf(said, sizeof said, "length %u", (unsigned)past);
    ASSERT_MSG(strstr(beam_error_message(), said) != NULL,
               "the length refusal must say which length");

    beam_model_destroy(m);
    PASS();
}

/* ── Persistence ─────────────────────────────────────────────── */

/**
 * A saved model loads back as the same model, prior included.
 *
 * The file stores counts, so every load re-finalizes: the prior's strengths
 * have to travel with the counts, or the loaded model scores the same counts
 * under the defaults and quietly becomes a different model. The strengths
 * here are set with `set_prior` after the build and are nowhere near the
 * defaults, so a reader that dropped them could not pass.
 *
 * Both layouts, because they write different payloads: a flat block, and
 * the frozen sparse encoding.
 */
static void test_save_load_round_trip(void) {
    const double alpha[4] = { 0.75, 3.5, 22.0, 140.0 };
    const double alpha_length = 2.5;
    const char *probe[] = { "CASSLGEQYF", "CASSLGEQYW", "WWKWWKW", "C" };
    for (int sparse = 1; sparse >= 0; --sparse) {
        /* Dense at order 2: it materialises every row, and the payload it
         * writes is the whole table. */
        const uint8_t order = sparse ? 3u : 2u;
        BeamModelConfig cfg;
        beam_model_config_default(&cfg);
        cfg.order = order;
        cfg.max_length = 12u;
        cfg.sparse = sparse != 0;
        BeamModel *m = beam_model_new(&cfg);
        ASSERT_MSG(m != NULL, "new");
        ASSERT_MSG(beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) == BEAM_OK
                   && beam_model_finalize(m) == BEAM_OK, "build");
        ASSERT_MSG(beam_model_set_prior(m, alpha, order + 1u, alpha_length)
                   == BEAM_OK, "set_prior");

        const char *path = "build/test_model.tmp";
        ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save");
        BeamModel *back = beam_model_load(path);
        remove(path);
        ASSERT_MSG(back != NULL, "load");

        const BeamModelConfig *c0 = beam_model_config(m);
        const BeamModelConfig *c1 = beam_model_config(back);
        ASSERT_MSG(beam_model_n_observed(back) == beam_model_n_observed(m),
                   "observed count");
        ASSERT_MSG(c1->order == c0->order && c1->max_length == c0->max_length
                   && c1->sparse == c0->sparse, "shape and layout");
        for (uint32_t k = 0; k <= order; ++k)
            ASSERT_MSG(c1->alpha[k] == alpha[k],
                       "every prior strength must survive the round trip");
        ASSERT_MSG(c1->alpha_length == alpha_length,
                   "the length prior's strength must survive the round trip");

        for (uint32_t i = 0; i < N_TRAIN; i++)
            ASSERT_MSG(beam_model_log_pseq(back, TRAIN[i])
                       == beam_model_log_pseq(m, TRAIN[i]),
                       "a loaded model must score bit-identically");
        /* Unseen strings are scored through the prior's lower levels and
         * the length prior, which is exactly what the strengths decide. */
        for (uint32_t i = 0; i < 4u; i++)
            ASSERT_MSG(beam_model_log_pseq(back, probe[i])
                       == beam_model_log_pseq(m, probe[i]),
                       "an unseen string must score bit-identically too");
        beam_model_destroy(back);
        beam_model_destroy(m);
    }
    PASS();
}

/*
 * Rewrite the format word of a saved file, in place, and re-seal it.
 *
 * The checksum is recomputed over everything before it, exactly as the
 * writer computes it, so the file differs from a valid one in the format
 * word alone. A refusal of the result is therefore a refusal of the format,
 * and cannot be a checksum failure standing in for one.
 */
static bool rewrite_format_word(const char *path, uint32_t format) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    const long end = ftell(f);
    rewind(f);
    if (end < (long)(3u * sizeof(uint32_t))) { fclose(f); return false; }
    unsigned char *b = (unsigned char *)malloc((size_t)end);
    if (!b || fread(b, 1, (size_t)end, f) != (size_t)end) {
        free(b); fclose(f); return false;
    }
    fclose(f);

    /* The magic, then the format, both little-endian words. */
    memcpy(b + sizeof(uint32_t), &format, sizeof format);
    const size_t body = (size_t)end - sizeof(uint32_t);
    const uint32_t crc = beam_crc32c_update(0u, b, body);
    memcpy(b + body, &crc, sizeof crc);

    f = fopen(path, "wb");
    if (!f) { free(b); return false; }
    const bool ok = fwrite(b, 1, (size_t)end, f) == (size_t)end;
    fclose(f);
    free(b);
    return ok;
}

/**
 * A file from an earlier development build is refused as a VERSION, by name.
 *
 * This build reads formats 9 and 10. A file of an older one is not
 * damaged, so it must not be reported as corrupt -- that would send the
 * caller hunting for a disk fault -- and the message has to say which format
 * the file is and what to do about it, because nothing converts it.
 *
 * The rewrite with this build's own format number is the control: it must
 * load, which proves the rewrite leaves an otherwise valid file and that the
 * refusals are about the number and nothing else.
 */
static void test_legacy_format_files_are_refused_by_name(void) {
    BeamModel *m = build(2, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *path = "build/test_legacy_format.tmp";

    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save current format");
    ASSERT_MSG(rewrite_format_word(path, 9u), "rewrite as format 9");
    BeamModel *same = beam_model_load(path);
    ASSERT_MSG(same != NULL, "the control rewrite must still load");
    ASSERT_MSG(beam_model_log_pseq(same, TRAIN[0])
               == beam_model_log_pseq(m, TRAIN[0]),
               "and must be the same model");
    beam_model_destroy(same);

    const uint32_t legacy[] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u };
    for (unsigned k = 0; k < sizeof legacy / sizeof legacy[0]; ++k) {
        ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save current format");
        ASSERT_MSG(rewrite_format_word(path, legacy[k]),
                   "rewrite as an older format");

        beam_clear_error();
        BeamModel *back = beam_model_load(path);
        const BeamError code = beam_last_error();
        char said[64];
        snprintf(said, sizeof said, "is a format %u BEAM model",
                 (unsigned)legacy[k]);
        const bool named = strstr(beam_error_message(), said) != NULL;
        const bool advised = strstr(beam_error_message(), "Rebuild") != NULL;
        const bool blamed = strstr(beam_error_message(), "checksum") != NULL
                         || strstr(beam_error_message(), "corrupt") != NULL;
        remove(path);
        if (back) beam_model_destroy(back);

        ASSERT_MSG(back == NULL, "an older format must be refused");
        ASSERT_MSG(code == BEAM_ERR_IO_VERSION,
                   "and refused as a version, not as corruption");
        ASSERT_MSG(named, "the refusal must name the file's format");
        ASSERT_MSG(advised, "and say the model has to be rebuilt");
        ASSERT_MSG(!blamed, "an intact older file must not be called corrupt");
    }
    beam_model_destroy(m);
    PASS();
}

static void test_corrupt_file_is_rejected(void) {
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *path = "build/test_corrupt.tmp";
    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save");
    beam_model_destroy(m);

    FILE *f = fopen(path, "r+b");
    ASSERT_MSG(f != NULL, "reopen");
    fseek(f, 512, SEEK_SET);
    unsigned char byte = 0;
    if (fread(&byte, 1, 1, f) == 1) {
        byte ^= 0xFF;
        fseek(f, 512, SEEK_SET);
        fwrite(&byte, 1, 1, f);
    }
    fclose(f);
    ASSERT_MSG(beam_model_load(path) == NULL, "a bad CRC must be refused");
    remove(path);
    PASS();
}

/*
 * Overwrite the `max_length` word of a saved model and re-seal it.
 *
 * `expect_was` is checked before the word is overwritten, exactly as the
 * alphabet rewrite in test_alphabet.c does: had the header layout moved, this
 * would otherwise corrupt some other field and the loader's refusal would
 * prove nothing about the length. The checksum is recomputed over everything
 * before it, so the file differs from a valid one in that word alone and the
 * refusal cannot be a checksum failure standing in for the range check.
 */
static bool rewrite_max_length_word(const char *path, uint32_t expect_was,
                                    uint32_t max_length) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    const long end = ftell(f);
    rewind(f);
    unsigned char *b = (unsigned char *)malloc((size_t)end);
    if (!b || fread(b, 1, (size_t)end, f) != (size_t)end) {
        free(b); fclose(f); return false;
    }
    fclose(f);

    /* The fifth word: magic, format, alphabet, order, max_length. */
    const size_t at = 4u * sizeof(uint32_t);
    uint32_t was = 0;
    if ((size_t)end < at + sizeof was + sizeof(uint32_t)) { free(b); return false; }
    memcpy(&was, b + at, sizeof was);
    if (was != expect_was) { free(b); return false; }
    memcpy(b + at, &max_length, sizeof max_length);

    const size_t body = (size_t)end - sizeof(uint32_t);
    const uint32_t crc = beam_crc32c_update(0u, b, body);
    memcpy(b + body, &crc, sizeof crc);

    f = fopen(path, "wb");
    if (!f) { free(b); return false; }
    const bool ok = fwrite(b, 1, (size_t)end, f) == (size_t)end;
    fclose(f);
    free(b);
    return ok;
}

/**
 * A header length past the fixed arrays is corruption, not a longer model.
 *
 * This is the hole the widening would otherwise open. While `max_length` was
 * a uint8_t the loader's `> 255` check could not fire and the type was the
 * bound; widened, a `.beam` file declaring 1000 would be accepted, finalized,
 * and then every scoring path would encode into its `uint8_t
 * buf[BEAM_LENGTH_BUFFER]` -- a 512-byte stack array -- at a length the model
 * believes is legal. Reachable from pure Python through `BeamModel.load`, on
 * a file the caller need not have written.
 *
 * So the loader bounds the header by the arrays, and the refusal is IO
 * corruption: the file says whether its bytes are plausible. A length that is
 * merely illegal at this order is a different question, answered later by the
 * config validator with a sentence of its own.
 *
 * The rewrite with the model's own length is the control: it must load, which
 * proves the patch leaves an otherwise valid file behind.
 */
static void test_a_header_length_past_the_arrays_is_corrupt(void) {
    BeamModel *m = build(2, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *path = "build/test_header_length.tmp";

    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save");
    ASSERT_MSG(rewrite_max_length_word(path, 12u, 12u), "rewrite with 12");
    BeamModel *same = beam_model_load(path);
    ASSERT_MSG(same != NULL, "the control rewrite must still load");
    ASSERT_MSG(beam_model_config(same)->max_length == 12u, "at its own length");
    beam_model_destroy(same);

    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save again");
    ASSERT_MSG(rewrite_max_length_word(path, 12u, 1000u),
               "declare 1000 and repair the checksum");

    beam_clear_error();
    BeamModel *back = beam_model_load(path);
    const BeamError code = beam_last_error();
    const bool blamed_header = strstr(beam_error_message(), "header") != NULL;
    if (back) beam_model_destroy(back);
    remove(path);

    ASSERT_MSG(back == NULL,
               "a header beyond the fixed arrays must not load, whatever its "
               "checksum says");
    ASSERT_MSG(code == BEAM_ERR_IO_CORRUPT,
               "and must be refused as corruption, since the bytes cannot be "
               "what any writer wrote");
    ASSERT_MSG(blamed_header, "the refusal must say the header is at fault");

    /* The bound is the arrays, not the field width: everything the arrays
     * hold stays plausible to the loader even when no alphabet permits it,
     * because whether a model is LEGAL is the config validator's question. */
    ASSERT_MSG(beam_model_save(m, path) == BEAM_OK, "save once more");
    ASSERT_MSG(rewrite_max_length_word(path, 12u, BEAM_LENGTH_BUFFER),
               "declare exactly what the arrays hold");
    beam_clear_error();
    BeamModel *wide = beam_model_load(path);
    const bool corrupt = beam_last_error() == BEAM_ERR_IO_CORRUPT;
    if (wide) beam_model_destroy(wide);
    remove(path);
    ASSERT_MSG(!corrupt,
               "a length the arrays hold is not a corrupt header; it is "
               "refused, if at all, as an illegal configuration");

    beam_model_destroy(m);
    PASS();
}

/**
 * A sequence past `max_length` scores -INFINITY, and nothing says why.
 *
 * Characterization, not endorsement. `beam_model_log_pseq` returns a bare
 * `double` and has no error channel, so an over-length sequence is
 * indistinguishable from one the model merely finds very improbable: both are
 * -INFINITY, both leave the error state clean. `beam_model_explain` takes the
 * same sequence and returns BEAM_ERR_INVALID_SEQUENCE with a sentence, which
 * is what shows the inconsistency is in the return contract rather than in
 * the encoder.
 *
 * Repairing it means changing what the library's most-called function
 * returns, which is separate work. This is here so the choice is recorded and
 * a change to it is deliberate.
 *
 * Overlaps test_alphabet.c's `test_only_an_unreadable_sequence_scores_minus_infinity`,
 * which enumerates WHICH sequences score -INFINITY. What is only here is the
 * error-state assertion -- that nothing is set -- which is the half that makes
 * this a statement about the return contract. If one of the two changes, change
 * the other.
 */
static void test_an_over_length_sequence_scores_minus_infinity(void) {
    BeamModel *m = build(2, 10);
    ASSERT_MSG(m != NULL, "build");

    /* Readable, within the length, and never observed: the model's own "very
     * improbable" answer, which has to stay finite for the comparison below
     * to mean anything. */
    const double unlikely = beam_model_log_pseq(m, "WWKWWKWWKW");
    ASSERT_MSG(isfinite(unlikely) && unlikely < 0.0,
               "an unseen but readable sequence is improbable, not impossible");

    beam_clear_error();
    const double over = beam_model_log_pseq(m, "WWKWWKWWKWW");
    ASSERT_MSG(over == -INFINITY, "one residue past max_length scores -inf");
    ASSERT_MSG(beam_last_error() == BEAM_OK,
               "and sets no error, so the caller cannot tell a length "
               "mistake from a genuinely improbable sequence");

    double fwd[BEAM_LENGTH_BUFFER], bwd[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    ASSERT_MSG(beam_model_explain(m, "WWKWWKWWKWW", fwd, bwd, &len)
                   == BEAM_ERR_INVALID_SEQUENCE,
               "the same sequence through a function that CAN refuse is "
               "refused, which is what makes the silence above a contract "
               "choice rather than an encoder bug");

    beam_model_destroy(m);
    PASS();
}

/* ── Compaction ──────────────────────────────────────────────── */

static void test_compact_keeps_scores(void) {
    /* The unseen probes matter as much as the spelled one: they are scored
     * through the prior's lower-level tables, which compaction keeps while
     * it releases the counts those tables were built from. */
    BeamModel *m = build(3, 12);
    ASSERT_MSG(m != NULL, "build");
    const char *probe[] = { TRAIN[0], "CASSLGEQYW", "WWKWWKW", "C" };
    double before[4];
    for (int i = 0; i < 4; ++i) before[i] = beam_model_log_pseq(m, probe[i]);
    const uint64_t mem = beam_model_memory_bytes(m);
    ASSERT_MSG(beam_model_compact(m) == BEAM_OK, "compact");
    ASSERT_MSG(beam_model_memory_bytes(m) < mem, "memory must fall");
    for (int i = 0; i < 4; ++i)
        ASSERT_MSG(beam_model_log_pseq(m, probe[i]) == before[i],
                   "compaction must not change a single score");
    ASSERT_MSG(beam_model_save(m, "build/nope.tmp") != BEAM_OK,
               "a compacted model has no counts to save");
    beam_model_destroy(m);
    PASS();
}

/* ── Mellin transform ────────────────────────────────────────── */

static void test_log_mellin_endpoints(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    double at0 = 0.0, at1 = 0.0;
    ASSERT_MSG(beam_model_log_mellin(m, 0.0, &at0) == BEAM_OK, "q=0");
    ASSERT_MSG(beam_model_log_mellin(m, 1.0, &at1) == BEAM_OK, "q=1");
    /* q=0 counts every supported sequence once, so it must reproduce the
     * path-count DP, which shares no code with the tilted sweep. */
    const double d0 = beam_model_path_count_total(m);
    ASSERT_MSG(fabs(at0 - log(d0)) < 1e-9, "q=0 must be the log support size");
    ASSERT_MSG(fabs(at1) < 1e-9, "q=1 must be zero: the model is normalised");
    beam_model_destroy(m);
    PASS();
}

static void test_hill_matches_mellin(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const double alphas[] = { 0.5, 2.0, 3.0 };
    for (int i = 0; i < 3; i++) {
        double lm = 0.0, d = 0.0;
        ASSERT_MSG(beam_model_log_mellin(m, alphas[i], &lm) == BEAM_OK, "mellin");
        ASSERT_MSG(beam_model_hill_number(m, alphas[i], &d) == BEAM_OK, "hill");
        const double want = exp(lm / (1.0 - alphas[i]));
        ASSERT_MSG(fabs(d - want) < 1e-6 * want, "D_alpha must follow from M(alpha)");
    }
    beam_model_destroy(m);
    PASS();
}

/* ── Surprisal moments ───────────────────────────────────────── */

static void test_surprisal_mean_is_the_entropy(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    double mu[2] = {0}, h = 0.0;
    ASSERT_MSG(beam_model_surprisal_moments(m, 1.0, 1u, mu) == BEAM_OK, "moments");
    ASSERT_MSG(beam_model_entropy(m, &h) == BEAM_OK, "entropy");
    ASSERT_MSG(fabs(mu[0] - 1.0) < 1e-12, "the zeroth moment is 1");
    ASSERT_MSG(fabs(mu[1] - h) < 1e-6 * fabs(h),
               "at q=1 the mean surprisal IS the entropy");
    beam_model_destroy(m);
    PASS();
}

static void test_surprisal_moments_by_enumeration(void) {
    /* Exhaustive over the whole support, every amino-acid string of length
     * 1 to 3: the jet DP against a direct weighted sum, which is the only way
     * to know the binomial bookkeeping is right rather than merely
     * self-consistent. The length prior spreads mass over every length, so
     * the enumeration has to cover them all for the sum to be the moment. */
    const char *tiny[] = { "CAS", "CAF", "GAS", "CQS", "SAF", "CAY", "CA" };
    const double tw[] = { 9, 4, 3, 6, 2, 5, 2 };
    BeamModel *m = build_tiny(3, 3, tiny, tw, 7);
    ASSERT_MSG(m != NULL, "build");

    uint32_t n = 0;
    double *lp = score_every_string(m, AMINO, 3, &n, NULL);
    ASSERT_MSG(lp != NULL, "enumerate");
    double wsum = 0.0, acc[4] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        const double w = exp(lp[i]), u = -lp[i];
        wsum += w;
        double up = 1.0;
        for (int k = 0; k < 4; k++) { acc[k] += w * up; up *= u; }
    }
    free(lp);
    ASSERT_MSG(fabs(wsum - 1.0) < 1e-9,
               "the enumeration must be the whole support");
    double mu[4] = {0};
    ASSERT_MSG(beam_model_surprisal_moments(m, 1.0, 3u, mu) == BEAM_OK, "moments");
    for (int k = 1; k < 4; k++)
        ASSERT_MSG(fabs(mu[k] - acc[k]) < 1e-7 * fabs(acc[k]),
                   "raw moment must match the exhaustive sum");
    beam_model_destroy(m);
    PASS();
}

static void test_cumulants_follow_from_moments(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    double mu[4] = {0}, k[3] = {0};
    ASSERT_MSG(beam_model_surprisal_moments(m, 1.0, 3u, mu) == BEAM_OK, "moments");
    ASSERT_MSG(beam_model_surprisal_cumulants(m, 1.0, 3u, k) == BEAM_OK, "cumulants");
    ASSERT_MSG(fabs(k[0] - mu[1]) < 1e-9 * fabs(mu[1]), "k1 = mean");
    const double var = mu[2] - mu[1] * mu[1];
    ASSERT_MSG(fabs(k[1] - var) < 1e-7 * fabs(var), "k2 = variance");
    const double third = mu[3] - 3.0 * mu[1] * mu[2] + 2.0 * mu[1] * mu[1] * mu[1];
    ASSERT_MSG(fabs(k[2] - third) < 1e-5 * fabs(third), "k3 = third central moment");
    ASSERT_MSG(k[1] > 0.0, "variance must be positive");
    beam_model_destroy(m);
    PASS();
}

/* ── Surprisal range ─────────────────────────────────────────── */

static void test_surprisal_range_by_enumeration(void) {
    /* Both ends of the range are attained somewhere in the support, and the
     * support is every string up to max_length: the least probable one is
     * junk the corpus never came near, which the old closed world could not
     * score at all. */
    const char *tiny[] = { "CAS", "CAF", "GAS", "CQS" };
    const double tw[] = { 9, 4, 3, 6 };
    BeamModel *m = build_tiny(3, 3, tiny, tw, 4);
    ASSERT_MSG(m != NULL, "build");

    double lo = 0.0, hi = 0.0;
    ASSERT_MSG(beam_model_surprisal_range(m, &lo, &hi) == BEAM_OK, "range");

    uint32_t n = 0;
    double *lp = score_every_string(m, AMINO, 3, &n, NULL);
    ASSERT_MSG(lp != NULL, "enumerate");
    double seen_lo = INFINITY, seen_hi = -INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        if (-lp[i] < seen_lo) seen_lo = -lp[i];
        if (-lp[i] > seen_hi) seen_hi = -lp[i];
    }
    free(lp);
    ASSERT_MSG(isfinite(seen_hi), "the least probable string is still possible");
    ASSERT_MSG(fabs(lo - seen_lo) < 1e-9, "minimum surprisal must be attained");
    ASSERT_MSG(fabs(hi - seen_hi) < 1e-9, "maximum surprisal must be attained");
    beam_model_destroy(m);
    PASS();
}

/* ── Per-length marginals ────────────────────────────────────── */

static void test_length_marginals_decompose(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    const uint32_t n = (uint32_t)beam_model_config(m)->max_length + 1u;
    double *c = (double *)calloc(n, sizeof(double));
    double *g = (double *)calloc(n, sizeof(double));
    double *u = (double *)calloc(n, sizeof(double));
    double *v = (double *)calloc(n, sizeof(double));
    ASSERT_MSG(beam_model_length_marginals(m, c, g, u, v) == BEAM_OK, "marginals");

    double sc = 0.0, sg = 0.0, h = 0.0;
    for (uint32_t L = 0; L < n; L++) { sc += c[L]; sg += g[L]; h += g[L] * u[L]; }
    const double d0 = beam_model_path_count_total(m);
    ASSERT_MSG(fabs(sc - d0) < 1e-6 * d0, "counting must sum to the support size");
    ASSERT_MSG(fabs(sg - 1.0) < 1e-12, "generated must sum to 1");

    /* The entropy is the length-weighted mean of the per-length means. If the
     * per-length numbers were wrong this identity would not hold. */
    double H = 0.0;
    ASSERT_MSG(beam_model_entropy(m, &H) == BEAM_OK, "entropy");
    ASSERT_MSG(fabs(h - H) < 1e-6 * fabs(H),
               "per-length means must reconstruct the entropy");

    /* Law of total variance: the within-length spread plus the spread of the
     * per-length means must be the global variance. */
    double within = 0.0, between = 0.0;
    for (uint32_t L = 0; L < n; L++) {
        within  += g[L] * v[L];
        between += g[L] * (u[L] - H) * (u[L] - H);
    }
    double k[2] = {0};
    ASSERT_MSG(beam_model_surprisal_cumulants(m, 1.0, 2u, k) == BEAM_OK, "cumulants");
    ASSERT_MSG(fabs(within + between - k[1]) < 1e-5 * fabs(k[1]),
               "law of total variance must hold across the length mixture");
    free(c); free(g); free(u); free(v);
    beam_model_destroy(m);
    PASS();
}

/* ── Top k ───────────────────────────────────────────────────── */

static int cmp_desc(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

static void test_top_k_by_enumeration(void) {
    /* The claim is exactness, not a beam, so it is checked against a full
     * enumeration. A beam would silently drop a sequence whose prefix looked
     * unpromising and give no sign of having done so.
     *
     * The K reported scores must BE the K best of the enumeration, in order,
     * once at a single length and once over every length. The second pools
     * per-length searches, which is where a length could be dropped. */
    const char *tiny[] = { "CAS", "CAF", "GAS", "CQS", "SAF", "CA" };
    const double tw[] = { 9, 4, 3, 6, 2, 3 };
    BeamModel *m = build_tiny(3, 3, tiny, tw, 6);
    ASSERT_MSG(m != NULL, "build");

    uint32_t n_all = 0;
    uint8_t *lens = NULL;
    double *every = score_every_string(m, AMINO, 3, &n_all, &lens);
    ASSERT_MSG(every != NULL, "enumerate");
    double *len3 = (double *)malloc((size_t)n_all * sizeof(double));
    ASSERT_MSG(len3 != NULL, "alloc");
    uint32_t n3 = 0;
    for (uint32_t i = 0; i < n_all; ++i) if (lens[i] == 3u) len3[n3++] = every[i];
    free(lens);
    qsort(every, n_all, sizeof(double), cmp_desc);
    qsort(len3, n3, sizeof(double), cmp_desc);

    const uint32_t K = 12, stride = 4;
    char *out = (char *)calloc((size_t)K * stride + 1, 1);
    double *lp = (double *)calloc(K, sizeof(double));
    ASSERT_MSG(out && lp, "alloc");
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t length = pass == 0 ? 3u : 0u;
        const double *want = pass == 0 ? len3 : every;
        uint32_t n = 0;
        ASSERT_MSG(beam_model_top_k(m, K, length, out, lp, &n) == BEAM_OK,
                   "top_k");
        ASSERT_MSG(n == K, "should find K sequences");
        for (uint32_t i = 0; i < n; i++) {
            const char *s = out + (size_t)i * stride;
            ASSERT_MSG(length == 0u || strlen(s) == length,
                       "a single-length search returns that length only");
            ASSERT_MSG(fabs(beam_model_log_pseq(m, s) - lp[i]) < 1e-9,
                       "reported score must equal log_pseq");
            ASSERT_MSG(fabs(lp[i] - want[i]) < 1e-9,
                       "the i-th reported score must be the i-th best there is");
        }
    }
    free(out); free(lp); free(every); free(len3);
    beam_model_destroy(m);
    PASS();
}

static void test_top_sequence_attains_the_minimum_surprisal(void) {
    BeamModel *m = build_small(true);
    ASSERT_MSG(m != NULL, "build");
    double lo = 0.0, hi = 0.0;
    ASSERT_MSG(beam_model_surprisal_range(m, &lo, &hi) == BEAM_OK, "range");
    char out[64] = {0};
    double lp = 0.0;
    uint32_t n = 0;
    ASSERT_MSG(beam_model_top_k(m, 1, 0, out, &lp, &n) == BEAM_OK, "top_k");
    ASSERT_MSG(n == 1, "one result");
    /* Links two independent DPs: best-first search and the min-plus sweep. */
    ASSERT_MSG(fabs(-lp - lo) < 1e-9,
               "the most probable sequence must sit at the minimum surprisal");
    beam_model_destroy(m);
    PASS();
}

/* ── Count addition ──────────────────────────────────────────── */

static void test_add_then_subtract_is_identity(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 3; cfg.max_length = 12;
    BeamModel *a = beam_model_new(&cfg);
    BeamModel *b = beam_model_new(&cfg);
    BeamModel *ref = beam_model_new(&cfg);
    beam_model_observe(a, TRAIN, WEIGHT, 8);
    beam_model_observe(ref, TRAIN, WEIGHT, 8);
    beam_model_observe(b, TRAIN + 8, WEIGHT + 8, N_TRAIN - 8);
    beam_model_finalize(ref);

    ASSERT_MSG(beam_model_add(a, b) == BEAM_OK, "add");
    ASSERT_MSG(beam_model_subtract(a, b) == BEAM_OK, "subtract");
    ASSERT_MSG(beam_model_finalize(a) == BEAM_OK, "finalize");
    for (uint32_t i = 0; i < 8; i++) {
        ASSERT_MSG(fabs(beam_model_log_pseq(a, TRAIN[i])
                        - beam_model_log_pseq(ref, TRAIN[i])) < 1e-9,
                   "add then subtract must be the identity");
    }
    beam_model_destroy(a);
    beam_model_destroy(b);
    beam_model_destroy(ref);
    PASS();
}

static void test_add_equals_counting_together(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 3; cfg.max_length = 12;
    BeamModel *a = beam_model_new(&cfg);
    BeamModel *b = beam_model_new(&cfg);
    BeamModel *whole = beam_model_new(&cfg);
    beam_model_observe(a, TRAIN, WEIGHT, 5);
    beam_model_observe(b, TRAIN + 5, WEIGHT + 5, N_TRAIN - 5);
    beam_model_observe(whole, TRAIN, WEIGHT, N_TRAIN);
    beam_model_finalize(whole);

    ASSERT_MSG(beam_model_add(a, b) == BEAM_OK, "add");
    ASSERT_MSG(beam_model_finalize(a) == BEAM_OK, "finalize");
    ASSERT_MSG(beam_model_n_observed(a) == beam_model_n_observed(whole),
               "counts must agree");
    for (uint32_t i = 0; i < N_TRAIN; i++) {
        ASSERT_MSG(fabs(beam_model_log_pseq(a, TRAIN[i])
                        - beam_model_log_pseq(whole, TRAIN[i])) < 1e-9,
                   "counting in shards must equal counting together");
    }
    beam_model_destroy(a);
    beam_model_destroy(b);
    beam_model_destroy(whole);
    PASS();
}

/* ── Runner ──────────────────────────────────────────────────── */

/* ── Positional marginals over a wide dynamic range ──────────── */

/**
 * Every row of a clamped marginal is a distribution, on a trellis whose live
 * states span thousands of nats.
 *
 * Regression for a defect found by review. The forward sweep carried `alpha`
 * linearly and renormalised it once per layer by the largest edge weight in
 * that layer -- and no single factor per layer can hold a trellis that wide.
 * The states that underflowed to zero were skipped from then on, so rows came
 * back summing to 5.9e-264 while the call reported BEAM_OK. Six of sixty rows
 * were lost here, including PINNED positions, whose row must be one-hot.
 *
 * Nothing exotic is needed to reach it: this is `beam_model_config_default()`
 * with the alphabet and the length changed. The sweep now carries logarithms,
 * as the backward half always did.
 */
static void test_clamped_marginals_survive_a_wide_dynamic_range(void) {
    enum { NSEQ = 64, LEN = 60 };
    static char store[NSEQ][72];
    static const char *seqs[NSEQ];
    static double ab[NSEQ];
    /* Two periodic dialects of differing length, so the trellis is deep and
     * its paths are very unequally weighted. */
    for (uint32_t s = 0; s < NSEQ; ++s) {
        const uint32_t n = 54u + (s % 11u);
        const char *cyc = (s % 2u) ? "ACGT" : "AACCGGTT";
        const uint32_t clen = (s % 2u) ? 4u : 8u;
        for (uint32_t i = 0; i < n; ++i)
            store[s][i] = cyc[(i + s) % clen];
        store[s][n] = '\0';
        seqs[s] = store[s];
        ab[s] = 1.0 + (double)(s % 7u);
    }

    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = BEAM_ALPHABET_NT;
    cfg.order = 3;
    cfg.max_length = 70;
    BeamModel *m = beam_model_new(&cfg);
    ASSERT_MSG(m != NULL, "nucleotide model built");
    ASSERT_MSG(beam_model_observe(m, seqs, ab, NSEQ) == BEAM_OK, "observed");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalized");

    const uint32_t NR = BEAM_NT_RESIDUES;
    double *out = (double *)malloc((size_t)LEN * NR * sizeof(double));
    uint8_t *clamp = (uint8_t *)malloc(LEN);
    ASSERT_MSG(out && clamp, "alloc");
    memset(clamp, BEAM_RESIDUE_INVALID, LEN);
    clamp[7]  = 0u;   /* A */
    clamp[52] = 2u;   /* G */
    clamp[54] = 1u;   /* C */

    double logz = 0.0;
    ASSERT_MSG(beam_model_positional_marginals(m, LEN, clamp, out, &logz)
               == BEAM_OK, "clamped marginals");
    /* Thousands of nats down was reachable when an unobserved cell could be
     * floored at 1e-300. Under the hierarchical prior an unobserved cell is
     * its parent's probability shrunk by the prior's strengths, so the depth
     * of a clamped mass is set by how unlike the corpus the pins are rather
     * than by a floor artefact. The claim that matters is that the mass is
     * real and far below the mode, and that the log-space path returns it at
     * all. */
    ASSERT_MSG(isfinite(logz) && logz < -5.0,
               "the clamped mass is real and below the mode");

    for (uint32_t i = 0; i < LEN; ++i) {
        double s = 0.0;
        for (uint32_t x = 0; x < NR; ++x) s += out[(size_t)i * NR + x];
        ASSERT_MSG(fabs(s - 1.0) < 1e-9, "every row is a distribution");
    }
    /*
     * A pinned row is one-hot: that is the correct conditional, and the rows
     * that used to come back as 5.9e-264 were pinned ones. Sixty layers of
     * accumulation put these about 1.5e-12 from one, which is rounding; the
     * defect this guards against was 264 orders of magnitude away.
     */
    ASSERT_MSG(fabs(out[(size_t)7 * NR + 0] - 1.0) < 1e-9, "x7 is A");
    ASSERT_MSG(fabs(out[(size_t)52 * NR + 2] - 1.0) < 1e-9, "x52 is G");
    ASSERT_MSG(fabs(out[(size_t)54 * NR + 1] - 1.0) < 1e-9, "x54 is C");
    for (uint32_t x = 1; x < NR; ++x)
        ASSERT_MSG(out[(size_t)7 * NR + x] == 0.0,
                   "and carries nothing anywhere else");

    free(out); free(clamp);
    beam_model_destroy(m);
    PASS();
}

/* ── Tilted sweeps at a negative q ────────────────────────────── */

/**
 * A negative tilt must not overflow the forward sweeps.
 *
 * Regression for a defect found by review, in shipped code. The tilted sweeps
 * rescaled each layer by `q * wmax`, where `wmax` is the largest UNTILTED
 * weight. For `q < 0` the largest tilted weight sits at the SMALLEST untilted
 * one, so `q * wmax` is a minimum instead: every `exp(q * w - qmax)` became an
 * `exp` of a large positive number and the layer overflowed to infinity.
 *
 * The trigger was ordinary at the time -- the open world with backoff off,
 * where unobserved cells sat at `ln(1e-300)` and any `|q| > 1.03` overflowed.
 * It was not a loud failure: `log_mellin(-5)` returned `-inf` and
 * `hill_number(-5)` returned `0.0`, both with BEAM_OK, and at `q = -1.5` the
 * answer came back FINITE and wrong, which is worse than either. The prior's
 * weights are not that wide, but a steep negative tilt still puts the largest
 * tilted weight at the smallest untilted one, which is the case that broke.
 *
 * The reference is the model scoring its own support -- every nucleotide
 * string up to max_length, N included -- one sequence at a time, which shares
 * no sweep with the quantity under test.
 */
static void test_a_negative_tilt_does_not_overflow_the_sweeps(void) {
    static const char *NT_TRAIN[10] = {
        "ACGTA", "ACGTT", "AGGTA", "ACCTA", "ACGAA",
        "TCGTA", "ACGTG", "ACGTC", "AGGTT", "TCGAA",
    };
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = BEAM_ALPHABET_NT;
    cfg.order = 3; cfg.max_length = 5;
    BeamModel *m = beam_model_new(&cfg);
    ASSERT_MSG(m != NULL, "model built");
    ASSERT_MSG(beam_model_observe(m, NT_TRAIN, NULL, 10) == BEAM_OK, "observed");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "finalized");

    /* The letters are the alphabet's own, read from its descriptor, so the
     * enumeration is the whole support -- N included -- by construction. */
    const BeamAlphabetInfo *ai = beam_alphabet_info(BEAM_ALPHABET_NT);
    char letters[BEAM_NT_RESIDUES + 1];
    for (uint32_t x = 0; x < BEAM_NT_RESIDUES; ++x) letters[x] = ai->idx_to_char[x];
    letters[BEAM_NT_RESIDUES] = '\0';
    uint32_t n = 0;
    double *lp = score_every_string(m, letters, 5u, &n, NULL);
    ASSERT_MSG(lp != NULL && n == 3905u, "enumerate 5 + 25 + ... + 3125");
    uint32_t infinite = 0;
    for (uint32_t i = 0; i < n; ++i) if (!isfinite(lp[i])) infinite++;
    ASSERT_MSG(infinite == 0u, "every string is in the support");

    const double qs[5] = {-0.5, -1.5, -2.0, -5.0, -24.0};
    for (uint32_t k = 0; k < 5u; ++k) {
        const double q = qs[k];
        /* ln sum_s P(s)^q over the whole support, by enumeration. */
        double mx = -INFINITY, acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double v = q * lp[i];
            if (v > mx) { acc *= exp(mx - v); mx = v; acc += 1.0; }
            else acc += exp(v - mx);
        }
        const double want = mx + log(acc);
        double got = 0.0;
        ASSERT_MSG(beam_model_log_mellin(m, q, &got) == BEAM_OK, "log_mellin");
        ASSERT_MSG(isfinite(got),
                   "a negative tilt has a finite answer and must not return "
                   "-inf with a success code");
        ASSERT_MSG(fabs(got - want) < 1e-9 * fabs(want),
                   "and it is the answer the model's own scores give");
    }
    free(lp);
    beam_model_destroy(m);
    PASS();
}

/* ── A zero anchor weight ─────────────────────────────────────── */

/**
 * `weight_forward = 0` must not put NaNs in the edge weights.
 *
 * Regression for a defect found by review, in the closed world that has since
 * been removed. A dead cell mixed to `-inf`, and the forward half formed
 * `weight_forward * mix`, so a weight of zero made `0 * -inf` a NaN rather
 * than the `-inf` it must be. The BACKWARD half was already guarded, and that
 * asymmetry is what gave the defect away.
 *
 * Nothing rejected the weight -- the config validates only `>= 0` -- and the
 * NaNs were latent here, because every sweep iterates reached states and
 * skipped them. On a larger corpus they were not latent: `finalize` reported
 * that the model could generate nothing. Measured on this model before the
 * fix: 608,573 NaN edge weights of 1,666,980.
 *
 * The prior leaves no cell at `-inf`, so the product that broke no longer
 * arises from the tables. The check stays because the weight is still legal
 * and still multiplies every forward log probability, and any `-inf` the
 * trellis itself uses for an impossible edge still meets it.
 */
/*
 * Both storage modes, because the first version of this test checked only one
 * and the defect survived in the other for exactly that reason.
 *
 * The C default was then dense, so building from the default exercised the
 * DENSE kernel -- which the fix guarded -- while Python selected sparse, so
 * the path users actually ran was the unguarded one, and it still produced
 * 115 NaN edge weights of 3,519,180 on this model. A test that takes the
 * default configuration tests the default configuration, not the shipped one.
 */
static void zero_forward_weight_one_mode(bool sparse) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 3; cfg.max_length = 12;
    cfg.sparse = sparse;
    cfg.weight_forward = 0.0; cfg.weight_backward = 1.0;
    BeamModel *m = beam_model_new(&cfg);
    ASSERT_MSG(m != NULL, "a zero anchor weight is a legal configuration");
    ASSERT_MSG(beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) == BEAM_OK, "obs");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK,
               "and finalizes rather than reporting the model generates nothing");

    /* `A`, `R` and `NON` are macros in this file, so the locals are named
     * around them. */
    const uint32_t n_st = beam_model_n_states(m);
    const uint32_t n_re = beam_model_n_residues(m);
    double *w = (double *)malloc((size_t)n_st * n_re * sizeof(double));
    ASSERT_MSG(w != NULL, "alloc");
    long nans = 0;
    for (uint32_t i = 0; i < 10u; ++i) {
        beam_layer_weights(m, i, 10u, w, NULL);
        for (size_t k = 0; k < (size_t)n_st * n_re; ++k)
            if (isnan(w[k])) nans++;
    }
    ASSERT_MSG(nans == 0, "no edge weight is a NaN");
    ASSERT_MSG(isfinite(beam_model_log_pseq(m, TRAIN[0])),
               "and a training sequence still scores");
    free(w);
    beam_model_destroy(m);
}

static void test_a_zero_forward_weight_leaves_no_nan_edge_weights(void) {
    const int before = fail_count;
    zero_forward_weight_one_mode(false);   /* dense  */
    if (fail_count != before) return;
    zero_forward_weight_one_mode(true);    /* sparse */
    if (fail_count != before) return;
    PASS();
}

static void test_an_illegal_row_count_is_not_blamed_on_the_budget(void) {
    /*
     * nt, order 9, max_length 500: 5.04e9 rows against BEAM_MAX_ROWS, which
     * no budget can fix. beam_model_new validates before it sizes anything,
     * so this is the config validator's sentence, and the lifecycle row guard
     * behind it is unreachable from here by construction. If a later ceiling
     * raise makes the guard reachable again, its place ahead of the budget
     * guard is what keeps its message honest.
     */
    const uint64_t before = beam_model_memory_budget();
    beam_model_set_memory_budget(1ull << 62);
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 9;
    cfg.max_length = 500;
    BeamModel *m = beam_model_new(&cfg);
    const BeamError err = beam_last_error();
    const char *msg = beam_error_message();
    const int has_rows = strstr(msg, "table rows") != NULL;
    const int has_budget = strstr(msg, "budget") != NULL;
    beam_model_set_memory_budget(before);
    if (m) beam_model_destroy(m);
    ASSERT_MSG(m == NULL, "the configuration is refused");
    ASSERT_MSG(err == BEAM_ERR_PARAM_OUT_OF_RANGE, "refused as out of range");
    ASSERT_MSG(has_rows, "the caller is told what overflowed");
    ASSERT_MSG(!has_budget, "raising the budget cannot fix a row count");
    PASS();
}

static void test_legal_rows_with_real_memory_demand_get_the_budget_answer(void) {
    /*
     * nt, order 8, max_length 512: 859,963,392 rows per direction, legal
     * against BEAM_MAX_ROWS, and 1.72e9 across both directions, so its sparse
     * demand exceeds the 4 GiB default. The budget's answer must survive the
     * guard reorder.
     */
    const uint64_t before = beam_model_memory_budget();
    beam_model_set_memory_budget(4ull << 30);
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 8;
    cfg.max_length = 512;
    cfg.sparse = true;
    BeamModel *m = beam_model_new(&cfg);
    const BeamError err = beam_last_error();
    const int has_budget = strstr(beam_error_message(), "budget") != NULL;
    beam_model_set_memory_budget(before);
    if (m) beam_model_destroy(m);
    ASSERT_MSG(m == NULL, "the configuration is refused");
    ASSERT_MSG(err == BEAM_ERR_BUDGET, "refused as over budget");
    ASSERT_MSG(has_budget, "a budget refusal names the budget");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\n=== BEAM (Ensemble of Dual Graph Experts) ===\n");

    RUN_TEST(test_defaults_are_the_measured_ones);
    RUN_TEST(test_provenance_is_recorded_and_aggregated);
    RUN_TEST(test_log_z_splits_across_its_layers);
    RUN_TEST(test_depth_occupancy_sums_to_the_nonzero_cells);
    RUN_TEST(test_depth_occupancy_reads_a_bitmap_as_it_reads_thawed_counts);
    RUN_TEST(test_a_compacted_model_cannot_report_depth_occupancy);
    RUN_TEST(test_single_anchor_weights_are_accepted);
    RUN_TEST(test_either_storage_layout_is_a_valid_configuration);
    RUN_TEST(test_a_config_past_its_alphabets_ceiling_is_refused_by_name);
    RUN_TEST(test_an_amino_acid_ceiling_is_not_the_nucleotide_one);
    RUN_TEST(test_a_short_model_is_still_written_as_format_9);
    RUN_TEST(test_a_long_model_is_written_as_format_10);
    RUN_TEST(test_both_formats_load);
    RUN_TEST(test_a_format_11_file_says_upgrade_beam);
    RUN_TEST(test_sparse_rows_boundaries_and_erase);
    RUN_TEST(test_sparse_growth_failure_is_atomic);
    RUN_TEST(test_sparse_matches_dense_bit_for_bit);
    RUN_TEST(test_the_state_is_exactly_one_context_wide);
    RUN_TEST(test_observe_counts_and_rejects);

    RUN_TEST(test_forward_context_packing);
    RUN_TEST(test_backward_context_packing);
    RUN_TEST(test_backward_context_from_state_matches_the_sequence);
    RUN_TEST(test_backward_wide_context_matches_the_sequence);
    RUN_TEST(test_a_top_k_search_cannot_split_its_way_past_the_budget);
    RUN_TEST(test_the_top_k_merge_buffer_is_refused_before_it_is_taken);
    RUN_TEST(test_both_crc_paths_match_the_polynomial);
    RUN_TEST(test_crc32c_table_matches_the_polynomial);
    RUN_TEST(test_threads_setting_round_trips);
    RUN_TEST(test_results_do_not_depend_on_the_thread_count);
    RUN_TEST(test_layer_weights_reproduce_the_scorer);

    RUN_TEST(test_scores_are_finite_and_ordered);
    RUN_TEST(test_c_anchor_penalises_a_bad_terminus);
    RUN_TEST(test_rejects_unusable_sequences);
    RUN_TEST(test_batch_matches_scalar);
    RUN_TEST(test_packed_matches_scalar_and_refuses_bad_offsets);
    RUN_TEST(test_explain_reconstructs_the_score);

    RUN_TEST(test_partition_normalises);
    RUN_TEST(test_length_prior_normalises);

    RUN_TEST(test_support_is_all_of_sequence_space);
    RUN_TEST(test_live_frontier_invariants_hold_at_every_order);
    RUN_TEST(test_live_cache_returns_identical_answers);
    RUN_TEST(test_live_cache_is_dropped_by_every_mutation);
    RUN_TEST(test_a_thaw_allocates_each_partition_once_at_its_size);
    RUN_TEST(test_the_strengths_do_not_depend_on_sharing_a_rows_term);
    RUN_TEST(test_the_strengths_do_not_depend_on_sharing_a_cells_term);
    RUN_TEST(test_a_small_finalize_asks_for_scratch_its_own_size);
    RUN_TEST(test_finalized_tables_do_not_depend_on_the_thread_count);
    RUN_TEST(test_an_operand_is_left_frozen_and_no_larger);
    RUN_TEST(test_a_frozen_operand_gives_what_a_thawed_one_gives);
    RUN_TEST(test_a_copy_is_finalized_under_its_sources_strengths);
    RUN_TEST(test_a_copy_is_the_model_add_then_finalize_builds);
    RUN_TEST(test_only_a_copy_takes_its_sources_strengths);
    RUN_TEST(test_live_cache_respects_the_memory_bound);
    RUN_TEST(test_hill_numbers);

    RUN_TEST(test_spectrum_totals_and_identity);
    RUN_TEST(test_accumulator_max_is_not_the_surprisal);
    RUN_TEST(test_accumulator_max_ignores_an_earlier_threads_error);

    RUN_TEST(test_sampling);
    RUN_TEST(test_sampling_is_reproducible);

    RUN_TEST(test_subtract_is_the_additive_inverse);
    RUN_TEST(test_subtract_restores_the_sequence_counters);
    RUN_TEST(test_subtract_refuses_to_empty_the_model);
    RUN_TEST(test_failures_carry_a_message);
    RUN_TEST(test_save_load_round_trip);
    RUN_TEST(test_legacy_format_files_are_refused_by_name);
    RUN_TEST(test_corrupt_file_is_rejected);
    RUN_TEST(test_a_header_length_past_the_arrays_is_corrupt);
    RUN_TEST(test_an_over_length_sequence_scores_minus_infinity);
    RUN_TEST(test_compact_keeps_scores);

    RUN_TEST(test_log_mellin_endpoints);
    RUN_TEST(test_hill_matches_mellin);
    RUN_TEST(test_surprisal_mean_is_the_entropy);
    RUN_TEST(test_surprisal_moments_by_enumeration);
    RUN_TEST(test_cumulants_follow_from_moments);
    RUN_TEST(test_surprisal_range_by_enumeration);
    RUN_TEST(test_length_marginals_decompose);
    RUN_TEST(test_top_k_by_enumeration);
    RUN_TEST(test_top_sequence_attains_the_minimum_surprisal);
    RUN_TEST(test_add_then_subtract_is_identity);
    RUN_TEST(test_add_equals_counting_together);
    RUN_TEST(test_spectrum_pair_equals_two_spectra);
    RUN_TEST(test_spectra_by_length_equal_one_at_a_time);
    RUN_TEST(test_length_derivatives_mix_to_the_pooled_moments);
    RUN_TEST(test_posterior_shrinks_towards_the_prior);
    RUN_TEST(test_posterior_of_a_model_with_itself_keeps_its_scores);
    RUN_TEST(test_finalize_rolls_back_on_allocation_failure);
    RUN_TEST(test_a_sweep_that_runs_out_of_memory_is_never_a_silent_answer);
    RUN_TEST(test_clamped_marginals_survive_a_wide_dynamic_range);
    RUN_TEST(test_a_negative_tilt_does_not_overflow_the_sweeps);
    RUN_TEST(test_a_zero_forward_weight_leaves_no_nan_edge_weights);
    RUN_TEST(test_an_illegal_row_count_is_not_blamed_on_the_budget);
    RUN_TEST(test_legal_rows_with_real_memory_demand_get_the_budget_answer);

    return beam_test_finish();
}
