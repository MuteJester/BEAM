/**
 * @file test_row_home.c
 * @brief The resolved-row index names the rows the hierarchy walk finds.
 *
 * `beam_row_home_install` resolves every top row of the sparse tables once so
 * that a by-length driver stops walking to the same ancestors once per
 * length. It is an optimisation and must be nothing else, so what is pinned
 * here is identity rather than speed:
 *
 *   - a row read through its home is THE row the walk returns -- the same
 *     pointers into the same payload, not merely equal numbers;
 *   - a partition function summed through the homes has the same bits as one
 *     summed by walking, which is what finalize's output is made of;
 *   - a budget with no room for the index still finalizes, to the same bits,
 *     because skipping the index is a fallback and not a refusal.
 *
 * Not pinned here, because no assertion can see it: that finalize releases
 * the index. It installs it on its private copy of the model, so one left
 * behind is a leak and nothing else. The sanitizer build is what catches
 * that, and this file runs under it.
 *
 * The models are small and sparse on purpose. A row can live in three kinds
 * of place -- the top table, a lower level, the uniform row -- and the first
 * test refuses to pass unless it has seen all three.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_AA 14
static const char *AA[N_AA] = {
    "CASSF",   "CASSY",   "CAGSF",  "CGSSF",   "CASSL",  "CTSSF",  "CASSQ",
    "CASSFGH", "CASSYWM", "CAGSFK", "CGSSFPD", "CASSLN", "CTSSFR", "CASSQEV",
};
#define N_NT 3
static const char *NT[N_NT] = { "ACGTACGGTCA", "ACGTTTGACCAGT", "GGCATCA" };

static BeamModel *build(BeamAlphabet alphabet, uint32_t order,
                        uint32_t max_length, bool sparse,
                        const char **seqs, uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = alphabet;
    cfg.order = order;
    cfg.max_length = max_length;
    cfg.sparse = sparse;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs, NULL, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static bool same_row(const BeamLogRow *a, const BeamLogRow *b) {
    return a->dense == b->dense && a->index == b->index && a->dict == b->dict
        && a->step == b->step && a->mask == b->mask
        && a->present == b->present;
}

/** Every row, both directions: walk it, then read it through its home. */
static bool homes_match_the_walk(BeamModel *m, uint32_t seen[3]) {
    const size_t n_rows = (size_t)m->max_len * m->n_ctx;
    BeamLogRow *walked = (BeamLogRow *)malloc(BEAM_DIRS * n_rows
                                              * sizeof(BeamLogRow));
    if (!walked) return false;
    for (uint32_t d = 0; d < BEAM_DIRS; ++d)
        for (uint32_t depth = 0; depth < m->max_len; ++depth)
            for (uint32_t c = 0; c < m->n_ctx; ++c)
                walked[d * n_rows + (size_t)depth * m->n_ctx + c] =
                    beam_lp_row(m, d, depth, c);

    bool ok = beam_row_home_install(m);
    for (uint32_t d = 0; d < BEAM_DIRS && ok; ++d)
        for (uint32_t depth = 0; depth < m->max_len && ok; ++depth)
            for (uint32_t c = 0; c < m->n_ctx && ok; ++c) {
                const size_t q = (size_t)depth * m->n_ctx + c;
                const BeamLogRow r = beam_lp_row(m, d, depth, c);
                ok = same_row(&r, &walked[d * n_rows + q]);
                const uint32_t level =
                    m->row_home[d][q] >> BEAM_HOME_LEVEL_SHIFT;
                seen[level == m->order ? 0 : level == BEAM_HOME_UNIFORM ? 2 : 1]++;
            }
    beam_row_home_drop(m);
    free(walked);
    return ok;
}

static void test_a_home_is_the_row_the_walk_returns(void) {
    BeamModel *aa = build(BEAM_ALPHABET_AA, 3u, 12u, true, AA, N_AA);
    BeamModel *nt = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(aa != NULL && nt != NULL, "a model did not build");
    uint32_t seen[3] = { 0u, 0u, 0u };
    const bool ok_aa = homes_match_the_walk(aa, seen);
    const bool ok_nt = homes_match_the_walk(nt, seen);
    const bool dropped = !aa->row_home[0] && !aa->row_home[1];
    beam_model_destroy(aa); beam_model_destroy(nt);
    ASSERT_MSG(ok_aa, "an amino-acid row read through its home differs");
    ASSERT_MSG(ok_nt, "a nucleotide row read through its home differs");
    ASSERT_MSG(seen[0] && seen[1] && seen[2],
               "the models must exercise top, ancestor and uniform homes");
    ASSERT_MSG(dropped, "drop left a home installed");
    PASS();
}

static void test_a_partition_function_has_the_same_bits_either_way(void) {
    BeamModel *m = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(m != NULL, "the model did not build");
    bool same = true, finite = false;
    for (uint32_t L = 1; L < m->n_len_slots && same; ++L) {
        double walk = NAN, home = NAN;
        same = beam_compute_log_z(m, L, &walk, NULL) == BEAM_OK;
        same = same && beam_row_home_install(m)
            && beam_compute_log_z(m, L, &home, NULL) == BEAM_OK;
        beam_row_home_drop(m);
        same = same && memcmp(&walk, &home, sizeof walk) == 0
            && memcmp(&walk, &m->log_z[L], sizeof walk) == 0;
        finite = finite || isfinite(walk);
    }
    beam_model_destroy(m);
    ASSERT_MSG(same, "a partition function moved when the homes were used");
    ASSERT_MSG(finite, "no length had a finite partition function to compare");
    PASS();
}

/** Observed but not finalized, so a test can finalize under its own budget. */
static BeamModel *observed_nt(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = BEAM_ALPHABET_NT;
    cfg.order = 4u;
    cfg.max_length = 16u;
    cfg.sparse = true;
    BeamModel *m = beam_model_new(&cfg);
    if (m && beam_model_observe(m, NT, NULL, N_NT) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/**
 * Three budgets, one answer: no room for the index, room for it beside
 * exactly one sweep, and room to spare.
 *
 * Only the finalize runs under the narrowed budget. `beam_model_new` charges
 * the tables against it too, and would refuse this model outright.
 */
static void test_a_budget_without_room_for_it_finalizes_the_same(void) {
    const uint64_t original = beam_model_memory_budget();
    BeamModel *wide = observed_nt(), *tight = observed_nt(),
              *beside = observed_nt();
    ASSERT_MSG(wide && tight && beside, "a model did not build");
    const uint64_t per = beam_logz_sweep_bytes(wide->n_states, wide->n_residues,
                                               wide->state_shift);
    const uint64_t home = beam_row_home_bytes(wide);

    const BeamError e_wide = beam_model_finalize(wide);
    beam_model_set_memory_budget(per);            /* one sweep, nothing else */
    const BeamError e_tight = beam_model_finalize(tight);
    beam_model_set_memory_budget(home + per);     /* the index and one sweep */
    const BeamError e_beside = beam_model_finalize(beside);
    beam_model_set_memory_budget(original);

    const size_t n = (size_t)wide->n_len_slots * sizeof(double);
    const bool ran = e_wide == BEAM_OK && e_tight == BEAM_OK
                  && e_beside == BEAM_OK;
    const bool same = ran && memcmp(wide->log_z, tight->log_z, n) == 0
                   && memcmp(wide->log_z, beside->log_z, n) == 0;
    beam_model_destroy(wide); beam_model_destroy(tight);
    beam_model_destroy(beside);
    ASSERT_MSG(home > per, "the tight budget must be too small for the index");
    ASSERT_MSG(ran, "a narrowed budget refused; the index is optional");
    ASSERT_MSG(same, "a narrowed budget finalized to different bits");
    PASS();
}

static void test_a_dense_model_has_nothing_to_resolve(void) {
    BeamModel *m = build(BEAM_ALPHABET_AA, 2u, 8u, false, AA, N_AA);
    ASSERT_MSG(m != NULL, "the model did not build");
    const uint64_t bytes = beam_row_home_bytes(m);
    const bool installed = beam_row_home_install(m);
    const bool none = !m->row_home[BEAM_FWD] && !m->row_home[BEAM_BWD];
    beam_row_home_drop(m);
    beam_model_destroy(m);
    ASSERT_MSG(bytes == 0u && !installed && none,
               "a dense model stores every row and must install nothing");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nthe resolved-row index\n");
    RUN_TEST(test_a_home_is_the_row_the_walk_returns);
    RUN_TEST(test_a_partition_function_has_the_same_bits_either_way);
    RUN_TEST(test_a_budget_without_room_for_it_finalizes_the_same);
    RUN_TEST(test_a_dense_model_has_nothing_to_resolve);
    return beam_test_finish();
}
