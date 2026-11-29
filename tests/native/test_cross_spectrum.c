/**
 * @file test_cross_spectrum.c
 * @brief One model's surprisal spectrum under another model's draws.
 *
 * `beam_model_cross_spectrum` is `beam_model_spectrum` with the probability
 * taken from a second model. What is pinned:
 *
 *   - with the second model the first, it IS the spectrum, to the bit;
 *   - its bins and its unspellable mass total the source's prior of the
 *     length, whatever the two models are;
 *   - what the scored model cannot spell is counted beside the grid and is
 *     exactly the enumerated probability of those sequences;
 *   - models of different shapes, a length one of them lacks, and a grid
 *     that does not fit the budget are refused.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_NT 8
static const char *NT[N_NT] = { "ACGTACG", "ACGTTTG", "GGCATCA", "ACGTACC",
                                "GGCATC", "ACGTTT", "ACGAAC", "TTGCA" };
#define N_BG 9
static const char *BG[N_BG] = { "TTGACCA", "CAGTCAG", "GATTACA", "CCGGTTA",
                                "AGCTAG", "TCGATC", "GGGCCC", "ATATA", "CGCGC" };
#define N_AA 5
static const char *AA[N_AA] = { "CASSLGQ", "CASSLGN", "CASRLGQ", "CASSPG",
                                "CASSF" };

static BeamModel *build(BeamAlphabet alphabet, uint32_t order, bool sparse,
                        const char **seqs, uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = 8u;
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

#define BINS 128u

static void test_a_model_against_itself_is_its_spectrum(void) {
    BeamModel *ms[4] = {
        build(BEAM_ALPHABET_NT, 2, true, NT, N_NT),
        build(BEAM_ALPHABET_NT, 3, false, NT, N_NT),
        build(BEAM_ALPHABET_AA, 2, true, AA, N_AA),
        build(BEAM_ALPHABET_NT, 3, true, BG, N_BG),
    };
    /* The same model built twice: a second object, not a second pointer. */
    BeamModel *twin = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    ASSERT_MSG(ms[0] && ms[1] && ms[2] && ms[3] && twin, "model did not build");
    static const int TEAMS[] = { 0, 1, 3 };
    uint32_t wrong = 0, checked = 0;
    for (int t = 0; t < 3; ++t) {
        beam_model_set_threads(TEAMS[t]);
        for (int i = 0; i < 4; ++i) {
            for (uint32_t L = 1; L <= 8u; ++L) {
                double want[BINS], got[BINS], ds_w = 0.0, ds_g = 0.0, lost = -1.0;
                if (beam_model_spectrum(ms[i], false, L, BINS, 0.0, want, &ds_w)
                    != BEAM_OK) continue;
                const BeamModel *src = (i == 0 && (L & 1u)) ? twin : ms[i];
                if (beam_model_cross_spectrum(ms[i], src, L, BINS, 0.0, got,
                                              &lost, &ds_g) != BEAM_OK
                    || memcmp(got, want, sizeof got) != 0 || ds_g != ds_w
                    || lost != 0.0)
                    wrong++;
                checked++;
            }
        }
    }
    beam_model_set_threads(0);
    for (int i = 0; i < 4; ++i) beam_model_destroy(ms[i]);
    beam_model_destroy(twin);
    ASSERT_MSG(checked >= 60u, "too few lengths were compared");
    ASSERT_MSG(wrong == 0u, "a model against itself is not its own spectrum");
    PASS();
}

static void test_the_mass_is_the_sources_prior_of_the_length(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    BeamModel *b = build(BEAM_ALPHABET_NT, 2, false, BG, N_BG);
    ASSERT_MSG(a && b, "model did not build");
    double worst = 0.0;
    for (uint32_t L = 1; L <= 8u; ++L) {
        double w[BINS], lost = 0.0, tot = 0.0;
        if (beam_model_cross_spectrum(a, b, L, BINS, 0.0, w, &lost, NULL)
            != BEAM_OK) { worst = 1.0; break; }
        for (uint32_t i = 0; i < BINS; ++i) tot += w[i];
        const double want = exp(b->log_pi[L]);
        const double err = fabs(tot + lost - want) / want;
        if (err > worst) worst = err;
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(worst < 1e-12, "the bins do not total the source's length prior");
    PASS();
}

static void test_what_cannot_be_spelt_is_counted_beside_the_grid(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, false, NT, N_NT);
    BeamModel *b = build(BEAM_ALPHABET_NT, 2, false, BG, N_BG);
    ASSERT_MSG(a && b, "model did not build");
    /* Forbid residue C at position 2 and residue G at the last position of
     * the scored model, in every context: one in the walk and one that the
     * backward expert only settles at the sink. */
    for (uint32_t c = 0; c < a->n_ctx; ++c) {
        a->lp[BEAM_FWD][beam_ix(a, 2u, c, 1u)] = -INFINITY;
        a->lp[BEAM_BWD][beam_ix(a, 0u, c, 2u)] = -INFINITY;
    }
    const uint32_t L = 5u, R = a->n_residues;
    double w[BINS], lost = 0.0, in_grid = 0.0;
    const BeamError e = beam_model_cross_spectrum(a, b, L, BINS, 0.0, w, &lost, NULL);
    for (uint32_t i = 0; i < BINS; ++i) in_grid += w[i];
    double want_lost = 0.0, want_grid = 0.0;
    uint32_t n = 1;
    for (uint32_t i = 0; i < L; ++i) n *= R;
    char s[8];
    for (uint32_t code = 0; code < n; ++code) {
        uint32_t v = code;
        for (uint32_t i = 0; i < L; ++i) { s[i] = a->alpha->idx_to_char[v % R]; v /= R; }
        s[L] = '\0';
        const double pb = exp(beam_model_log_pseq(b, s));
        if (beam_model_log_pseq(a, s) == -INFINITY) want_lost += pb;
        else want_grid += pb;
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(e == BEAM_OK, "the cross spectrum failed");
    ASSERT_MSG(want_lost > 0.05 * (want_lost + want_grid)
               && want_grid > 0.05 * (want_lost + want_grid),
               "the test forbids too little or too much");
    ASSERT_MSG(fabs(lost - want_lost) < 1e-12 * want_lost,
               "the unspellable mass is not the enumerated one");
    ASSERT_MSG(fabs(in_grid - want_grid) < 1e-12 * want_grid,
               "the mass in the grid is not the enumerated one");
    PASS();
}

/* A source of lower order is the same distribution written with conditionals
 * that ignore the extra context: the grid totals the source's prior of the
 * length, and its mean is the enumerated mean of the scored model's
 * surprisal under the source. */
static void test_a_source_of_lower_order_is_read_as_its_distribution(void) {
    BeamModelConfig cfg;
    uint32_t wrong = 0, tried = 0;
    for (int dense = 0; dense < 2; ++dense) {
        BeamModel *a = build(BEAM_ALPHABET_NT, 3, dense == 0, NT, N_NT);
        ASSERT_MSG(a, "model did not build");
        for (uint32_t lower = 0; lower <= 3u; ++lower) {
            beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
            cfg.order = (uint8_t)(lower ? lower : 1u);
            cfg.max_length = 8u;
            cfg.sparse = dense != 0;
            if (lower == 0u) cfg.alpha[1] = INFINITY;      /* no context at all */
            BeamModel *b = beam_model_new(&cfg);
            ASSERT_MSG(b && beam_model_observe(b, BG, NULL, N_BG) == BEAM_OK
                       && beam_model_finalize(b) == BEAM_OK, "source did not build");
            const uint32_t L = 5u, R = a->n_residues;
            double w[512], lost = -1.0, ds = 0.0, tot = 0.0, mean = 0.0;
            const BeamError e = beam_model_cross_spectrum(a, b, L, 512u, 0.0, w, &lost, &ds);
            for (uint32_t i = 0; i < 512u; ++i) { tot += w[i]; mean += w[i] * (double)i * ds; }
            double want_tot = 0.0, want_mean = 0.0;
            char s[8];
            for (uint32_t code = 0; code < 3125u; ++code) {
                uint32_t v = code;
                for (uint32_t i = 0; i < L; ++i) { s[i] = a->alpha->idx_to_char[v % R]; v /= R; }
                s[L] = '\0';
                const double pb = exp(beam_model_log_pseq(b, s));
                want_tot += pb;
                want_mean += pb * -beam_model_log_pseq(a, s);
            }
            if (e != BEAM_OK || lost != 0.0
                || fabs(tot - want_tot) > 1e-12 * want_tot
                || fabs(mean - want_mean) > 1e-11 * want_mean)
                wrong++;
            tried++;
            beam_model_destroy(b);
        }
        beam_model_destroy(a);
    }
    ASSERT_MSG(tried == 8u && wrong == 0u,
               "a lower-order source did not give its own distribution's grid");
    PASS();
}

static void test_a_pair_that_cannot_be_compared_is_refused(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    BeamModel *o3 = build(BEAM_ALPHABET_NT, 3, true, NT, N_NT);
    BeamModel *aa = build(BEAM_ALPHABET_AA, 2, true, AA, N_AA);
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 2; cfg.max_length = 8u;
    BeamModel *only7 = beam_model_new(&cfg);
    BeamModel *raw = beam_model_new(&cfg);
    ASSERT_MSG(a && o3 && aa && only7 && raw, "model did not build");
    const bool built = beam_model_set_lengths(only7, BEAM_LENGTHS_OBSERVED, NULL, 0) == BEAM_OK
        && beam_model_observe(only7, NT, NULL, 4u) == BEAM_OK
        && beam_model_finalize(only7) == BEAM_OK;
    double w[BINS];
    const BeamError order = beam_model_cross_spectrum(a, o3, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError alpha = beam_model_cross_spectrum(a, aa, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError len_src = beam_model_cross_spectrum(a, only7, 5u, BINS, 0.0, w, NULL, NULL);
    const BeamError len_own = beam_model_cross_spectrum(only7, a, 5u, BINS, 0.0, w, NULL, NULL);
    const BeamError ok7 = beam_model_cross_spectrum(only7, a, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError unbuilt = beam_model_cross_spectrum(a, raw, 7u, BINS, 0.0, w, NULL, NULL);
    const uint64_t budget = beam_model_memory_budget();
    beam_model_set_memory_budget(4096u);
    const BeamError poor = beam_model_cross_spectrum(a, a, 7u, BINS, 0.0, w, NULL, NULL);
    beam_model_set_memory_budget(budget);
    beam_model_destroy(a); beam_model_destroy(o3); beam_model_destroy(aa);
    beam_model_destroy(only7); beam_model_destroy(raw);
    ASSERT_MSG(built, "the observed-lengths model did not build");
    ASSERT_MSG(order == BEAM_ERR_VARIANT_MISMATCH && alpha == BEAM_ERR_VARIANT_MISMATCH,
               "models of different shapes were compared");
    ASSERT_MSG(len_src != BEAM_OK && len_own != BEAM_OK && ok7 == BEAM_OK,
               "a length one model lacks was not refused, or a shared one was");
    ASSERT_MSG(unbuilt == BEAM_ERR_NOT_BUILT, "an unfinalized source was read");
    ASSERT_MSG(poor == BEAM_ERR_BUDGET, "a grid over the budget was allocated");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\ncross-model spectrum\n");
    RUN_TEST(test_a_model_against_itself_is_its_spectrum);
    RUN_TEST(test_the_mass_is_the_sources_prior_of_the_length);
    RUN_TEST(test_what_cannot_be_spelt_is_counted_beside_the_grid);
    RUN_TEST(test_a_source_of_lower_order_is_read_as_its_distribution);
    RUN_TEST(test_a_pair_that_cannot_be_compared_is_refused);
    return beam_test_finish();
}
