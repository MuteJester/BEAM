/**
 * @file test_lengths.c
 * @brief Preparing only chosen lengths (`beam_model_set_lengths`).
 *
 * A finalize computes a partition function per prepared length. A model may
 * choose the lengths the counts contain, under the empirical prior, or a
 * list, under the smoothed prior spread over the list. These tests pin
 *
 *   - that the observed lengths are what a strength too small to add to a
 *     count already gave, bit for bit: the prior and every partition
 *     function;
 *   - that listing every length is the default model, bit for bit;
 *   - that a listed model's prior is the smoothed one over the list, that
 *     an unlisted length has no mass, and that a sequence of one is refused
 *     before anything is counted;
 *   - that a model never told otherwise is every length, and that a bad
 *     request is refused and leaves the model as it was.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_NT 6
static const char *NT[N_NT] = { "ACGTACGGTCA", "ACGTTTGACCAGT", "GGCATCA",
                                "ACGTACGGTCC", "GGCATCG", "ACGTTTGACCAGA" };
#define MAX_LEN 16u

static BeamModel *fresh(double alpha_length) {
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 3;
    cfg.max_length = MAX_LEN;
    if (alpha_length > 0.0) {
        cfg.alpha_length = alpha_length;
        cfg.alpha_length_auto = false;
    }
    return beam_model_new(&cfg);
}

static bool same_prior_and_z(const BeamModel *a, const BeamModel *b) {
    return memcmp(a->log_pi, b->log_pi, a->n_len_slots * sizeof(double)) == 0
        && memcmp(a->log_z, b->log_z, a->n_len_slots * sizeof(double)) == 0;
}

static void test_observed_is_a_vanishing_strength_to_the_bit(void) {
    BeamModel *a = fresh(0.0), *b = fresh(5e-324);
    ASSERT_MSG(a && b, "model did not build");
    ASSERT_MSG(beam_model_set_lengths(a, BEAM_LENGTHS_OBSERVED, NULL, 0u) == BEAM_OK,
               "observed lengths were refused");
    ASSERT_MSG(beam_model_observe(a, NT, NULL, N_NT) == BEAM_OK
               && beam_model_observe(b, NT, NULL, N_NT) == BEAM_OK
               && beam_model_finalize(a) == BEAM_OK
               && beam_model_finalize(b) == BEAM_OK, "build");
    const bool same = same_prior_and_z(a, b);
    uint32_t live = 0;
    for (uint32_t L = 1; L < a->n_len_slots; ++L) live += isfinite(a->log_z[L]) ? 1u : 0u;
    const double s1 = beam_model_log_pseq(a, NT[0]), s2 = beam_model_log_pseq(b, NT[0]);
    const double dead = beam_model_log_pseq(a, "ACGTACGT");
    beam_model_destroy(a);
    beam_model_destroy(b);
    ASSERT_MSG(same, "the prior or a partition function differs");
    ASSERT_MSG(live == 3u, "not exactly the three observed lengths were prepared");
    ASSERT_MSG(memcmp(&s1, &s2, sizeof s1) == 0 && isfinite(s1), "a score differs");
    ASSERT_MSG(dead == -INFINITY, "an unprepared length did not score -inf");
    PASS();
}

static void test_every_length_listed_is_the_default_model(void) {
    uint32_t all[MAX_LEN];
    for (uint32_t L = 0; L < MAX_LEN; ++L) all[L] = L + 1u;
    for (int fixed = 0; fixed < 2; ++fixed) {
        BeamModel *a = fresh(fixed ? 3.5 : 0.0), *b = fresh(fixed ? 3.5 : 0.0);
        ASSERT_MSG(a && b, "model did not build");
        ASSERT_MSG(beam_model_set_lengths(a, BEAM_LENGTHS_LISTED, all, MAX_LEN) == BEAM_OK,
                   "a list of every length was refused");
        ASSERT_MSG(beam_model_observe(a, NT, NULL, N_NT) == BEAM_OK
                   && beam_model_observe(b, NT, NULL, N_NT) == BEAM_OK
                   && beam_model_finalize(a) == BEAM_OK
                   && beam_model_finalize(b) == BEAM_OK, "build");
        const bool same = same_prior_and_z(a, b)
                       && a->cfg.alpha_length == b->cfg.alpha_length;
        beam_model_destroy(a);
        beam_model_destroy(b);
        ASSERT_MSG(same, "listing every length is not the default model");
    }
    PASS();
}

static void test_a_list_is_smoothed_over_the_list_and_nothing_else(void) {
    static const uint32_t LIST[4] = { 7u, 9u, 11u, 13u };
    BeamModel *m = fresh(2.0);
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, LIST, 4u) == BEAM_OK
               && beam_model_observe(m, NT, NULL, N_NT) == BEAM_OK
               && beam_model_finalize(m) == BEAM_OK, "build");
    /* Two each at 7, 11 and 13; none at 9. */
    static const double N[4] = { 2.0, 0.0, 2.0, 2.0 };
    double worst = 0.0, total = 0.0;
    bool others_dead = true;
    for (uint32_t L = 1; L < m->n_len_slots; ++L) {
        int at = -1;
        for (int k = 0; k < 4; ++k) if (LIST[k] == L) at = k;
        if (at < 0) { others_dead = others_dead && m->log_pi[L] == -INFINITY; continue; }
        const double want = (N[at] + 2.0 / 4.0) / (6.0 + 2.0);
        const double d = fabs(exp(m->log_pi[L]) - want) / want;
        if (d > worst) worst = d;
        total += exp(m->log_pi[L]);
    }
    /* A sequence of an unlisted length is refused, and nothing is counted. */
    static const char *BAD[2] = { "ACGTACG", "ACGTACGT" };
    const double before = m->total_weight;
    const BeamError e = beam_model_observe(m, BAD, NULL, 2u);
    const bool untouched = m->total_weight == before && m->finalized;
    beam_model_destroy(m);
    ASSERT_MSG(worst < 1e-13, "the listed prior is not the smoothed one over the list");
    ASSERT_MSG(fabs(total - 1.0) < 1e-12, "the listed prior does not sum to one");
    ASSERT_MSG(others_dead, "an unlisted length has mass");
    ASSERT_MSG(e == BEAM_ERR_PARAM_OUT_OF_RANGE, "an unlisted length was accepted");
    ASSERT_MSG(untouched, "a refused observation changed the model");
    PASS();
}

static void test_a_bad_request_is_refused_and_changes_nothing(void) {
    BeamModel *m = fresh(0.0);
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(beam_model_lengths_mode(m) == BEAM_LENGTHS_ALL,
               "a new model does not prepare every length");
    ASSERT_MSG(beam_model_observe(m, NT, NULL, N_NT) == BEAM_OK
               && beam_model_finalize(m) == BEAM_OK, "build");
    static const uint32_t ZERO[1] = { 0u }, FAR[1] = { MAX_LEN + 1u }, SHORT[2] = { 7u, 11u };
    const BeamError e1 = beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, NULL, 0u);
    const BeamError e2 = beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, ZERO, 1u);
    const BeamError e3 = beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, FAR, 1u);
    const BeamError e4 = beam_model_set_lengths(m, (BeamLengths)7, NULL, 0u);
    /* The model holds length 13, which this list leaves out. */
    const BeamError e5 = beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, SHORT, 2u);
    const bool untouched = m->finalized && beam_model_lengths_mode(m) == BEAM_LENGTHS_ALL;
    beam_model_destroy(m);
    ASSERT_MSG(e1 == BEAM_ERR_PARAM_OUT_OF_RANGE && e2 == BEAM_ERR_PARAM_OUT_OF_RANGE
               && e3 == BEAM_ERR_PARAM_OUT_OF_RANGE && e4 == BEAM_ERR_PARAM_OUT_OF_RANGE
               && e5 == BEAM_ERR_PARAM_OUT_OF_RANGE, "a bad request was accepted");
    ASSERT_MSG(untouched, "a refused request changed the model");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nchosen lengths\n");
    RUN_TEST(test_observed_is_a_vanishing_strength_to_the_bit);
    RUN_TEST(test_every_length_listed_is_the_default_model);
    RUN_TEST(test_a_list_is_smoothed_over_the_list_and_nothing_else);
    RUN_TEST(test_a_bad_request_is_refused_and_changes_nothing);
    return beam_test_finish();
}
