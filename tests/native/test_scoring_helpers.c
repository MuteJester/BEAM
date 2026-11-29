/**
 * @file test_scoring_helpers.c
 * @brief Many models at once, and every substitution of one sequence.
 *
 * `beam_models_log_pseq_batch` scores every sequence under every model in
 * one loop, and `beam_model_log_pseq_substitutions` scores every
 * single-residue change of a sequence without scoring each string from its
 * first residue. Both exist to be faster, so what is pinned is that they are
 * not different: every value is the double `beam_model_log_pseq` returns for
 * that model and that string.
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
#define N_AA 5
static const char *AA[N_AA] = { "CASSLGQYF", "CASSLGNYF", "CASRLGQYF",
                                "CASSPGQYEQYF", "CASSF" };

static BeamModel *build(BeamAlphabet alphabet, uint32_t order, bool sparse,
                        const char **seqs, uint32_t n, uint32_t skip) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = 16u;
    cfg.sparse = sparse;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs + skip, NULL, n - skip) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static void test_many_models_are_each_model_alone(void) {
    BeamModel *ms[4] = {
        build(BEAM_ALPHABET_NT, 3, true, NT, N_NT, 0),
        build(BEAM_ALPHABET_NT, 2, false, NT, N_NT, 2),
        build(BEAM_ALPHABET_AA, 2, true, AA, N_AA, 0),
        build(BEAM_ALPHABET_NT, 3, true, NT, N_NT, 3),
    };
    ASSERT_MSG(ms[0] && ms[1] && ms[2] && ms[3], "model did not build");
    static const char *PROBE[7] = { "ACGTACGGTCA", "GGCATCA", "CASSLGQYF", "",
                                    "ACGX", "ACGTACGTACGTACGTACGT", "ACGTTTGACCAGT" };
    double got[4 * 7], want[4 * 7];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 7; ++j)
            want[i * 7 + j] = beam_model_log_pseq(ms[i], PROBE[j]);
    int ok = 1;
    static const int TEAMS[] = { 0, 1, 3 };
    for (int t = 0; t < 3 && ok; ++t) {
        beam_model_set_threads(TEAMS[t]);
        memset(got, 0, sizeof got);
        ok = beam_models_log_pseq_batch((const BeamModel *const *)ms, 4u, PROBE,
                                        7u, got) == BEAM_OK
          && memcmp(got, want, sizeof got) == 0;
    }
    beam_model_set_threads(0);
    const BeamError none = beam_models_log_pseq_batch(
        (const BeamModel *const *)ms, 0u, PROBE, 7u, got);
    /* A model that is not finalized is refused, not scored as -inf. */
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    BeamModel *raw = beam_model_new(&cfg);
    const BeamModel *pair[2] = { ms[0], raw };
    const BeamError unbuilt = beam_models_log_pseq_batch(pair, 2u, PROBE, 7u, got);
    beam_model_destroy(raw);
    for (int i = 0; i < 4; ++i) beam_model_destroy(ms[i]);
    ASSERT_MSG(ok, "a score under many models is not the score under one");
    ASSERT_MSG(none == BEAM_OK, "no models at all was refused");
    ASSERT_MSG(unbuilt == BEAM_ERR_NOT_BUILT, "an unfinalized model was scored");
    PASS();
}

/** Every substitution of `seq` under `m`, against the strings scored. */
static uint32_t wrong_substitutions(const BeamModel *m, const char *seq) {
    const uint32_t R = m->n_residues;
    const size_t len = strlen(seq);
    double *got = (double *)malloc(len * R * sizeof(double));
    uint32_t n = 0, wrong = 0;
    if (beam_model_log_pseq_substitutions(m, seq, got, &n) != BEAM_OK || n != len) {
        free(got);
        return 1u;
    }
    char s[64];
    for (size_t i = 0; i < len; ++i) {
        for (uint32_t a = 0; a < R; ++a) {
            memcpy(s, seq, len + 1u);
            s[i] = m->alpha->idx_to_char[a];
            const double want = beam_model_log_pseq(m, s);
            if (memcmp(&got[i * R + a], &want, sizeof want) != 0) wrong++;
        }
    }
    free(got);
    return wrong;
}

static void test_every_substitution_is_the_string_scored(void) {
    BeamModel *ms[4] = {
        build(BEAM_ALPHABET_NT, 3, true, NT, N_NT, 0),
        build(BEAM_ALPHABET_NT, 2, false, NT, N_NT, 0),
        build(BEAM_ALPHABET_AA, 2, true, AA, N_AA, 0),
        build(BEAM_ALPHABET_NT, 5, true, NT, N_NT, 0),
    };
    ASSERT_MSG(ms[0] && ms[1] && ms[2] && ms[3], "model did not build");
    /* Lengths below, at and above the order, so the window is cut at both
     * ends, at one, and at neither. */
    static const char *NTS[5] = { "A", "ACG", "ACGTACGGTCA", "GGCATCG", "ACGTTTGACCAGTAC" };
    static const char *AAS[3] = { "C", "CASSLGQYF", "CASSPGQYEQYF" };
    uint32_t wrong = 0;
    static const int TEAMS[] = { 0, 1, 3 };
    for (int t = 0; t < 3; ++t) {
        beam_model_set_threads(TEAMS[t]);
        for (int k = 0; k < 5; ++k) {
            wrong += wrong_substitutions(ms[0], NTS[k]);
            wrong += wrong_substitutions(ms[1], NTS[k]);
            wrong += wrong_substitutions(ms[3], NTS[k]);
        }
        for (int k = 0; k < 3; ++k) wrong += wrong_substitutions(ms[2], AAS[k]);
    }
    beam_model_set_threads(0);
    double out[64 * 21];
    uint32_t n = 0;
    const BeamError empty = beam_model_log_pseq_substitutions(ms[0], "", out, &n);
    const BeamError alien = beam_model_log_pseq_substitutions(ms[0], "ACGX", out, &n);
    const BeamError longer = beam_model_log_pseq_substitutions(
        ms[0], "ACGTACGTACGTACGTACGT", out, &n);
    for (int i = 0; i < 4; ++i) beam_model_destroy(ms[i]);
    ASSERT_MSG(wrong == 0u, "a substitution is not the changed string's score");
    ASSERT_MSG(empty == BEAM_ERR_INVALID_SEQUENCE && alien == BEAM_ERR_INVALID_SEQUENCE
               && longer == BEAM_ERR_INVALID_SEQUENCE,
               "a sequence the model cannot read was not refused");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nscoring helpers\n");
    RUN_TEST(test_many_models_are_each_model_alone);
    RUN_TEST(test_every_substitution_is_the_string_scored);
    return beam_test_finish();
}
