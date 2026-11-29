/**
 * @file test_low_orders.c
 * @brief Nucleotide order 1, the pinned top level, coarsening, and the two
 *        calls that expose what a finalize already computes.
 *
 *   - order 1 is accepted for nucleotides and refused for amino acids, and
 *     a top strength of +inf is accepted at order 1 only;
 *   - a pinned order-1 model reads no context: every context of a depth has
 *     the row one level down, and the probabilities of a length total 1;
 *   - `beam_model_coarsen` is the model built at the lower order from the
 *     same sequences, to the bit, and refuses an order it cannot reach;
 *   - `beam_model_explain_batch` is `beam_model_explain` row by row;
 *   - `beam_model_log_evidence` at the model's own strengths is the same at
 *     those strengths passed in, and skips a pinned level.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_NT 9
static const char *NT[N_NT] = { "ACGTAC", "ACGTTC", "GGCATC", "ACGTAC", "GGCAT",
                                "ACGTT", "ACGAAC", "TTGCA", "ACGTAG" };
static const double AB[N_NT] = { 1, 2, 1, 4, 1, 3, 1, 2, 1 };
#define N_AA 4
static const char *AA[N_AA] = { "CASSLG", "CASSLA", "CASRLG", "CASSF" };

static BeamModel *build(BeamAlphabet alphabet, uint32_t order, bool sparse,
                        bool pinned, bool given) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = 7u;
    cfg.sparse = sparse;
    if (given) {
        cfg.alpha_auto = false;
        for (uint32_t k = 0; k <= order; ++k) cfg.alpha[k] = 1.0 + (double)k;
    }
    if (pinned) cfg.alpha[order] = INFINITY;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    const bool nt = alphabet == BEAM_ALPHABET_NT;
    if (beam_model_observe(m, nt ? NT : AA, nt ? AB : NULL, nt ? N_NT : N_AA) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static void test_the_orders_each_alphabet_accepts(void) {
    BeamModel *nt1 = build(BEAM_ALPHABET_NT, 1, true, false, false);
    BeamModel *nt0 = build(BEAM_ALPHABET_NT, 1, true, true, true);
    BeamModel *nt0_auto = build(BEAM_ALPHABET_NT, 1, false, true, false);
    BeamModel *aa1 = build(BEAM_ALPHABET_AA, 1, true, false, false);
    BeamModel *nt2_inf = build(BEAM_ALPHABET_NT, 2, true, true, true);
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 0; cfg.max_length = 7u;
    BeamModel *nt_zero = beam_model_new(&cfg);
    const bool ok = nt1 && nt0 && nt0_auto && !aa1 && !nt2_inf && !nt_zero;
    const uint32_t e1 = nt1 ? beam_model_effective_order(nt1) : 99u;
    const uint32_t e0 = nt0 ? beam_model_effective_order(nt0) : 99u;
    const uint32_t ea = nt0_auto ? beam_model_effective_order(nt0_auto) : 99u;
    beam_model_destroy(nt1); beam_model_destroy(nt0); beam_model_destroy(nt0_auto);
    beam_model_destroy(aa1); beam_model_destroy(nt2_inf); beam_model_destroy(nt_zero);
    ASSERT_MSG(ok, "an order was accepted or refused against the rule");
    ASSERT_MSG(e1 == 1u && e0 == 0u && ea == 0u,
               "the effective order is not the order less a pinned level");
    PASS();
}

static void test_a_pinned_model_reads_no_context(void) {
    for (int sparse = 0; sparse < 2; ++sparse) {
        BeamModel *m = build(BEAM_ALPHABET_NT, 1, sparse != 0, true, true);
        ASSERT_MSG(m, "model did not build");
        const uint32_t R = m->n_residues, A = m->n_alphabet;
        uint32_t differ = 0;
        for (uint32_t dir = 0; dir < BEAM_DIRS; ++dir)
            for (uint32_t depth = 1; depth < 5u; ++depth)
                for (uint32_t c = 1; c < A - 1u; ++c)
                    for (uint32_t x = 0; x < R; ++x)
                        if (beam_mix(m, (BeamDir)dir, depth, c, x)
                            != beam_mix(m, (BeamDir)dir, depth, 0u, x)) differ++;
        /* Every string of length 5, summed: the conditional law totals 1. */
        double total = 0.0;
        char s[8];
        for (uint32_t code = 0; code < 3125u; ++code) {
            uint32_t v = code;
            for (uint32_t i = 0; i < 5u; ++i) { s[i] = m->alpha->idx_to_char[v % R]; v /= R; }
            s[5] = '\0';
            total += exp(beam_model_log_pseq(m, s));
        }
        const double want = exp(m->log_pi[5]);
        beam_model_destroy(m);
        ASSERT_MSG(differ == 0u, "a pinned row depends on its context");
        ASSERT_MSG(fabs(total - want) < 1e-12 * want,
                   "the pinned model's probabilities do not total its prior");
    }
    PASS();
}

static uint32_t differing_scores(const BeamModel *a, const BeamModel *b) {
    static const char *PROBE[6] = { "ACGTAC", "GGCAT", "TTTTT", "ACNTAC", "A", "ACGTACG" };
    uint32_t n = 0;
    for (int i = 0; i < 6; ++i) {
        const double x = beam_model_log_pseq(a, PROBE[i]);
        const double y = beam_model_log_pseq(b, PROBE[i]);
        if (memcmp(&x, &y, sizeof x) != 0) n++;
    }
    return n;
}

static void test_coarsening_is_the_lower_order_built_directly(void) {
    uint32_t wrong = 0, made = 0;
    for (int sparse = 0; sparse < 2; ++sparse) {
        for (int given = 0; given < 2; ++given) {
            BeamModel *top = build(BEAM_ALPHABET_NT, 3, sparse != 0, false, given != 0);
            ASSERT_MSG(top, "model did not build");
            for (uint32_t order = 0; order <= 3u; ++order) {
                BeamModel *want = build(BEAM_ALPHABET_NT, order ? order : 1u,
                                        sparse != 0, order == 0u, given != 0);
                BeamModel *got = NULL;
                if (!want || beam_model_coarsen(top, order, &got) != BEAM_OK
                    || differing_scores(got, want) != 0u
                    || beam_model_effective_order(got) != order
                    || got->n_observed != want->n_observed
                    || got->total_weight != want->total_weight)
                    wrong++;
                made++;
                beam_model_destroy(got); beam_model_destroy(want);
            }
            BeamModel *none = NULL;
            if (beam_model_coarsen(top, 4u, &none) == BEAM_OK || none) wrong++;
            beam_model_destroy(top);
        }
    }
    BeamModel *aa = build(BEAM_ALPHABET_AA, 3, true, false, false);
    BeamModel *lo = NULL, *bad = NULL;
    const BeamError down = beam_model_coarsen(aa, 2u, &lo);
    const BeamError below = beam_model_coarsen(aa, 1u, &bad);
    beam_model_destroy(aa); beam_model_destroy(lo);
    ASSERT_MSG(made == 16u && wrong == 0u,
               "a coarsened model is not the model built at that order");
    ASSERT_MSG(down == BEAM_OK && below != BEAM_OK && !bad,
               "amino acids coarsen to order 2 and no lower");
    PASS();
}

static void test_the_batch_explain_is_explain_row_by_row(void) {
    BeamModel *m = build(BEAM_ALPHABET_NT, 2, true, false, false);
    ASSERT_MSG(m, "model did not build");
    static const char *SEQ[4] = { "ACGTAC", "GGC", "ACNTACG", "T" };
    double f[4 * 7], b[4 * 7];
    uint32_t len[4];
    uint32_t wrong = 0;
    static const int TEAMS[] = { 0, 1, 3 };
    for (int t = 0; t < 3; ++t) {
        beam_model_set_threads(TEAMS[t]);
        if (beam_model_explain_batch(m, SEQ, 4u, 7u, f, b, len) != BEAM_OK) wrong++;
        for (int i = 0; i < 4; ++i) {
            double wf[8], wb[8];
            uint32_t n = 0;
            if (beam_model_explain(m, SEQ[i], wf, wb, &n) != BEAM_OK || n != len[i]) wrong++;
            if (memcmp(f + i * 7, wf, n * sizeof(double)) != 0
                || memcmp(b + i * 7, wb, n * sizeof(double)) != 0) wrong++;
            for (uint32_t p = n; p < 7u; ++p)
                if (!isnan(f[i * 7 + p]) || !isnan(b[i * 7 + p])) wrong++;
        }
    }
    beam_model_set_threads(0);
    static const char *BAD[2] = { "ACGT", "ACGX" };
    const BeamError alien = beam_model_explain_batch(m, BAD, 2u, 7u, f, b, len);
    const BeamError narrow = beam_model_explain_batch(m, SEQ, 4u, 5u, f, b, len);
    const BeamError empty = beam_model_explain_batch(m, SEQ, 0u, 7u, f, b, len);
    beam_model_destroy(m);
    ASSERT_MSG(wrong == 0u, "a row of the batch is not the single call");
    ASSERT_MSG(alien == BEAM_ERR_INVALID_SEQUENCE && narrow == BEAM_ERR_INVALID_SEQUENCE
               && empty == BEAM_OK, "a sequence that cannot be held was not refused");
    PASS();
}

static void test_the_evidence_at_the_models_own_strengths(void) {
    BeamModel *m = build(BEAM_ALPHABET_NT, 2, true, false, false);
    BeamModel *z = build(BEAM_ALPHABET_NT, 1, true, true, false);
    ASSERT_MSG(m && z, "model did not build");
    double own[BEAM_MAX_ORDER + 1], given[BEAM_MAX_ORDER + 1], lo[BEAM_MAX_ORDER + 1];
    double own_len = 0.0, given_len = 0.0, lo_len = 0.0, bad_len = 0.0;
    const BeamError e1 = beam_model_log_evidence(m, NULL, NULL, own, &own_len);
    const BeamError e2 = beam_model_log_evidence(m, m->cfg.alpha, &m->cfg.alpha_length,
                                                 given, &given_len);
    const BeamError e3 = beam_model_log_evidence(z, NULL, NULL, lo, &lo_len);
    const double zero[3] = { 1.0, 0.0, 1.0 };
    const BeamError e4 = beam_model_log_evidence(m, zero, NULL, given + 3, &bad_len);
    const bool same = memcmp(own, given, 3 * sizeof(double)) == 0 && own_len == given_len;
    const bool finite = isfinite(own[0]) && isfinite(own[1]) && isfinite(own[2])
                     && own[0] < 0.0 && isfinite(own_len);
    const bool pinned = isfinite(lo[0]) && lo[0] < 0.0 && lo[1] == 0.0;
    beam_model_destroy(m); beam_model_destroy(z);
    ASSERT_MSG(e1 == BEAM_OK && e2 == BEAM_OK && e3 == BEAM_OK, "the evidence failed");
    ASSERT_MSG(same && finite, "the model's own strengths give another evidence passed in");
    ASSERT_MSG(pinned, "a pinned level contributed to the evidence");
    ASSERT_MSG(e4 != BEAM_OK, "a strength of zero was accepted");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nlow orders, coarsening, batch explain, evidence\n");
    RUN_TEST(test_the_orders_each_alphabet_accepts);
    RUN_TEST(test_a_pinned_model_reads_no_context);
    RUN_TEST(test_coarsening_is_the_lower_order_built_directly);
    RUN_TEST(test_the_batch_explain_is_explain_row_by_row);
    RUN_TEST(test_the_evidence_at_the_models_own_strengths);
    return beam_test_finish();
}
