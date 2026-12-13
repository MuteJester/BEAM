/**
 * @file test_fast_fit.c
 * @brief The fast search for the prior's strengths, and the standard one it
 *        must leave alone.
 *
 * A model's strengths are found by maximising the evidence, about ninety
 * evaluations of it per level. A caller that fits thousands of small models
 * -- clonal families, grown a sequence at a time -- pays for those
 * evaluations and little else, and can choose, model by model, a search that
 * reaches the same optimum with about a third of them (`BEAM_FIT_FAST`).
 *
 * It does not reach the same double, which is why it is a choice and why the
 * first thing pinned here is the other side of it:
 *
 *   - a model nobody asked this of is fitted by the standard search, and is
 *     the bytes it always was, whatever else was fitted in the process;
 *   - a fast fit is the standard one to the fourth digit of a strength and
 *     the fourth decimal of a score, and costs at most two fifths of its
 *     evaluations;
 *   - a fast fit is a function of the model's counts and of nothing else:
 *     not the way the model was grown, not the team;
 *   - where its coarse grid shows more than one peak it is the standard
 *     search, to the bit;
 *   - the choice is the model's and not its file's.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"
#include "beam/rng.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/model_build.h"

#include "test_utils.h"

/* ── Clonal families, as a clone-assignment method builds them ── */

#define FAMILY_LEN 36u
#define FAMILY_MOST 40u
static char g_text[FAMILY_MOST][FAMILY_LEN + 1u];
static const char *g_seqs[FAMILY_MOST];
static double g_whole[FAMILY_MOST], g_fractional[FAMILY_MOST];

/* One sequence and copies of it with a few substitutions each. */
static void make_family(uint64_t seed) {
    static const char NTS[] = "ACGT";
    BeamRng rng;
    beam_rng_seed(&rng, seed);
    for (uint32_t j = 0; j < FAMILY_LEN; ++j)
        g_text[0][j] = NTS[beam_rng_next(&rng) % 4u];
    for (uint32_t i = 0; i < FAMILY_MOST; ++i) {
        if (i) memcpy(g_text[i], g_text[0], FAMILY_LEN);
        for (int s = 0; i && s < 3; ++s)
            g_text[i][beam_rng_next(&rng) % FAMILY_LEN] = NTS[beam_rng_next(&rng) % 4u];
        g_text[i][FAMILY_LEN] = '\0';
        g_seqs[i] = g_text[i];
        g_whole[i] = 10.0;
        const uint32_t r = (uint32_t)(beam_rng_next(&rng) % 8u);
        g_fractional[i] = r < 4u ? 10.0 : r < 6u ? 2.5 : r == 6u ? 0.3 : 131.0;
    }
}

/* An empty model of the family's shape, fitted the way asked. */
static BeamModel *empty(BeamFit fit) {
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 3;
    cfg.max_length = (uint8_t)FAMILY_LEN;
    BeamModel *m = beam_model_new(&cfg);
    if (m && beam_model_set_fit(m, fit) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* The first `n` sequences of the family in one step. */
static BeamModel *family(uint32_t n, const double *w, BeamFit fit) {
    BeamModel *m = empty(fit);
    if (!m) return NULL;
    if (beam_model_observe(m, g_seqs, w, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* Whether two finalized models are the same bytes: the strengths, the length
 * prior, the partition functions and every row of both tables. */
static bool same_bytes(const BeamModel *a, const BeamModel *b) {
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

static const uint32_t SIZES[] = { 1u, 2u, 3u, 5u, 12u, 24u, 40u };
#define N_SIZES (sizeof SIZES / sizeof SIZES[0])

/* ── The tests ───────────────────────────────────────────────── */

/**
 * A model is fitted by the standard search unless it was asked otherwise.
 *
 * The fast search is counted every time it fits a level, so "it did not run"
 * is a number: zero, over models built, grown and re-fitted the ordinary way.
 * And the choice has two values; anything else is refused and changes
 * nothing.
 */
static void test_a_model_is_standard_unless_asked(void) {
    make_family(20261212u);
    beam_finalize_fit_terms_reset();
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 3;
    cfg.max_length = (uint8_t)FAMILY_LEN;
    BeamModel *m = beam_model_new(&cfg);
    ASSERT_MSG(m != NULL, "model");
    const BeamFit born = beam_model_fit(m);
    bool ok = beam_model_observe(m, g_seqs, g_whole, 12u) == BEAM_OK
           && beam_model_finalize(m) == BEAM_OK;
    ok = beam_model_observe(m, g_seqs + 12, g_whole, 12u) == BEAM_OK
      && beam_model_finalize(m) == BEAM_OK && ok;
    ok = beam_model_set_prior(m, NULL, cfg.order + 1u, NAN) == BEAM_OK && ok;
    const unsigned long long fast = beam_finalize_fast_searches();
    const unsigned long long evaluations = beam_finalize_fit_evaluations();

    const BeamError e_bad = beam_model_set_fit(m, (BeamFit)7);
    const BeamFit after_bad = beam_model_fit(m);
    const BeamError e_null = beam_model_set_fit(NULL, BEAM_FIT_FAST);
    beam_model_destroy(m);

    ASSERT_MSG(ok, "a build or a re-fit failed");
    ASSERT_MSG(born == BEAM_FIT_STANDARD, "a new model was not standard");
    ASSERT_MSG(evaluations > 0, "the fit was not counted, so a zero below "
                                "would prove nothing");
    ASSERT_MSG(fast == 0, "the fast search ran on a model nobody asked it of");
    ASSERT_MSG(e_bad == BEAM_ERR_PARAM_OUT_OF_RANGE && after_bad == BEAM_FIT_STANDARD,
               "a fit that is neither was taken, or changed the model");
    ASSERT_MSG(e_null == BEAM_ERR_NULL_ARG && beam_model_fit(NULL) == BEAM_FIT_STANDARD,
               "a missing model was not refused");
    PASS();
}

/**
 * A standard model is the bytes it always was, whatever was fitted around it.
 *
 * Built before any fast fit, between fast fits and after them, and after its
 * own search was set to fast and back: the same bytes every time. Nothing of
 * the fast search is kept between fits that the standard one could read.
 */
static void test_a_standard_model_is_not_moved_by_fast_ones(void) {
    make_family(20261213u);
    BeamModel *first = family(24u, g_whole, BEAM_FIT_STANDARD);
    BeamModel *f1 = family(24u, g_whole, BEAM_FIT_FAST);
    BeamModel *between = family(24u, g_whole, BEAM_FIT_STANDARD);
    BeamModel *f2 = family(40u, g_fractional, BEAM_FIT_FAST);
    BeamModel *after = family(24u, g_whole, BEAM_FIT_STANDARD);
    ASSERT_MSG(first && f1 && between && f2 && after, "build");

    /* A model switched to fast and back is fitted by the standard search. */
    BeamModel *back = family(24u, g_whole, BEAM_FIT_FAST);
    ASSERT_MSG(back != NULL, "build");
    const bool refit = beam_model_set_fit(back, BEAM_FIT_STANDARD) == BEAM_OK
                    && beam_model_set_prior(back, NULL, 4u, NAN) == BEAM_OK;

    const bool same = same_bytes(first, between) && same_bytes(first, after)
                   && same_bytes(first, back);
    const bool fast_differs = !same_bytes(first, f1);
    beam_model_destroy(first); beam_model_destroy(f1);
    beam_model_destroy(between); beam_model_destroy(f2);
    beam_model_destroy(after); beam_model_destroy(back);
    ASSERT_MSG(refit, "the re-fit failed");
    ASSERT_MSG(fast_differs, "the fast fit gave the standard one's bytes, so "
                             "it is not a different search and this proves "
                             "nothing");
    ASSERT_MSG(same, "a standard model changed with the fast fits around it");
    PASS();
}

/**
 * A fast fit is the standard one to the fourth digit of a strength, and to
 * the fourth decimal of a score.
 *
 * Both maximise the same quantity to the same tolerance; they differ in the
 * points they evaluate on the way. How far apart they stop is set by the
 * evidence and not by either search: near its maximum it is nearly flat --
 * measured on these families, moving a strength by 1e-4 in the log lowers
 * the objective by 1e-9 to 5e-7 nats, out of a value in the thousands -- so
 * the last comparisons either search makes are between numbers that differ
 * by less than their own rounding, and where each stops within that flat
 * stretch is its own accident. A strength there is not defined to better
 * than about 1e-4, by any search; and a model is as insensitive to it as the
 * evidence is, which is why the scores agree far more closely.
 *
 * Held over families of one sequence to forty, whole weights and fractional:
 * every strength within 3e-4 in the log (1.0e-4 is the worst seen), and
 * every partition function and score within 1e-3 nats (2e-5 is the worst
 * seen here; 8e-5 on sixty families of a real repertoire).
 */
static void test_a_fast_fit_is_the_standard_one_to_the_fourth_digit(void) {
    make_family(20261214u);
    double worst_strength = 0.0, worst_score = 0.0;
    uint32_t failed = 0, compared = 0;
    beam_finalize_fit_terms_reset();
    for (uint32_t s = 0; s < N_SIZES; ++s)
        for (int frac = 0; frac < 2; ++frac) {
            const double *w = frac ? g_fractional : g_whole;
            BeamModel *a = family(SIZES[s], w, BEAM_FIT_STANDARD);
            BeamModel *b = family(SIZES[s], w, BEAM_FIT_FAST);
            if (!a || !b) { failed++; continue; }
            for (uint32_t k = 0; k <= a->order; ++k) {
                const double d = fabs(log(a->cfg.alpha[k]) - log(b->cfg.alpha[k]));
                if (!(d <= worst_strength)) worst_strength = d;
            }
            for (uint32_t i = 0; i < FAMILY_MOST; ++i) {
                const double d = fabs(beam_model_log_pseq(a, g_seqs[i])
                                      - beam_model_log_pseq(b, g_seqs[i]));
                if (!(d <= worst_score)) worst_score = d;
            }
            const double dz = fabs(a->log_z[FAMILY_LEN] - b->log_z[FAMILY_LEN]);
            if (!(dz <= worst_score)) worst_score = dz;
            compared++;
            beam_model_destroy(a);
            beam_model_destroy(b);
        }
    const unsigned long long fast = beam_finalize_fast_searches();
    const unsigned long long fell = beam_finalize_fast_fallbacks();
    printf("    %u families: strengths within %.2e in the log, scores within "
           "%.2e nats\n", compared, worst_strength, worst_score);
    ASSERT_MSG(failed == 0 && compared == 2u * N_SIZES, "a build failed");
    ASSERT_MSG(fast >= 4ull * compared && fell == 0,
               "the fast search did not fit these levels itself, so the "
               "comparison is of the standard search with itself");
    ASSERT_MSG(worst_strength <= 3e-4, "a fast strength is further than 3e-4 "
                                       "in the log from the standard one");
    ASSERT_MSG(worst_score <= 1e-3, "a fast fit's score is further than 1e-3 "
                                    "nats from the standard fit's");
    PASS();
}

/**
 * And it evaluates the evidence at most two fifths as often.
 *
 * The whole of what it is for. Counted, not timed.
 */
static void test_a_fast_fit_evaluates_the_evidence_far_less(void) {
    make_family(20261215u);
    unsigned long long evaluations[2] = { 0, 0 };
    for (int fast = 0; fast < 2; ++fast) {
        beam_finalize_fit_terms_reset();
        for (uint32_t s = 0; s < N_SIZES; ++s) {
            BeamModel *m = family(SIZES[s], g_whole,
                                  fast ? BEAM_FIT_FAST : BEAM_FIT_STANDARD);
            ASSERT_MSG(m != NULL, "build");
            beam_model_destroy(m);
        }
        evaluations[fast] = beam_finalize_fit_evaluations();
    }
    printf("    %llu evaluations standard, %llu fast\n", evaluations[0],
           evaluations[1]);
    ASSERT_MSG(evaluations[0] > 0, "the standard fit was not counted");
    ASSERT_MSG(evaluations[1] * 5u <= evaluations[0] * 2u,
               "the fast fit evaluated the evidence more than two fifths as "
               "often as the standard one");
    PASS();
}

/**
 * A fast fit is a function of the model's counts and of nothing else.
 *
 * It starts from the same grid every time and keeps nothing of the fit
 * before, so the family built in one step, the family grown in three with a
 * fit after each, and the family fitted by another team are the same bytes.
 * A search that began where the last one ended would be cheaper still and
 * would not have this, which is why this one does not.
 */
static void test_a_fast_fit_is_a_function_of_the_counts(void) {
    make_family(20261216u);
    BeamModel *whole = family(40u, g_fractional, BEAM_FIT_FAST);
    BeamModel *grown = empty(BEAM_FIT_FAST);
    ASSERT_MSG(whole && grown, "build");
    static const uint32_t CUTS[4] = { 0u, 1u, 13u, 40u };
    bool ok = true;
    for (int step = 0; step < 3; ++step)
        ok = beam_model_observe(grown, g_seqs + CUTS[step],
                                g_fractional + CUTS[step],
                                CUTS[step + 1] - CUTS[step]) == BEAM_OK
          && beam_model_finalize(grown) == BEAM_OK && ok;

    beam_model_set_threads(1);
    BeamModel *one = family(40u, g_fractional, BEAM_FIT_FAST);
    beam_model_set_threads(5);
    BeamModel *five = family(40u, g_fractional, BEAM_FIT_FAST);
    beam_model_set_threads(0);
    ASSERT_MSG(one && five, "build");

    const bool same_grown = same_bytes(whole, grown);
    const bool same_team = same_bytes(one, five) && same_bytes(whole, one);
    beam_model_destroy(whole); beam_model_destroy(grown);
    beam_model_destroy(one); beam_model_destroy(five);
    ASSERT_MSG(ok, "a step of the growth failed");
    ASSERT_MSG(same_grown, "a family grown in steps is not the family built "
                           "in one");
    ASSERT_MSG(same_team, "a fast fit changed with the thread count");
    PASS();
}

/**
 * Where the coarse grid shows more than one peak, the fit is the standard
 * search, to the bit.
 *
 * The coarse grid is a decade apart, and the best of its cells is only the
 * place to look if the values rise once and fall once. The peaks are counted;
 * anything but exactly one hands the level to the standard search. No small
 * corpus has such a grid -- the standard grid exists for the top level of a
 * donor-scale model -- so the count is tested on values written out, and the
 * hand-over by a switch that makes every level take it.
 */
static void test_more_than_one_peak_is_the_standard_search(void) {
    static const double ONE[6]     = { -9.0, -4.0, -1.0, -2.0, -6.0, -8.0 };
    static const double TWO[6]     = { -9.0, -4.0, -6.0, -2.0, -6.0, -8.0 };
    static const double FIRST[4]   = { -1.0, -2.0, -3.0, -4.0 };
    static const double LAST[4]    = { -4.0, -3.0, -2.0, -1.0 };
    static const double ENDS[4]    = { -1.0, -3.0, -3.5, -2.0 };
    static const double PLATEAU[5] = { -4.0, -1.0, -1.0, -3.0, -5.0 };
    ASSERT_MSG(beam_fit_peaks(ONE, 6u) == 1u, "one interior peak");
    ASSERT_MSG(beam_fit_peaks(TWO, 6u) == 2u, "two interior peaks");
    ASSERT_MSG(beam_fit_peaks(FIRST, 4u) == 1u, "a peak at the first value");
    ASSERT_MSG(beam_fit_peaks(LAST, 4u) == 1u, "a peak at the last value");
    ASSERT_MSG(beam_fit_peaks(ENDS, 4u) == 2u, "a peak at each end");
    ASSERT_MSG(beam_fit_peaks(PLATEAU, 5u) == 0u,
               "two equal values at the top are no single peak, and must not "
               "be counted as one");

    make_family(20261217u);
    BeamModel *standard = family(24u, g_fractional, BEAM_FIT_STANDARD);
    beam_finalize_fit_terms_reset();
    beam_finalize_fast_always_falls_back(true);
    BeamModel *handed = family(24u, g_fractional, BEAM_FIT_FAST);
    beam_finalize_fast_always_falls_back(false);
    const unsigned long long fell = beam_finalize_fast_fallbacks();
    ASSERT_MSG(standard && handed, "build");
    const bool same = same_bytes(standard, handed);
    beam_model_destroy(standard);
    beam_model_destroy(handed);
    ASSERT_MSG(fell >= 4u, "no level was handed to the standard search, so "
                           "the hand-over was not exercised");
    ASSERT_MSG(same, "a level handed to the standard search is not the "
                     "standard search's answer to the bit");
    PASS();
}

/**
 * The choice is the model's and not its file's.
 *
 * A file holds counts, a configuration and the strengths that fit them, and
 * nothing about how those strengths were found. A fast-fitted model loads
 * with the strengths it was saved with -- the same bytes -- and as a
 * standard model, which is what it is to whoever opens the file.
 */
static void test_the_choice_is_not_in_a_file(void) {
    make_family(20261218u);
    BeamModel *m = family(24u, g_whole, BEAM_FIT_FAST);
    ASSERT_MSG(m != NULL, "build");
    const char *path = "/tmp/beam_fast_fit_rt.beam";
    const BeamError e_save = beam_model_save(m, path);
    BeamModel *back = e_save == BEAM_OK ? beam_model_load(path) : NULL;
    remove(path);
    ASSERT_MSG(e_save == BEAM_OK && back != NULL, "save and load");
    const bool same = same_bytes(m, back);
    const BeamFit fit = beam_model_fit(back);
    beam_model_destroy(m);
    beam_model_destroy(back);
    ASSERT_MSG(same, "a fast-fitted model did not load as the model saved");
    ASSERT_MSG(fit == BEAM_FIT_STANDARD, "a loaded model was not standard");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("the fast search for the strengths\n");
    RUN_TEST(test_a_model_is_standard_unless_asked);
    RUN_TEST(test_a_standard_model_is_not_moved_by_fast_ones);
    RUN_TEST(test_a_fast_fit_is_the_standard_one_to_the_fourth_digit);
    RUN_TEST(test_a_fast_fit_evaluates_the_evidence_far_less);
    RUN_TEST(test_a_fast_fit_is_a_function_of_the_counts);
    RUN_TEST(test_more_than_one_peak_is_the_standard_search);
    RUN_TEST(test_the_choice_is_not_in_a_file);
    return beam_test_finish();
}
