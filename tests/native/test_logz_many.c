/**
 * @file test_logz_many.c
 * @brief Lengths advanced together sum to the bits each sums to alone.
 *
 * `beam_compute_log_z_many` walks several lengths one layer at a time so
 * that they share the rows a layer reads: the forward half of a layer's
 * weights is built once for all of them, and the backward halves are kept in
 * a ring that consecutive lengths reuse. It exists to be faster and for no
 * other reason, so the property pinned here is that it is not different:
 * every length's partition function has the bits `beam_compute_log_z` gives
 * it on its own.
 *
 * That is checked across the things the sharing depends on, because each one
 * selects a different path through the driver:
 *
 *   - the ring's width: none at all, exactly the span, wider than it, and
 *     NARROWER than it -- where two lengths want two depths in one slot and
 *     the evicted one must rebuild its layer from the tables;
 *   - which lengths are asked for: consecutive, scattered, repeated, and
 *     ones shorter than the order, which never settle a residue mid-walk;
 *   - how many advance at once.
 *
 * Both models are small enough that the fourth layer is already densely
 * reached, which is where the shared halves are used; a sweep that stayed
 * thin throughout would pass this file without exercising them. The
 * mutations recorded in verification/baseline/RERECORDED.md are what show
 * it does not.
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

/** `lens` together, against each of them alone. */
static bool together_matches_alone(BeamModel *m, const uint32_t *lens,
                                   uint32_t n, uint32_t ring, uint32_t conc) {
    double *got = (double *)malloc((size_t)n * sizeof(double));
    if (!got) return false;
    for (uint32_t j = 0; j < n; ++j) got[j] = NAN;
    bool ok = beam_compute_log_z_many(m, lens, n, ring, conc, got) == BEAM_OK;
    for (uint32_t j = 0; j < n && ok; ++j) {
        double alone = NAN;
        ok = beam_compute_log_z(m, lens[j], &alone, NULL) == BEAM_OK
          && isfinite(alone)
          && memcmp(&alone, &got[j], sizeof alone) == 0;
    }
    free(got);
    return ok;
}

/** Every length the model has, longest first, as finalize hands them over. */
static uint32_t all_lengths(const BeamModel *m, uint32_t *lens) {
    uint32_t n = 0;
    for (uint32_t L = m->max_len; L >= 1u; --L) lens[n++] = L;
    return n;
}

static void test_every_ring_width_gives_the_same_bits(void) {
    BeamModel *aa = build(BEAM_ALPHABET_AA, 3u, 12u, true, AA, N_AA);
    BeamModel *nt = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(aa != NULL && nt != NULL, "a model did not build");
    uint32_t lens[32];
    bool ok = true;
    BeamModel *models[2] = { aa, nt };
    for (uint32_t q = 0; q < 2u && ok; ++q) {
        BeamModel *m = models[q];
        const uint32_t n = all_lengths(m, lens);
        /* none, narrower than the span (evictions), the span, and wider */
        const uint32_t rings[5] = { 0u, 1u, 3u, n, n + 5u };
        for (uint32_t r = 0; r < 5u && ok; ++r)
            ok = together_matches_alone(m, lens, n, rings[r], 2u);
    }
    beam_model_destroy(aa); beam_model_destroy(nt);
    ASSERT_MSG(ok, "a ring width moved a partition function");
    PASS();
}

static void test_any_set_of_lengths_gives_the_same_bits(void) {
    BeamModel *m = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(m != NULL, "the model did not build");
    /* Scattered and unsorted, with a repeat, with lengths below the order
     * (which settle nothing until the sink), and one on its own. */
    const uint32_t scattered[7] = { 3u, 16u, 9u, 1u, 9u, 12u, 5u };
    const uint32_t ascending[6] = { 2u, 4u, 6u, 8u, 10u, 14u };
    const uint32_t single[1]    = { 13u };
    const bool ok = together_matches_alone(m, scattered, 7u, 4u, 3u)
                 && together_matches_alone(m, scattered, 7u, 16u, 3u)
                 && together_matches_alone(m, ascending, 6u, 6u, 2u)
                 && together_matches_alone(m, single, 1u, 1u, 1u);
    beam_model_destroy(m);
    ASSERT_MSG(ok, "a set of lengths summed differently together than alone");
    PASS();
}

static void test_the_number_advancing_at_once_changes_nothing(void) {
    BeamModel *m = build(BEAM_ALPHABET_AA, 3u, 12u, true, AA, N_AA);
    ASSERT_MSG(m != NULL, "the model did not build");
    uint32_t lens[32];
    const uint32_t n = all_lengths(m, lens);
    bool ok = true;
    /* One at a time, a few, and more than there are lengths. */
    const uint32_t concs[4] = { 1u, 2u, 5u, 64u };
    for (uint32_t c = 0; c < 4u && ok; ++c)
        ok = together_matches_alone(m, lens, n, n, concs[c]);
    beam_model_destroy(m);
    ASSERT_MSG(ok, "the concurrency moved a partition function");
    PASS();
}

/**
 * The halves are built from rows, and a row is read from the linear copy
 * when there is one and exponentiated on the spot when there is not. The
 * driver must not be able to tell.
 */
static void test_the_row_scratch_changes_nothing_together_either(void) {
    BeamModel *m = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(m != NULL, "the model did not build");
    uint32_t lens[32];
    const uint32_t n = all_lengths(m, lens);
    double bare[32], held[32];
    const bool ran = beam_compute_log_z_many(m, lens, n, n, 2u, bare) == BEAM_OK
        && beam_row_home_install(m) && beam_row_lin_install(m)
        && beam_compute_log_z_many(m, lens, n, n, 2u, held) == BEAM_OK;
    beam_row_scratch_drop(m);
    bool same = ran && memcmp(bare, held, (size_t)n * sizeof(double)) == 0;
    for (uint32_t j = 0; j < n && same; ++j)
        same = memcmp(&bare[j], &m->log_z[lens[j]], sizeof(double)) == 0;
    beam_model_destroy(m);
    ASSERT_MSG(ran, "the driver or the row scratch failed");
    ASSERT_MSG(same, "the row scratch moved a partition function");
    PASS();
}

/**
 * log Z(L) by the textbook recurrence, entirely in logs: a log-sum-exp over
 * the sources of every target, layer by layer. Slow and never underflows,
 * which makes it the reference for a model the linear form cannot carry.
 * `heaviest`, when given, is raised to the largest edge weight of any layer.
 */
static double log_z_in_logs(const BeamModel *m, uint32_t L,
                            double *heaviest) {
    const uint32_t A = m->n_alphabet, R = m->n_residues;
    const uint32_t S = m->n_states, SK = m->state_shift;
    double *w = (double *)malloc((size_t)S * R * sizeof(double));
    double *cur = (double *)malloc((size_t)S * sizeof(double));
    double *next = (double *)malloc((size_t)S * sizeof(double));
    double *tail = (double *)malloc((size_t)S * sizeof(double));
    double z = NAN;
    if (w && cur && next && tail) {
        for (uint32_t s = 0; s < S; ++s) cur[s] = -INFINITY;
        cur[S - 1] = 0.0;
        for (uint32_t i = 0; i < L; ++i) {
            double top_w = -INFINITY;
            beam_layer_weights(m, i, L, w, &top_w);
            if (heaviest && top_w > *heaviest) *heaviest = top_w;
            for (uint32_t s = 0; s < S; ++s) next[s] = -INFINITY;
            for (uint32_t rest = 0; rest < SK; ++rest)
                for (uint32_t x = 0; x < R; ++x) {
                    double top = -INFINITY, acc = 0.0;
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t s = a * SK + rest;
                        const double t = cur[s] + w[(size_t)s * R + x];
                        if (cur[s] != -INFINITY && t > top) top = t;
                    }
                    if (top == -INFINITY) continue;
                    for (uint32_t a = 0; a < A; ++a) {
                        const uint32_t s = a * SK + rest;
                        if (cur[s] == -INFINITY) continue;
                        acc += exp(cur[s] + w[(size_t)s * R + x] - top);
                    }
                    next[(size_t)rest * A + x] = top + log(acc);
                }
            double *t = cur; cur = next; next = t;
        }
        beam_tail_weights(m, L, tail);
        double top = -INFINITY, acc = 0.0;
        for (uint32_t s = 0; s < S; ++s)
            if (cur[s] != -INFINITY && cur[s] + tail[s] > top)
                top = cur[s] + tail[s];
        for (uint32_t s = 0; s < S; ++s)
            if (cur[s] != -INFINITY) acc += exp(cur[s] + tail[s] - top);
        z = top + log(acc);
    }
    free(w); free(cur); free(next); free(tail);
    return z;
}

/**
 * Tempered a thousandfold, every edge weight of this model is under -700
 * and its linear factor is zero: summed as products, every layer comes to
 * nothing and every length would read as having no path at all. Those
 * layers must be summed in logs instead, and give the partition function
 * the model has.
 *
 * At the model's own temperature the same reference holds the ordinary,
 * multiplied sum to a tolerance -- so the reference is checked where the
 * answer is not in doubt before it is trusted where it is.
 */
static void test_a_layer_too_small_to_multiply_is_summed_in_logs(void) {
    /* A prior a million observations strong, so that every row is close to
     * uniform and no edge is likely enough to stay representable once the
     * model is tempered: left to the evidence, three sequences fit a weak
     * prior and their own path keeps weights near zero. */
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = BEAM_ALPHABET_NT;
    cfg.order = 4u;
    cfg.max_length = 12u;
    cfg.sparse = true;
    cfg.alpha_auto = false;
    for (uint32_t k = 0; k <= cfg.order; ++k) cfg.alpha[k] = 1e6;
    BeamModel *m = beam_model_new(&cfg);
    if (m && (beam_model_observe(m, NT, NULL, N_NT) != BEAM_OK
              || beam_model_finalize(m) != BEAM_OK)) {
        beam_model_destroy(m);
        m = NULL;
    }
    ASSERT_MSG(m != NULL, "the model did not build");
    bool plain = true, hard = true, small = true;
    for (uint32_t L = 1; L < m->n_len_slots && plain; ++L) {
        const double ref = log_z_in_logs(m, L, NULL);
        plain = isfinite(ref) && fabs(m->log_z[L] - ref) <= 1e-9 * fabs(ref) + 1e-9;
    }
    const BeamError te = beam_model_temper(m, 1000.0);
    for (uint32_t L = 1; L < m->n_len_slots && te == BEAM_OK && hard; ++L) {
        double heaviest = -INFINITY;
        const double ref = log_z_in_logs(m, L, &heaviest);
        double alone = NAN;
        hard = isfinite(ref) && isfinite(m->log_z[L])
            && fabs(m->log_z[L] - ref) <= 1e-9 * fabs(ref)
            && beam_compute_log_z(m, L, &alone, NULL) == BEAM_OK
            && memcmp(&alone, &m->log_z[L], sizeof alone) == 0;
        /* Every edge of every layer under 1e-208, so no layer's multiplied
         * sum can have reached the floor: each must have gone to logs. */
        small = small && heaviest < -480.0;
    }
    beam_model_destroy(m);
    ASSERT_MSG(plain, "the multiplied sum disagrees with the sum in logs");
    ASSERT_MSG(te == BEAM_OK, "tempering failed");
    ASSERT_MSG(small, "the tempered model is not small enough to test this");
    ASSERT_MSG(hard, "a hard-tempered length lost its partition function");
    PASS();
}

/**
 * A sweep regroups its frontier by target and keeps the grouping for as long
 * as the frontier stands still. So it has to notice a frontier that moved,
 * and the hard case is one that moved WITHOUT changing size: a grouping of
 * as many states, but the wrong ones.
 *
 * No model with an ordinary prior shows that. Every cell is then positive,
 * the frontier spreads for `order` layers and is every reachable state from
 * there on. A prior of almost no strength does: a residue never seen where
 * it stands weighs nothing a double can hold, and the frontier is a handful
 * of states beside an observed path -- different ones each layer.
 *
 * The reference is the sum in logs over every state, which has no frontier
 * to keep. It is asked only about the lengths the corpus has. There an
 * observed sequence carries the sum, and what underflowed beside it is
 * nothing. At a length nobody observed EVERY path underflows somewhere, and
 * a sweep that rescales a linear mass is not the reference's equal; that is
 * a limit the sweep has always had on a model like this one, and not what
 * this test is about. Those lengths are still held to each other: together
 * against alone.
 *
 * That the frontier does move at equal size here, and that a grouping kept
 * through such a move fails this test, is recorded with the mutations in
 * verification/baseline/RERECORDED.md.
 */
static void test_a_frontier_that_moves_is_regrouped(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.alphabet = BEAM_ALPHABET_NT;
    cfg.order = 4u;
    cfg.max_length = 13u;
    cfg.sparse = true;
    cfg.alpha_auto = false;
    for (uint32_t k = 0; k <= cfg.order; ++k) cfg.alpha[k] = 1e-300;
    BeamModel *m = beam_model_new(&cfg);
    if (m && (beam_model_observe(m, NT, NULL, N_NT) != BEAM_OK
              || beam_model_finalize(m) != BEAM_OK)) {
        beam_model_destroy(m);
        m = NULL;
    }
    ASSERT_MSG(m != NULL, "the model did not build");
    bool right = true;
    for (uint32_t q = 0; q < N_NT && right; ++q) {
        const uint32_t L = (uint32_t)strlen(NT[q]);
        const double ref = log_z_in_logs(m, L, NULL);
        double alone = NAN;
        right = isfinite(ref)
             && beam_compute_log_z(m, L, &alone, NULL) == BEAM_OK
             && fabs(alone - ref) <= 1e-9
             && memcmp(&alone, &m->log_z[L], sizeof alone) == 0;
    }
    uint32_t lens[32];
    const uint32_t n = all_lengths(m, lens);
    const bool together = together_matches_alone(m, lens, n, n, 2u)
                       && together_matches_alone(m, lens, n, 0u, 2u);
    beam_model_destroy(m);
    ASSERT_MSG(right, "a sweep whose frontier moved summed the wrong states");
    ASSERT_MSG(together, "lengths together disagree with each alone");
    PASS();
}

static void test_a_dense_model_takes_the_same_driver(void) {
    BeamModel *m = build(BEAM_ALPHABET_AA, 2u, 8u, false, AA, N_AA);
    ASSERT_MSG(m != NULL, "the model did not build");
    uint32_t lens[32];
    const uint32_t n = all_lengths(m, lens);
    const bool ok = together_matches_alone(m, lens, n, n, 2u);
    beam_model_destroy(m);
    ASSERT_MSG(ok, "a dense model summed differently together than alone");
    PASS();
}

/**
 * A call that holds more than the budget is refused before it allocates, and
 * from the figure the allocation is made from.
 */
static void test_the_driver_refuses_what_it_cannot_hold(void) {
    const uint64_t original = beam_model_memory_budget();
    BeamModel *m = build(BEAM_ALPHABET_NT, 4u, 16u, true, NT, N_NT);
    ASSERT_MSG(m != NULL, "the model did not build");
    uint32_t lens[32];
    const uint32_t n = all_lengths(m, lens);
    double got[32];
    const uint64_t need = beam_logz_many_bytes(m->n_states, m->n_residues,
                                               m->state_shift, n, n, 2u);
    beam_model_set_memory_budget(need);
    const BeamError fits = beam_compute_log_z_many(m, lens, n, n, 2u, got);
    beam_model_set_memory_budget(need - 1u);
    beam_clear_error();
    const BeamError over = beam_compute_log_z_many(m, lens, n, n, 2u, got);
    const bool named = strstr(beam_error_message(), "memory budget") != NULL;
    beam_model_set_memory_budget(original);
    beam_clear_error();
    beam_model_destroy(m);
    ASSERT_MSG(fits == BEAM_OK, "a budget of exactly its size was refused");
    ASSERT_MSG(over == BEAM_ERR_BUDGET, "one byte short was not refused");
    ASSERT_MSG(named, "the refusal did not name the budget");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nmany lengths, advanced together\n");
    RUN_TEST(test_every_ring_width_gives_the_same_bits);
    RUN_TEST(test_any_set_of_lengths_gives_the_same_bits);
    RUN_TEST(test_the_number_advancing_at_once_changes_nothing);
    RUN_TEST(test_the_row_scratch_changes_nothing_together_either);
    RUN_TEST(test_a_layer_too_small_to_multiply_is_summed_in_logs);
    RUN_TEST(test_a_frontier_that_moves_is_regrouped);
    RUN_TEST(test_a_dense_model_takes_the_same_driver);
    RUN_TEST(test_the_driver_refuses_what_it_cannot_hold);
    return beam_test_finish();
}
