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
    RUN_TEST(test_a_dense_model_takes_the_same_driver);
    RUN_TEST(test_the_driver_refuses_what_it_cannot_hold);
    return beam_test_finish();
}
