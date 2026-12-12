/**
 * @file test_extrema_memo.c
 * @brief A model remembers the extremes of its surprisal once it has swept
 *        for them.
 *
 * Two numbers size every grid the library lays over a model's surprisal: the
 * largest value the spectrum's accumulator reaches (`accumulator_max`) and
 * the least and greatest surprisal the model can assign (`surprisal_range`).
 * Each is a max-plus sweep of every length, and each was swept again by
 * every call that needed it -- every spectrum, histogram, calibration and
 * cross-model tail spaced automatically, on the same model, for the same
 * number. On an amino-acid model of order 4 that sweep is seven seconds of a
 * nine-second tail.
 *
 * They are kept on the model now, with the frontiers, the rows' homes and
 * the jets, and released with them when the model changes. What makes that
 * sound rather than merely fast is pinned here:
 *
 *   - an extreme is a function of the model and of nothing else: not the
 *     thread count, since a maximum does not depend on the order it is taken
 *     in. So the remembered number IS the one a call would have computed;
 *   - what is remembered is answered without a sweep, and is the first
 *     answer to the bit;
 *   - a call that was refused or failed leaves nothing behind to be
 *     answered with;
 *   - a model that changes forgets, and so does one told to forget its
 *     sweeps.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/memory.h"

#include "test_utils.h"

#define N_AA 20
static const char *AA[N_AA] = {
    "CASSF", "CASSY", "CAGSF", "CGSSF", "CASSL",
    "CTSSF", "CASSQ", "CASRW", "CAWSF", "CAYSL",
    "CASSFGHK", "CASSYWMQ", "CAGSFKPD", "CGSSFPDE", "CASSLNRT",
    "CTSSFRWY", "CASSQEVI", "CASRWMTL", "CAWSFGNE", "CAYSLKQD",
};
#define N_NT 10
static const char *NT[N_NT] = {
    "ACGT", "ACGTA", "ACGTAC", "GGCATCA", "ACGTACGG", "TTGACCAGT",
    "ACGTACGGTC", "ACGTACGGTCA", "GGCATCATTGAC", "ACGTTTGACCAGT",
};

/* The first `n` sequences, finalized. */
static BeamModel *build(BeamAlphabet alphabet, uint32_t order,
                        uint32_t max_length, const char **seqs, uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = (uint8_t)max_length;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs, NULL, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}
static BeamModel *build_aa(void) {
    return build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA);
}
static BeamModel *build_nt(void) {
    return build(BEAM_ALPHABET_NT, 4u, 16u, NT, N_NT);
}

/* The three numbers, laid out for memcmp. */
typedef struct { double accumulator, least, greatest; } Extremes;

static bool extremes(const BeamModel *m, Extremes *x) {
    memset(x, 0, sizeof *x);
    x->accumulator = beam_model_accumulator_max(m);
    if (!(x->accumulator > 0.0)) return false;
    return beam_model_surprisal_range(m, &x->least, &x->greatest) == BEAM_OK;
}

/* A budget one byte too small for either sweep to start. */
static uint64_t no_sweep_fits(const BeamModel *m) {
    return beam_tilted_sweep_bytes(m->n_states, m->n_residues, 4u) - 1u;
}

/**
 * An extreme does not depend on the thread count.
 *
 * The property the memory rests on: if a sweep's answer ever followed the
 * team, a number remembered under one plan would not be the number a call
 * under another would have computed. Each model is built afresh for each
 * team, so nothing here is answered from memory.
 */
static void test_an_extreme_does_not_depend_on_the_threads(void) {
    static const int TEAMS[3] = { 1, 2, 5 };
    uint32_t wrong = 0;
    for (int kind = 0; kind < 2; ++kind) {
        Extremes got[3];
        for (int t = 0; t < 3; ++t) {
            beam_model_set_threads(TEAMS[t]);
            BeamModel *m = kind ? build_nt() : build_aa();
            if (!m || !extremes(m, &got[t])) wrong++;
            if (m) beam_model_destroy(m);
        }
        beam_model_set_threads(0);
        if (memcmp(&got[0], &got[1], sizeof got[0]) != 0
            || memcmp(&got[0], &got[2], sizeof got[0]) != 0)
            wrong++;
    }
    ASSERT_MSG(wrong == 0u, "an extreme changed with the thread count, or a "
                            "call failed");
    PASS();
}

/**
 * What is remembered is answered without a sweep.
 *
 * The budget is set one byte below what the cheaper of the two sweeps needs,
 * so nothing that sweeps can run -- which is asserted, on a model that has
 * never been asked. A model that has been asked still answers, with the bits
 * of its first answer.
 */
static void test_a_remembered_extreme_is_answered_without_a_sweep(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa(), *fresh = build_aa();
    ASSERT_MSG(m && fresh, "model did not build");

    Extremes first, again, unasked;
    const bool ok_first = extremes(m, &first);

    beam_model_set_memory_budget(no_sweep_fits(m));
    const bool ok_again = extremes(m, &again);
    const double refused = beam_model_accumulator_max(fresh);
    const BeamError e_refused = beam_last_error();
    const BeamError e_range = beam_model_surprisal_range(
        fresh, &unasked.least, &unasked.greatest);
    beam_model_set_memory_budget(0);
    beam_model_destroy(m);
    beam_model_destroy(fresh);

    ASSERT_MSG(ok_first, "a call failed under the shipped budget");
    ASSERT_MSG(refused == 0.0 && e_refused == BEAM_ERR_BUDGET
               && e_range == BEAM_ERR_BUDGET,
               "a model that had swept nothing was answered under a budget "
               "no sweep fits in, so the budget is not stopping sweeps and "
               "this proves nothing");
    ASSERT_MSG(ok_again, "an extreme the model had already swept for was "
                         "swept for again");
    ASSERT_MSG(memcmp(&first, &again, sizeof first) == 0,
               "the remembered answer is not the first one");
    PASS();
}

/**
 * A call that was refused leaves nothing to be answered with.
 *
 * A refusal returns zero for the accumulator, and a zero remembered would be
 * every later grid's spacing. Refused first, then asked again with room: the
 * answer must be the one a model never refused gives.
 */
static void test_a_refused_call_remembers_nothing(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_nt(), *clean = build_nt();
    ASSERT_MSG(m && clean, "model did not build");

    beam_model_set_memory_budget(no_sweep_fits(m));
    Extremes none;
    const bool answered = extremes(m, &none);
    double lo = 0.0, hi = 0.0;
    const BeamError e_range = beam_model_surprisal_range(m, &lo, &hi);
    beam_model_set_memory_budget(0);

    Extremes after, want;
    const bool ok = extremes(m, &after) && extremes(clean, &want);
    beam_model_destroy(m);
    beam_model_destroy(clean);

    ASSERT_MSG(!answered && e_range == BEAM_ERR_BUDGET,
               "the sweeps were not refused, so nothing was at risk of being "
               "remembered and this proves nothing");
    ASSERT_MSG(ok, "a call failed once there was room");
    ASSERT_MSG(memcmp(&after, &want, sizeof after) == 0,
               "after a refusal the answer is not the one a model never "
               "refused gives");
    PASS();
}

/**
 * A model that changes forgets its extremes.
 *
 * The same sequences added in two steps, asked in between, must give what
 * they give added in one step and never asked anything.
 */
static void test_a_changed_model_forgets_its_extremes(void) {
    beam_model_set_memory_budget(0);
    BeamModel *whole = build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA);
    BeamModel *grown = build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA / 2u);
    ASSERT_MSG(whole && grown, "model did not build");

    Extremes before, after, want;
    bool ok = extremes(grown, &before);
    ok = beam_model_observe(grown, AA + N_AA / 2u, NULL, N_AA / 2u) == BEAM_OK
      && beam_model_finalize(grown) == BEAM_OK && ok;
    ok = extremes(grown, &after) && extremes(whole, &want) && ok;
    beam_model_destroy(whole);
    beam_model_destroy(grown);

    ASSERT_MSG(ok, "a call failed");
    ASSERT_MSG(memcmp(&before, &after, sizeof before) != 0,
               "the added sequences changed no extreme, so a stale one would "
               "not have shown");
    ASSERT_MSG(memcmp(&after, &want, sizeof after) == 0,
               "after a change the extremes are not those of the model built "
               "in one step");
    PASS();
}

/**
 * A model told to forget its sweeps forgets its extremes.
 *
 * `beam_live_cache_forget_sweeps` is how a test that means to compare two
 * computations of one model makes the second a computation; an extreme it
 * left behind would answer that test from memory. Under a budget no sweep
 * fits in, a model that has forgotten must be refused again.
 */
static void test_forgetting_the_sweeps_forgets_the_extremes(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa();
    ASSERT_MSG(m != NULL, "model did not build");
    Extremes first, held;
    const bool ok_first = extremes(m, &first);

    beam_model_set_memory_budget(no_sweep_fits(m));
    const bool ok_held = extremes(m, &held);
    beam_live_cache_forget_sweeps(m);
    const double forgotten = beam_model_accumulator_max(m);
    const BeamError e_acc = beam_last_error();
    double lo = 0.0, hi = 0.0;
    const BeamError e_range = beam_model_surprisal_range(m, &lo, &hi);
    beam_model_set_memory_budget(0);
    beam_model_destroy(m);

    ASSERT_MSG(ok_first, "a call failed under the shipped budget");
    ASSERT_MSG(ok_held, "nothing was remembered, so there was nothing to "
                        "forget and this proves nothing");
    ASSERT_MSG(forgotten == 0.0 && e_acc == BEAM_ERR_BUDGET
               && e_range == BEAM_ERR_BUDGET,
               "a model told to forget its sweeps still answered from them");
    PASS();
}

/**
 * A maximum the caller supplies is the one answered, and is marked as
 * supplied.
 *
 * `beam_model_supply_accumulator_max` is for a caller that already knows the
 * number and cannot afford the sweep. It is used as given -- answered under a
 * budget no sweep fits in -- reported as supplied rather than computed,
 * replaced by a later one, and gone when the model changes or is told to
 * forget, after which the model sweeps and holds its own. What cannot be a
 * maximum is refused and leaves the model holding what it held.
 */
static void test_a_supplied_maximum_is_answered_and_marked(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa(), *twin = build_aa();
    ASSERT_MSG(m && twin, "model did not build");
    const double truth = beam_model_accumulator_max(twin);
    beam_model_destroy(twin);
    ASSERT_MSG(truth > 0.0, "the twin's sweep failed");

    double held = -1.0;
    const BeamHeld before = beam_model_held_accumulator_max(m, &held);
    const BeamError e_supply = beam_model_supply_accumulator_max(m, truth);
    const BeamHeld after = beam_model_held_accumulator_max(m, &held);
    const double held_supplied = held;

    beam_model_set_memory_budget(no_sweep_fits(m));
    const double answered = beam_model_accumulator_max(m);
    const BeamError e_answered = beam_last_error();
    beam_model_set_memory_budget(0);

    /* What cannot be a maximum. */
    static const double BAD[5] = { 0.0, -3.0, INFINITY, -INFINITY, NAN };
    uint32_t accepted = 0;
    for (int i = 0; i < 5; ++i)
        if (beam_model_supply_accumulator_max(m, BAD[i]) == BEAM_OK) accepted++;
    const BeamHeld after_bad = beam_model_held_accumulator_max(m, &held);
    const double held_after_bad = held;

    /* Replaced by a later one; forgotten on request; then the model's own. */
    const BeamError e_again = beam_model_supply_accumulator_max(m, truth + 1.0);
    (void)beam_model_held_accumulator_max(m, &held);
    const double held_replaced = held;
    beam_model_forget_accumulator_max(m);
    const BeamHeld forgotten = beam_model_held_accumulator_max(m, &held);
    const double swept = beam_model_accumulator_max(m);
    const BeamHeld own = beam_model_held_accumulator_max(m, &held);

    /* And a change to the model takes a supplied value with it. */
    beam_model_forget_accumulator_max(m);
    const BeamError e_last = beam_model_supply_accumulator_max(m, truth);
    const bool grew = beam_model_observe(m, AA, NULL, 3u) == BEAM_OK
                   && beam_model_finalize(m) == BEAM_OK;
    const BeamHeld after_change = beam_model_held_accumulator_max(m, &held);
    beam_model_destroy(m);

    ASSERT_MSG(before == BEAM_HELD_NOTHING, "a fresh model held a maximum");
    ASSERT_MSG(e_supply == BEAM_OK && after == BEAM_HELD_SUPPLIED
               && held_supplied == truth,
               "a supplied maximum is not held as supplied");
    ASSERT_MSG(e_answered == BEAM_OK && answered == truth,
               "a supplied maximum was not answered under a budget no sweep "
               "fits in");
    ASSERT_MSG(accepted == 0u, "a value that cannot be a maximum was taken");
    ASSERT_MSG(after_bad == BEAM_HELD_SUPPLIED && held_after_bad == truth,
               "a refused value disturbed what the model held");
    ASSERT_MSG(e_again == BEAM_OK && held_replaced == truth + 1.0,
               "a later supplied value did not replace the earlier one");
    ASSERT_MSG(forgotten == BEAM_HELD_NOTHING, "forgetting left the maximum");
    ASSERT_MSG(swept == truth && own == BEAM_HELD_COMPUTED,
               "after forgetting, the model did not sweep for and hold its "
               "own maximum");
    ASSERT_MSG(e_last == BEAM_OK && grew, "supplying or growing failed");
    ASSERT_MSG(after_change == BEAM_HELD_NOTHING,
               "a supplied maximum outlived the model it was supplied to");
    ASSERT_MSG(beam_model_supply_accumulator_max(NULL, 1.0) == BEAM_ERR_NULL_ARG
               && beam_model_held_accumulator_max(NULL, &held) == BEAM_HELD_NOTHING,
               "a missing model was not refused");
    beam_model_forget_accumulator_max(NULL);            /* and this is safe */
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("the extremes a model remembers\n");
    RUN_TEST(test_an_extreme_does_not_depend_on_the_threads);
    RUN_TEST(test_a_remembered_extreme_is_answered_without_a_sweep);
    RUN_TEST(test_a_refused_call_remembers_nothing);
    RUN_TEST(test_a_changed_model_forgets_its_extremes);
    RUN_TEST(test_forgetting_the_sweeps_forgets_the_extremes);
    RUN_TEST(test_a_supplied_maximum_is_answered_and_marked);
    return beam_test_finish();
}
