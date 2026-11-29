/**
 * @file test_expected_counts_budget.c
 * @brief `beam_model_expected_counts` holds its scratch inside the budget.
 *
 * This analytic used to hold, unbudgeted and unreported, more memory than the
 * model it was asked about: hash maps that accumulated one row per `(depth,
 * context)` the trellis reached, measured at 896 MB against an 806 MB model
 * and growing to a 1,566 MB peak while the answer was copied out of them.
 * Nothing checked any of it.
 *
 * The maps are gone, and why they could go is what shapes these tests. They
 * existed because the rows an answer has were taken to be a property of the
 * corpus, known only once the sweep had found them. Under the hierarchical
 * prior they are a property of the model's SHAPE: every string up to
 * `max_length` has mass, so the sweep reaches every `(depth, context)` the
 * trellis can form, `R^min(depth, order)` of them at each depth (see
 * `reachable_rows`). So the two blocks of the answer are allocated at that
 * size before the sweep starts and the sweep adds straight into them. There
 * is no second copy, nothing grows, and the figure is known up front.
 *
 * Four properties are pinned here.
 *
 * The first is that the answer is refused BEFORE it is allocated, and as a
 * budget refusal naming the working set rather than as a bare allocation
 * failure.
 *
 * The second is that the sweep and the answer SHARE ONE ACCOUNT. They are
 * live at the same moment, and each used to check the whole budget
 * independently, so a call could hold a backward field and accumulators that
 * had separately passed at 90% of the figure the user set. Two checks against
 * the same limit are not a limit. The test for this is the sharp one: it
 * picks a budget the backward field fits inside on its own, and requires a
 * refusal.
 *
 * The third is that the call holds the answer and one backward field AND
 * NOTHING ELSE, to the byte. This is the one the maps could not pass: they
 * held capacity they had doubled into and not used, a key directory, and for
 * a while two copies of the block being emitted.
 *
 * The fourth is that a block can be released on its own, which is what lets a
 * caller that copies the answer out avoid holding two copies of both.
 *
 * Every budget below is derived from the sizes the library charges -- the
 * field from `fb_alloc`'s expression, the answer from the trellis's shape --
 * and not from a measured margin, so each sits on the side of a figure the
 * test can name.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"


#include "test_utils.h"

/*
 * Ten sequences of length 5 and ten of length 8, amino acids at order 2: 441
 * states in the trellis.
 *
 * Under the hierarchical prior every string up to `max_length` has positive
 * probability, so the sweep reaches every `(depth, context)` the trellis can
 * form, whatever the corpus spelled. How many rows a block has is therefore a
 * property of the model's SHAPE (see `reachable_rows`): 4,021 per block here.
 *
 * Sparse storage, the default, and the form a per-repertoire model is built
 * in. The answer does not depend on how the tables are stored.
 */
#define N_TRAIN 20
static const char *TRAIN[N_TRAIN] = {
    "CASSF", "CASSY", "CAGSF", "CGSSF", "CASSL",
    "CTSSF", "CASSQ", "CASRW", "CAWSF", "CAYSL",
    "CASSFGHK", "CASSYWMQ", "CAGSFKPD", "CGSSFPDE", "CASSLNRT",
    "CTSSFRWY", "CASSQEVI", "CASRWMTL", "CAWSFGNE", "CAYSLKQD",
};
static const double WEIGHT[N_TRAIN] = {
    40, 25, 18, 15, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4,
};

static BeamModel *build(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 2u;
    cfg.max_length = 12u;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/**
 * The backward field for one length, from `fb_alloc`'s own expression.
 *
 * Duplicated here deliberately and only here: the tests' whole point is to
 * pick a budget on one particular side of this figure, so they have to know
 * it.
 */
static uint64_t field_bytes(const BeamModel *m, uint32_t len) {
    return ((uint64_t)len + 1u) * m->n_states * sizeof(double)
         + ((uint64_t)len + 1u) * sizeof(double *)
         + (uint64_t)m->n_states * (m->n_residues + 3u) * sizeof(double);
}

/** The shortest and the longest live length: the first and the largest
 *  field the pooled call allocates. */
static uint32_t shortest_live(const BeamModel *m) {
    for (uint32_t L = 1; L <= m->max_len; ++L)
        if (beam_length_live(m, L)) return L;
    return 0;
}
static uint32_t longest_live(const BeamModel *m) {
    uint32_t longest = 0;
    for (uint32_t L = 1; L <= m->max_len; ++L)
        if (beam_length_live(m, L)) longest = L;
    return longest;
}

/** One row's bytes in a block: its counts and its table row index. */
static uint64_t row_bytes(const BeamModel *m) {
    return (uint64_t)m->n_residues * sizeof(double) + sizeof(uint32_t);
}

/**
 * Rows each block has when every path has mass: one per `(depth, context)`
 * the trellis can form below depth `depths`. A context holds the `order`
 * residues nearest the scored one, padded with the sentinel past either end,
 * so at depth `d` there are `R^min(d, order)` of them. The same count in both
 * directions.
 */
static uint64_t reachable_rows(const BeamModel *m, uint32_t depths) {
    uint64_t rows = 0;
    for (uint32_t d = 0; d < depths; ++d) {
        uint64_t n = 1;
        for (uint32_t k = 0; k < d && k < m->order; ++k) n *= m->n_residues;
        rows += n;
    }
    return rows;
}

/** The two blocks of an answer that goes `depths` deep. */
static uint64_t answer_bytes(const BeamModel *m, uint32_t depths) {
    return 2u * reachable_rows(m, depths) * row_bytes(m);
}

/** Every block sums to the same expected length, to floating-point slack. */
static bool blocks_sum_to_expectation(const BeamExpectedCounts *ec) {
    for (uint32_t d = 0; d < 2u; ++d) {
        const BeamCountBlock *b = &ec->block[d];
        double s = 0.0;
        for (uint64_t i = 0; i < (uint64_t)b->n_rows * ec->n_residues; ++i)
            s += b->counts[i];
        if (fabs(s - ec->expected_length) > 1e-6 * ec->expected_length)
            return false;
    }
    return true;
}

/**
 * Under the budget the library ships with, the answer arrives and is whole.
 *
 * The block-sum identity is the cheapest check that every edge of every layer,
 * and the sink, landed in a row of the answer.
 */
static void test_the_shipped_budget_answers_and_every_block_is_whole(void) {
    BeamModel *m = build();
    ASSERT_MSG(m, "model did not build");
    beam_model_set_memory_budget(0);            /* 0 restores the default */

    BeamExpectedCounts ec;
    const BeamError err = beam_model_expected_counts(m, 0u, &ec);
    if (err != BEAM_OK) { beam_model_destroy(m);
                          ASSERT_MSG(false, beam_error_message()); }
    const bool positive = ec.expected_length > 0.0;
    const bool whole = blocks_sum_to_expectation(&ec);
    beam_model_expected_counts_free(&ec);
    beam_model_destroy(m);
    ASSERT_MSG(positive, "expected length is not positive");
    ASSERT_MSG(whole, "a block does not sum to the expected length");
    PASS();
}

/**
 * One byte short of the answer, the refusal is a budget refusal and names the
 * working set.
 */
static void test_the_answer_is_refused_and_says_it_was_the_budget(void) {
    BeamModel *m = build();
    ASSERT_MSG(m, "model did not build");
    const uint64_t answer = answer_bytes(m, longest_live(m));

    beam_model_set_memory_budget(answer - 1u);
    BeamExpectedCounts ec;
    const BeamError err = beam_model_expected_counts(m, 0u, &ec);
    char why[512];
    snprintf(why, sizeof why, "%s", beam_error_message());
    beam_model_set_memory_budget(0);
    if (err == BEAM_OK) beam_model_expected_counts_free(&ec);
    beam_model_destroy(m);

    ASSERT_MSG(err == BEAM_ERR_BUDGET, "a refusal below the answer's own size "
                                       "was not reported as a budget refusal");
    ASSERT_MSG(strstr(why, "expected-count working set"),
               "the refusal does not name what refused");
    PASS();
}

/**
 * THE SHARP ONE. The budget admits the backward field of every length on its
 * own, and admits the answer on its own, but falls ONE BYTE short of the
 * answer plus the first field the pooled call allocates. Both of those "on
 * its own" are asserted, so a refusal can only come from the two sharing an
 * account -- and the message has to say the accumulators were already
 * holding part of it.
 *
 * Before they shared one, this call succeeded while holding the field and
 * accumulators that had each passed a check against the whole figure.
 */
static void test_the_sweep_and_the_answer_share_one_budget(void) {
    BeamModel *m = build();
    ASSERT_MSG(m, "model did not build");
    const uint32_t first = shortest_live(m), last = longest_live(m);
    const uint64_t answer = answer_bytes(m, last);
    const uint64_t budget = answer + field_bytes(m, first) - 1u;

    ASSERT_MSG(first > 0u, "the model has no live length");
    ASSERT_MSG(field_bytes(m, last) <= budget,
               "the budget does not admit the backward field on its own, so "
               "this test would pass without the shared account");
    ASSERT_MSG(answer <= budget,
               "the budget does not admit the answer, so the refusal would "
               "come from it alone");

    beam_model_set_memory_budget(budget);
    BeamExpectedCounts ec;
    const BeamError err = beam_model_expected_counts(m, 0u, &ec);
    char why[512];
    snprintf(why, sizeof why, "%s", beam_error_message());
    beam_model_set_memory_budget(0);
    if (err == BEAM_OK) beam_model_expected_counts_free(&ec);
    beam_model_destroy(m);

    ASSERT_MSG(err == BEAM_ERR_BUDGET,
               "the sweep and the answer each fit the budget alone and the "
               "call was allowed to hold both");
    ASSERT_MSG(strstr(why, "already hold"),
               "the refusal does not say the accumulators were holding part "
               "of the budget");
    PASS();
}

/**
 * The call holds the answer and one backward field, and nothing else.
 *
 * To the byte, for the pooled answer and for one length. The pooled call
 * sweeps one length at a time, so the most it ever holds is the answer and
 * the longest length's field; one length's answer goes only as deep as that
 * length.
 *
 * And exactly that much is enough: a budget of that figure answers, with
 * every row the trellis can form, and one byte less refuses.
 */
static void test_the_call_holds_the_answer_and_one_field_and_nothing_else(void) {
    BeamModel *m = build();
    ASSERT_MSG(m, "model did not build");
    const uint32_t last = longest_live(m), one = shortest_live(m);
    const uint64_t pooled = answer_bytes(m, last) + field_bytes(m, last);
    const uint64_t single = answer_bytes(m, one) + field_bytes(m, one);

    BeamExpectedCounts all, lone, tight;
    beam_model_set_memory_budget(0);
    const BeamError e_all  = beam_model_expected_counts(m, 0u, &all);
    const BeamError e_lone = beam_model_expected_counts(m, one, &lone);
    beam_model_set_memory_budget(pooled);
    const BeamError e_tight = beam_model_expected_counts(m, 0u, &tight);
    beam_model_set_memory_budget(pooled - 1u);
    BeamExpectedCounts none;
    const BeamError e_short = beam_model_expected_counts(m, 0u, &none);
    beam_model_set_memory_budget(0);
    if (e_short == BEAM_OK) beam_model_expected_counts_free(&none);

    static char msg[256];
    const uint64_t got_all  = e_all  == BEAM_OK ? all.working_set_bytes  : 0u;
    const uint64_t got_lone = e_lone == BEAM_OK ? lone.working_set_bytes : 0u;
    const uint64_t want = reachable_rows(m, last);
    const bool every = e_tight == BEAM_OK && tight.block[0].n_rows == want
                    && tight.block[1].n_rows == want;
    const bool whole = e_tight == BEAM_OK && blocks_sum_to_expectation(&tight);
    if (e_all == BEAM_OK) beam_model_expected_counts_free(&all);
    if (e_lone == BEAM_OK) beam_model_expected_counts_free(&lone);
    if (e_tight == BEAM_OK) beam_model_expected_counts_free(&tight);
    beam_model_destroy(m);

    ASSERT_MSG(e_all == BEAM_OK && e_lone == BEAM_OK,
               "the call failed under the shipped budget");
    if (got_all != pooled) {
        snprintf(msg, sizeof msg, "the pooled call held %llu bytes; its answer "
                 "and its longest field are %llu",
                 (unsigned long long)got_all, (unsigned long long)pooled);
        ASSERT_MSG(false, msg);
    }
    if (got_lone != single) {
        snprintf(msg, sizeof msg, "one length held %llu bytes; its answer and "
                 "its field are %llu",
                 (unsigned long long)got_lone, (unsigned long long)single);
        ASSERT_MSG(false, msg);
    }
    ASSERT_MSG(e_tight == BEAM_OK, "a budget of exactly the answer and the "
                                   "longest field did not admit the call");
    ASSERT_MSG(e_short == BEAM_ERR_BUDGET, "one byte less than the answer and "
                                           "the longest field was admitted");
    ASSERT_MSG(every, "a block did not receive every (depth, context) the "
                      "trellis can form, though every path has mass");
    ASSERT_MSG(whole, "a block does not sum to the expected length");
    PASS();
}

/**
 * A block can be released while the other is still in use.
 *
 * This is what lets the Python binding copy the blocks out one at a time
 * instead of holding a second copy of the whole answer. The whole-struct free
 * has to stay correct over the block that is already gone.
 */
static void test_one_block_can_be_released_before_the_rest(void) {
    BeamModel *m = build();
    ASSERT_MSG(m, "model did not build");
    beam_model_set_memory_budget(0);

    BeamExpectedCounts ec;
    if (beam_model_expected_counts(m, 0u, &ec) != BEAM_OK) {
        beam_model_destroy(m);
        ASSERT_MSG(false, beam_error_message());
    }
    beam_model_destroy(m);
    ASSERT_MSG(ec.block[0].n_rows > 0 && ec.block[1].n_rows > 0,
               "the model produced an empty block, so this proves nothing");

    /* Release the FORWARD block and require the BACKWARD one untouched. */
    const uint32_t kept_rows = ec.block[1].n_rows;
    double kept_sum = 0.0;
    for (uint64_t i = 0; i < (uint64_t)kept_rows * ec.n_residues; ++i)
        kept_sum += ec.block[1].counts[i];

    beam_count_block_free(&ec.block[0]);
    ASSERT_MSG(ec.block[0].n_rows == 0 && !ec.block[0].rows
               && !ec.block[0].counts,
               "the released block was not zeroed");

    double still = 0.0;
    for (uint64_t i = 0; i < (uint64_t)kept_rows * ec.n_residues; ++i)
        still += ec.block[1].counts[i];
    ASSERT_MSG(ec.block[1].n_rows == kept_rows && still == kept_sum,
               "releasing one block disturbed another");

    beam_model_expected_counts_free(&ec);       /* must not double-free */
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("expected-count budget\n");

    RUN_TEST(test_the_shipped_budget_answers_and_every_block_is_whole);
    RUN_TEST(test_the_answer_is_refused_and_says_it_was_the_budget);
    RUN_TEST(test_the_sweep_and_the_answer_share_one_budget);
    RUN_TEST(test_the_call_holds_the_answer_and_one_field_and_nothing_else);
    RUN_TEST(test_one_block_can_be_released_before_the_rest);
    return beam_test_finish();
}
