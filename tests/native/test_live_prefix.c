/**
 * @file test_live_prefix.c
 * @brief A model keeps one frontier, and every length reads a prefix of it.
 *
 * Under the prior no edge and no tail is dead, so what a layer reaches and
 * what of it can finish do not depend on how long the sequence will be:
 * layer `i` of the frontier of length `len` is layer `i` of the frontier of
 * any longer length. A model was keeping a copy of those lists for every
 * length. These tests pin
 *
 *   - that a length's frontier, wherever its lists come from, is the one
 *     built for that length -- every count, list, mask and edge bit;
 *   - that the lengths of a model share one set of lists, and the cache
 *     holds little more than the longest length's frontier;
 *   - that a model with a dead edge, or with a dead tail, shares nothing
 *     between lengths, because there the prefix is not the frontier;
 *   - that this holds wherever the longest length sits against the order,
 *     and that a short length asked first is still built for itself;
 *   - that a cache too small for the longest frontier still answers, and
 *     that readers on several threads get the same lists.
 *
 * WHAT IS NOT SEPARATED HERE. The prefix is taken when no edge is dead AND no
 * tail is. A model with finite edges and dead tails exists (below) and fails
 * if the tail half is dropped. The reverse does not: both halves read the
 * same least cell, so a table with a dead cell fails the tail half too, and
 * a forward weight large enough to overflow on its own kills only cells near
 * the least one -- never a whole row, which sums to one -- so every reached
 * state stays live and the prefix is still the frontier. Dropping the edge
 * half therefore passes these tests; it is kept because the argument needs
 * it, not because a test can tell.
 *
 * Likewise the shared lists are repeated out from a short frontier only when
 * its last layer is the layer before it. One layer past the order it always
 * is, so dropping that check passes too. Taking the short frontier a layer
 * earlier, where it is not, makes the check refuse and the lists are built
 * outright: the check is what keeps that mistake from being a wrong answer,
 * and with both mistakes together the first test fails.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define MAX_LEN 9u
#define ORDER   3u
#define DEAD_DEPTH 4u

#define N_TRAIN 12
static const char *TRAIN[N_TRAIN] = {
    "CASSF",  "CASSY",  "CAGSF",  "CGSSF",  "CASSL",   "CTSSF",
    "CASSQE", "CASSYW", "CAGSFK", "CGSSFP", "CASSLNM", "CTSSFRQ",
};
static const double WEIGHT[N_TRAIN] = { 40,25,18,15,12,10,9,8,7,6,5,4 };

/* A model of the corpus with sequences up to `max_len`; the longer training
 * sequences are left out of a model too short to hold them. */
static BeamModel *build_to(bool sparse, uint32_t max_len) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = ORDER;
    cfg.max_length = max_len;
    cfg.sparse = sparse;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    const char *seq[N_TRAIN];
    double w[N_TRAIN];
    uint32_t n = 0;
    for (uint32_t k = 0; k < N_TRAIN; ++k)
        if (strlen(TRAIN[k]) <= max_len) { seq[n] = TRAIN[k]; w[n++] = WEIGHT[k]; }
    if (n == 0u) { seq[0] = "CA"; w[0] = 1.0; n = 1u; }
    if (beam_model_observe(m, seq, w, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static BeamModel *build(bool sparse) { return build_to(sparse, MAX_LEN); }

/* As in test_live_alias.c: every other forward row at DEAD_DEPTH is made
 * -inf, so states are reached there that nothing leaves. */
static BeamModel *build_with_dead_states(void) {
    BeamModel *m = build(false);
    if (!m) return NULL;
    const uint32_t R = m->n_residues;
    for (uint32_t ctx = 0; ctx < m->n_ctx; ctx += 2u) {
        double *row = m->lp[BEAM_FWD] + (size_t)beam_row(m, DEAD_DEPTH, ctx) * R;
        for (uint32_t x = 0; x < R; ++x) row[x] = -INFINITY;
    }
    beam_live_cache_drop(m);
    return m;
}

/**
 * A model with every edge finite and tails that are not.
 *
 * No built model is like this either. A tail adds up to `order` backward
 * terms where an edge adds one, so there is a backward weight -- absurdly
 * large -- at which the least cell still gives a finite edge and the sum
 * of three ordinary cells overflows: 1.5e308 over the least cell, where
 * 3,229 of the 8,000 states of a last layer can finish (measured on this
 * model). Set after finalize, so the tables are a real model's; the cache
 * is dropped so nothing built under the real weight survives.
 */
static BeamModel *build_with_dead_tails(void) {
    BeamModel *m = build(true);
    if (!m) return NULL;
    const double least = beam_rows_least_cell(m);
    m->cfg.weight_backward = -1.5e308 / least;
    beam_live_cache_drop(m);
    return m;
}

#define MASK_BYTES(S) (((((size_t)(S)) + 63u) / 64u + 1u) * sizeof(uint64_t))

/** The first way `got` is not the frontier `want`, or NULL. */
static const char *differs(const BeamLive *got, const BeamLive *want) {
    if (got->len != want->len) return "the length";
    if (got->n_states != want->n_states) return "the state count";
    const size_t mb = MASK_BYTES(want->n_states);
    for (uint32_t i = 0; i <= want->len; ++i) {
        if (got->n_reached[i] != want->n_reached[i]) return "a reached count";
        if (got->n_live[i] != want->n_live[i]) return "a live count";
        if (want->n_reached[i]
            && memcmp(got->reached[i], want->reached[i],
                      (size_t)want->n_reached[i] * sizeof(uint32_t)) != 0)
            return "a reached list";
        if (want->n_live[i]
            && memcmp(got->live[i], want->live[i],
                      (size_t)want->n_live[i] * sizeof(uint32_t)) != 0)
            return "a live list";
        if (memcmp(got->mask[i], want->mask[i], mb) != 0) return "a mask";
        if (i < want->len && want->n_reached[i]
            && memcmp(got->edge_bits[i], want->edge_bits[i],
                      (size_t)want->n_reached[i] * sizeof(uint32_t)) != 0)
            return "an edge's bits";
    }
    return NULL;
}

/** Every length of `m`, in `order`, against the frontier built for it. */
static uint32_t wrong_lengths(BeamModel *m, const uint32_t *order, uint32_t n) {
    uint32_t wrong = 0;
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t len = order[k];
        BeamLive own;
        LiveHandle h;
        if (beam_live_build(m, len, &own) != BEAM_OK) { wrong++; continue; }
        if (beam_live_acquire(m, len, &h) != BEAM_OK) {
            beam_live_free(&own); wrong++; continue;
        }
        const char *why = differs(h.L, &own);
        if (why) { printf("  len=%u: %s differs\n", len, why); wrong++; }
        beam_live_release(&h);
        beam_live_free(&own);
    }
    return wrong;
}

/**
 * Whatever the cache hands out for a length is that length's frontier.
 *
 * On a real model in both layouts, on one with dead states and on one with
 * dead tails, asked for in ascending, descending and mixed order -- the order decides which length
 * the shared lists are first built from -- and asked twice, so that the
 * second answer comes from the cache.
 */
static void test_a_lengths_frontier_is_the_one_built_for_it(void) {
    static const uint32_t UP[MAX_LEN]    = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    static const uint32_t DOWN[MAX_LEN]  = {9, 8, 7, 6, 5, 4, 3, 2, 1};
    static const uint32_t MIXED[MAX_LEN] = {4, 9, 1, 7, 3, 3, 8, 2, 5};
    static const uint32_t *ORDERS[3] = {UP, DOWN, MIXED};
    for (int kind = 0; kind < 4; ++kind) {
        for (int o = 0; o < 3; ++o) {
            BeamModel *m = kind == 3 ? build_with_dead_tails()
                         : kind == 2 ? build_with_dead_states() : build(kind == 0);
            ASSERT_MSG(m != NULL, "model did not build");
            const uint32_t cold = wrong_lengths(m, ORDERS[o], MAX_LEN);
            const uint32_t warm = wrong_lengths(m, ORDERS[o], MAX_LEN);
            beam_model_destroy(m);
            if (cold || warm) {
                printf("FAIL: kind=%d order=%d: %u cold and %u warm lengths "
                       "were not their own frontier\n", kind, o, cold, warm);
                fail_count++;
                return;
            }
        }
    }
    PASS();
}

/**
 * And so it is whatever the model's longest length is to its order.
 *
 * The shared lists are built from a short frontier and repeated out to the
 * longest length, because past the order every layer is the layer before
 * it. That has a seam at each of: a longest length below the order, at it,
 * one past it -- where there is nothing to repeat -- and two past it, where
 * exactly one layer is.
 */
static void test_it_is_so_whatever_the_longest_length_is_to_the_order(void) {
    for (uint32_t top = 2u; top <= ORDER + 3u; ++top) {
        for (int sparse = 0; sparse < 2; ++sparse) {
            uint32_t up[ORDER + 3u], down[ORDER + 3u];
            for (uint32_t k = 0; k < top; ++k) { up[k] = k + 1u; down[k] = top - k; }
            for (int o = 0; o < 2; ++o) {
                BeamModel *m = build_to(sparse != 0, top);
                ASSERT_MSG(m != NULL, "model did not build");
                const uint32_t cold = wrong_lengths(m, o ? down : up, top);
                const uint32_t warm = wrong_lengths(m, o ? down : up, top);
                beam_model_destroy(m);
                if (cold || warm) {
                    printf("FAIL: longest=%u sparse=%d order=%d: %u cold and %u "
                           "warm lengths were not their own frontier\n",
                           top, sparse, o, cold, warm);
                    fail_count++;
                    return;
                }
            }
        }
    }
    PASS();
}

/** Bytes of the lists `L` holds, each distinct list once. */
static uint64_t list_bytes(const BeamLive *L) {
    const uint64_t mb = MASK_BYTES(L->n_states);
    uint64_t b = 0;
    for (uint32_t i = 0; i <= L->len; ++i) {
        const uint64_t list = (uint64_t)L->n_reached[i] * sizeof(uint32_t);
        if (i == 0 || L->mask[i] != L->mask[i - 1]) b += mb;
        if (i == 0 || L->reached[i] != L->reached[i - 1]) b += list;
        if (i < L->len && (i == 0 || L->edge_bits[i] != L->edge_bits[i - 1]))
            b += list;
    }
    return b;
}

/**
 * The lengths of a model read one set of lists, and the cache holds it once.
 *
 * Layer `i` of every length is the very list layer `i` of the longest length
 * is -- the same pointer, not an equal copy -- and with all nine lengths
 * warm the cache reports less than twice what the longest frontier's lists
 * occupy, where a copy per length is several times that.
 */
static void test_the_lengths_of_a_model_share_one_set_of_lists(void) {
    for (int sparse = 0; sparse < 2; ++sparse) {
        BeamModel *m = build(sparse != 0);
        ASSERT_MSG(m != NULL, "model did not build");
        LiveHandle h[MAX_LEN + 1u];
        int built = 1;
        /* Longest first: a length no longer than the order, asked before
         * any longer one, is built for itself (the next test). */
        for (uint32_t len = MAX_LEN; len >= 1u; --len)
            if (beam_live_acquire(m, len, &h[len]) != BEAM_OK) built = 0;
        uint32_t apart = 0, layers = 0;
        uint64_t longest = 0, copies = 0;
        if (built) {
            const BeamLive *top = h[MAX_LEN].L;
            longest = list_bytes(top);
            for (uint32_t len = 1; len <= MAX_LEN; ++len) {
                const BeamLive *L = h[len].L;
                copies += list_bytes(L);
                for (uint32_t i = 0; i <= len; ++i) {
                    layers++;
                    if (L->reached[i] != top->reached[i]
                        || L->live[i] != top->live[i]
                        || L->mask[i] != top->mask[i]
                        || (i < len && L->edge_bits[i] != top->edge_bits[i]))
                        apart++;
                }
            }
        }
        const uint64_t reported = beam_live_cache_bytes(m);
        const uint32_t entries = beam_live_cache_entries(m);
        for (uint32_t len = 1; len <= MAX_LEN; ++len)
            if (built) beam_live_release(&h[len]);
        beam_model_destroy(m);
        ASSERT_MSG(built, "a frontier would not build");
        ASSERT_MSG(layers == MAX_LEN * (MAX_LEN + 3u) / 2u,
                   "not every layer of every length was inspected");
        ASSERT_MSG(entries == MAX_LEN, "not every length is held");
        if (apart) {
            printf("FAIL: sparse=%d: %u of %u layers are not the longest "
                   "length's list\n", sparse, apart, layers);
            fail_count++;
            return;
        }
        ASSERT_MSG(copies > 3u * longest,
                   "a copy per length was meant to be several times one");
        if (!(reported >= longest && reported < 2u * longest)) {
            printf("FAIL: sparse=%d: the cache reports %llu bytes for lists "
                   "of %llu\n", sparse, (unsigned long long)reported,
                   (unsigned long long)longest);
            fail_count++;
            return;
        }
    }
    PASS();
}

/**
 * A short length asked first is built for itself, and costs what it did.
 *
 * The shared lists run one layer past the order. A length that stops at or
 * before the order is cheaper to build than that, so alone it does not
 * cause them to be built; once a longer length has, it reads them like any
 * other. Either way it is its own frontier (the first test, in ascending
 * order, goes through both).
 */
static void test_a_short_length_asked_first_is_built_for_itself(void) {
    BeamModel *m = build(true);
    ASSERT_MSG(m != NULL, "model did not build");
    bool worth = false;
    LiveHandle h;
    for (uint32_t len = 1; len <= ORDER; ++len) {
        ASSERT_MSG(beam_live_acquire(m, len, &h) == BEAM_OK, "a short length");
        beam_live_release(&h);
    }
    const bool early = beam_live_cache_longest(m, &worth) != NULL;
    const uint32_t kept = beam_live_cache_entries(m);
    ASSERT_MSG(beam_live_acquire(m, ORDER + 1u, &h) == BEAM_OK, "a longer length");
    beam_live_release(&h);
    const BeamLive *longest = beam_live_cache_longest(m, &worth);
    const bool late = longest != NULL;
    /* And the lengths asked after that read the one set. */
    bool shares = false;
    if (late) {
        LiveHandle a, b;
        if (beam_live_acquire(m, ORDER + 2u, &a) == BEAM_OK) {
            if (beam_live_acquire(m, ORDER + 3u, &b) == BEAM_OK) {
                shares = a.L->reached[ORDER] == b.L->reached[ORDER]
                      && a.L->reached[ORDER] == longest->reached[ORDER];
                beam_live_release(&b);
            }
            beam_live_release(&a);
        }
    }
    beam_model_destroy(m);
    ASSERT_MSG(!early, "lengths within the order had the shared lists built");
    ASSERT_MSG(kept == ORDER, "the short lengths were not kept");
    ASSERT_MSG(late, "a length past the order did not have them built");
    ASSERT_MSG(shares, "later lengths do not read the shared lists");
    PASS();
}

/**
 * A model with a dead edge shares nothing between its lengths.
 *
 * There a state can be reached and unable to finish, and whether it can
 * finish depends on how far the end is: the longest length's layer is not
 * the shorter length's. Each length keeps the frontier built for it (the
 * first test says it is the right one); this one says the shortcut was not
 * taken, by the lists being apart.
 */
static void test_a_model_with_a_dead_edge_shares_nothing_between_lengths(void) {
    BeamModel *m = build_with_dead_states();
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(!beam_live_edges_all_finite(m),
               "the model was meant to have a dead edge");
    LiveHandle a, b;
    ASSERT_MSG(beam_live_acquire(m, MAX_LEN, &a) == BEAM_OK, "longest");
    ASSERT_MSG(beam_live_acquire(m, MAX_LEN - 1u, &b) == BEAM_OK, "shorter");
    uint32_t shared = 0;
    for (uint32_t i = 0; i < MAX_LEN; ++i)
        if (a.L->reached[i] == b.L->reached[i] || a.L->mask[i] == b.L->mask[i])
            shared++;
    beam_live_release(&a);
    beam_live_release(&b);
    beam_model_destroy(m);
    ASSERT_MSG(shared == 0u, "two lengths of a model with a dead edge share a list");
    PASS();
}

/**
 * Nor does a model whose edges are all finite and whose tails are not.
 *
 * The edges alone do not make a prefix: with a dead tail a state reached on
 * the last layer cannot finish, and which layer is last is the length. The
 * premises are asserted -- every edge finite, and a last layer that loses
 * states -- because without them this model would be an ordinary one.
 */
static void test_a_model_with_a_dead_tail_shares_nothing_between_lengths(void) {
    BeamModel *m = build_with_dead_tails();
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(beam_live_edges_all_finite(m),
               "the model was meant to keep every edge finite");
    LiveHandle a, b;
    ASSERT_MSG(beam_live_acquire(m, MAX_LEN, &a) == BEAM_OK, "longest");
    ASSERT_MSG(beam_live_acquire(m, MAX_LEN - 1u, &b) == BEAM_OK, "shorter");
    const bool tails_die = b.L->n_live[MAX_LEN - 1u] < b.L->n_reached[MAX_LEN - 1u]
                        && b.L->n_live[MAX_LEN - 1u] > 0u;
    const bool same_last = b.L->mask[MAX_LEN - 1u] == a.L->mask[MAX_LEN - 1u];
    beam_live_release(&a);
    beam_live_release(&b);
    beam_model_destroy(m);
    ASSERT_MSG(tails_die, "the model was meant to have some dead tails");
    ASSERT_MSG(!same_last, "a length reads another length's last layer "
                           "though its tails are not all finite");
    PASS();
}

/**
 * A cache too small for the longest frontier still answers every length.
 *
 * The shared lists are held on the cache's terms: when they do not fit, a
 * length is built for itself as before, kept if it fits and discarded if it
 * does not, and it is the same frontier either way.
 */
static void test_a_cache_too_small_for_the_longest_still_answers(void) {
    static const uint32_t UP[MAX_LEN] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const uint64_t saved = beam_model_memory_budget();
    BeamModel *m = build(true);
    ASSERT_MSG(m != NULL, "model did not build");
    BeamLive top;
    ASSERT_MSG(beam_live_build(m, MAX_LEN, &top) == BEAM_OK, "longest");
    const uint64_t longest = list_bytes(&top);
    beam_live_free(&top);

    /* The cap is a quarter of the budget: half the longest frontier's lists. */
    beam_model_set_memory_budget(2u * longest);
    beam_live_cache_drop(m);
    const uint32_t wrong = wrong_lengths(m, UP, MAX_LEN);
    const uint64_t held = beam_live_cache_bytes(m);
    const uint32_t entries = beam_live_cache_entries(m);
    const uint64_t cap = beam_model_memory_budget() / 4u;
    /* Once declined, the longest is not built again to be declined again;
     * with the room back, it is worth building. */
    bool worth_small = true, worth_restored = false;
    const bool held_small = beam_live_cache_longest(m, &worth_small) != NULL;
    beam_model_set_memory_budget(saved);
    const bool held_restored = beam_live_cache_longest(m, &worth_restored) != NULL;
    beam_model_destroy(m);
    ASSERT_MSG(!held_small && !worth_small,
               "a longest frontier that did not fit is offered again");
    ASSERT_MSG(!held_restored && worth_restored,
               "with the room back the longest frontier is not tried again");

    ASSERT_MSG(wrong == 0u, "a length was not its own frontier under a small cap");
    ASSERT_MSG(held <= cap, "the cache holds more than its cap");
    ASSERT_MSG(entries > 0u && entries < MAX_LEN,
               "the cap was meant to hold some lengths and decline others");
    PASS();
}

/**
 * Readers on several threads get the same lists.
 *
 * Whichever thread arrives first builds the shared lists; the others must
 * end up reading that one set, and each must get its own length's frontier.
 */
static void test_readers_on_several_threads_share_the_same_lists(void) {
    BeamModel *m = build(true);
    ASSERT_MSG(m != NULL, "model did not build");
    BeamLive own[MAX_LEN + 1u];
    for (uint32_t len = 1; len <= MAX_LEN; ++len)
        ASSERT_MSG(beam_live_build(m, len, &own[len]) == BEAM_OK, "reference");

    enum { ROUNDS = 8, READERS = 4 };
    uint32_t wrong = 0, apart = 0;
    for (int round = 0; round < ROUNDS; ++round) {
        beam_live_cache_drop(m);
        const uint32_t *seen[MAX_LEN + 1u][READERS];
        memset(seen, 0, sizeof seen);
#ifdef _OPENMP
        #pragma omp parallel for collapse(2) schedule(dynamic, 1) \
                num_threads(READERS) reduction(+:wrong)
#endif
        for (int r = 0; r < READERS; ++r) {
            for (uint32_t len = 1; len <= MAX_LEN; ++len) {
                LiveHandle h;
                if (beam_live_acquire(m, len, &h) != BEAM_OK) { wrong++; continue; }
                if (differs(h.L, &own[len])) wrong++;
                seen[len][r] = h.L->reached[len];
                beam_live_release(&h);
            }
        }
        for (uint32_t len = 1; len <= MAX_LEN; ++len)
            for (int r = 1; r < READERS; ++r)
                if (seen[len][r] != seen[len][0]) apart++;
    }
    for (uint32_t len = 1; len <= MAX_LEN; ++len) beam_live_free(&own[len]);
    beam_model_destroy(m);
    ASSERT_MSG(wrong == 0u, "a reader got a frontier that is not its length's");
    ASSERT_MSG(apart == 0u, "two readers of one length read different lists");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\none frontier per model\n");
    RUN_TEST(test_a_lengths_frontier_is_the_one_built_for_it);
    RUN_TEST(test_it_is_so_whatever_the_longest_length_is_to_the_order);
    RUN_TEST(test_the_lengths_of_a_model_share_one_set_of_lists);
    RUN_TEST(test_a_short_length_asked_first_is_built_for_itself);
    RUN_TEST(test_a_model_with_a_dead_edge_shares_nothing_between_lengths);
    RUN_TEST(test_a_model_with_a_dead_tail_shares_nothing_between_lengths);
    RUN_TEST(test_a_cache_too_small_for_the_longest_still_answers);
    RUN_TEST(test_readers_on_several_threads_share_the_same_lists);
    return beam_test_finish();
}
