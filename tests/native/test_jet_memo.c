/**
 * @file test_jet_memo.c
 * @brief A model remembers the per-length jets it has swept.
 *
 * Seven analytics are built on the same thing: for every length, one forward
 * pass carrying the moments of the tilted law (`jet_sweep`). The mean and
 * variance of each length, the density and the distribution function drawn
 * from them, the tilt summary the saddlepoint steps on, the pooled moments
 * and cumulants and the per-length ones all start by running it, and until
 * now each call ran it again -- at the same tilt, on the same model, for the
 * same numbers.
 *
 * The jets of a tilt are now kept on the model, with the frontiers and the
 * rows' homes, and released with them when the model changes. So are the
 * length weights of a tilt -- each length's tilted mass from the real-order
 * sweep, `beam_mellin_terms` -- which the Mellin transform is the sum of and
 * which the moments and the per-depth profile mix their lengths by. What
 * makes that sound, rather than merely fast, is pinned here:
 *
 *   - a jet is a function of the model, the length, the tilt and the order
 *     and of nothing else: not the thread count, and not the order asked
 *     for, in that the moments up to order `j` are the same bits whether `j`
 *     or more were carried. So a remembered jet IS the one a call would have
 *     computed, and one of a higher order answers a lower one;
 *   - every answer built on remembered jets is, to the bit, the answer
 *     computed with nothing remembered;
 *   - what is remembered is answered without a sweep;
 *   - a model that changes forgets, and the memory is bounded.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/math_internal.h"

#include "test_utils.h"

/* ── The models ──────────────────────────────────────────────── */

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
    cfg.order = order;
    cfg.max_length = max_length;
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

/* ── Every answer built on jets, laid out for memcmp ─────────── */

#define SLOTS 32u       /* length slots of the largest model here */
#define HIGH 6u         /* the higher of the two moment orders asked for */
typedef struct {
    double tilt[2][3];                    /* two tilts: ln M, mean, variance */
    double moments_low[5], moments_high[HIGH + 1u];
    double cumulants[4];
    double by_length[SLOTS * 5u];
    double marg[4][SLOTS];
    double mellin, many[3];
    double by_depth[SLOTS], by_depth_constant;
} Answers;

static const double TILTS[2] = { 1.0, 0.4 };

/* One of them at a time, so a test can call them in any order. */
typedef bool (*Call)(const BeamModel *m, Answers *a);

static bool call_tilt_one(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_tilt(m, TILTS[0], &a->tilt[0][0],
                                     &a->tilt[0][1], &a->tilt[0][2]) == BEAM_OK;
}
static bool call_tilt_other(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_tilt(m, TILTS[1], &a->tilt[1][0],
                                     &a->tilt[1][1], &a->tilt[1][2]) == BEAM_OK;
}
static bool call_moments_low(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_moments(m, 1.0, 4u, a->moments_low) == BEAM_OK;
}
static bool call_moments_high(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_moments(m, 1.0, HIGH, a->moments_high)
           == BEAM_OK;
}
static bool call_cumulants(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_cumulants(m, 1.0, 4u, a->cumulants) == BEAM_OK;
}
static bool call_by_length(const BeamModel *m, Answers *a) {
    return beam_model_length_derivatives(m, 1.0, 4u, a->by_length) == BEAM_OK;
}
static bool call_marginals(const BeamModel *m, Answers *a) {
    return beam_model_length_marginals(m, a->marg[0], a->marg[1], a->marg[2],
                                       a->marg[3]) == BEAM_OK;
}

static bool call_mellin(const BeamModel *m, Answers *a) {
    return beam_model_log_mellin(m, 0.4, &a->mellin) == BEAM_OK;
}
/* One order the single call asks for too, one the moments do, one new. */
static bool call_mellin_many(const BeamModel *m, Answers *a) {
    static const double qs[3] = { 0.4, 1.0, 2.5 };
    return beam_model_log_mellin_many(m, qs, 3u, a->many) == BEAM_OK;
}
static bool call_by_depth(const BeamModel *m, Answers *a) {
    return beam_model_surprisal_by_depth(m, 1.0, a->by_depth,
                                         &a->by_depth_constant) == BEAM_OK;
}

#define N_CALLS 10u
static const struct { const char *name; Call call; } CALLS[N_CALLS] = {
    { "surprisal_tilt at 1",    call_tilt_one },
    { "surprisal_tilt at 0.4",  call_tilt_other },
    { "surprisal_moments to 4", call_moments_low },
    { "surprisal_moments to 6", call_moments_high },
    { "surprisal_cumulants",    call_cumulants },
    { "length_derivatives",     call_by_length },
    { "length_marginals",       call_marginals },
    { "log_mellin",             call_mellin },
    { "log_mellin_many",        call_mellin_many },
    { "surprisal_by_depth",     call_by_depth },
};

/* Every answer with nothing remembered: the cache is dropped before each. */
static bool cold_answers(BeamModel *m, Answers *a) {
    memset(a, 0, sizeof *a);
    for (uint32_t k = 0; k < N_CALLS; ++k) {
        beam_live_cache_drop(m);
        if (!CALLS[k].call(m, a)) return false;
    }
    beam_live_cache_drop(m);
    return true;
}

/* ── The tests ───────────────────────────────────────────────── */

/**
 * A budget one byte too small for any sweep a summary could start: the jet
 * sweep the moments take, and the partition-function sweep a real order's
 * length weights take since they became partition functions.
 */
static uint64_t no_sweep_fits(const BeamModel *m) {
    const uint64_t jet = beam_jet_sweep_bytes(m->n_states, m->n_residues, 3u);
    const uint64_t z = beam_logz_sweep_bytes(m->n_states, m->n_residues,
                                             m->state_shift);
    return (jet < z ? jet : z) - 1u;
}

/**
 * The moments up to order `j` are the same bits whether the sweep carried
 * `j` of them or more, and whatever the thread count.
 *
 * This is the property the memory rests on. If it ever stops holding -- a
 * kernel specialised for one order, a reduction whose order follows the team
 * -- a remembered jet would no longer be the jet a call would have computed,
 * and this fails before any answer does.
 */
static void test_a_jet_does_not_depend_on_the_order_carried_or_the_threads(void) {
    const int threads_before = beam_model_threads();
    beam_model_set_memory_budget(0);
    BeamModel *models[2] = { build_aa(), build_nt() };
    static const double qs[4] = { 1.0, 0.4, 2.5, -8.0 };
    uint32_t compared = 0, by_order = 0, by_threads = 0;
    for (int k = 0; k < 2; ++k) {
        BeamModel *m = models[k];
        if (!m) continue;
        for (int qi = 0; qi < 4; ++qi)
        for (uint32_t L = 1; L <= m->max_len; ++L) {
            if (!beam_length_live(m, L)) continue;
            double ref[HIGH + 1u], lz_ref = 0.0;
            beam_model_set_threads(1);
            if (jet_sweep(m, L, qs[qi], HIGH, ref, &lz_ref) != BEAM_OK) continue;
            ++compared;
            for (uint32_t order = 0; order < HIGH; ++order) {
                double mom[HIGH + 1u], lz = 0.0;
                if (jet_sweep(m, L, qs[qi], order, mom, &lz) != BEAM_OK
                    || memcmp(mom, ref, (order + 1u) * sizeof(double)) != 0
                    || memcmp(&lz, &lz_ref, sizeof lz) != 0)
                    ++by_order;
            }
            static const int teams[2] = { 3, 8 };
            for (int t = 0; t < 2; ++t) {
                double mom[HIGH + 1u], lz = 0.0;
                beam_model_set_threads(teams[t]);
                if (jet_sweep(m, L, qs[qi], HIGH, mom, &lz) != BEAM_OK
                    || memcmp(mom, ref, sizeof ref) != 0
                    || memcmp(&lz, &lz_ref, sizeof lz) != 0)
                    ++by_threads;
            }
        }
        beam_model_destroy(m);
    }
    beam_model_set_threads(threads_before);
    ASSERT_MSG(models[0] && models[1], "model did not build");
    ASSERT_MSG(compared >= 60u, "too few jets were compared");
    ASSERT_MSG(by_order == 0, "a jet's lower moments changed with the order "
                              "the sweep carried");
    ASSERT_MSG(by_threads == 0, "a jet changed with the thread count");
    PASS();
}

/**
 * Every answer built on remembered jets is the answer computed cold.
 *
 * The calls are made twice over on one warm model, in two orders, so that
 * each is answered both from jets another call left -- including a lower
 * order from a higher one, and a higher one after a lower -- and from its
 * own.
 */
static void test_every_answer_is_the_one_computed_with_nothing_remembered(void) {
    beam_model_set_memory_budget(0);
    static const uint32_t ORDERS[2][N_CALLS] = {
        { 3, 8, 0, 2, 4, 9, 5, 6, 7, 1 },   /* the highest order, many first */
        { 6, 7, 1, 0, 9, 2, 5, 4, 8, 3 },   /* the lowest, one order first   */
    };
    uint32_t wrong = 0;
    for (int kind = 0; kind < 2; ++kind) {
        BeamModel *m = kind == 0 ? build_aa() : build_nt();
        ASSERT_MSG(m != NULL, "model did not build");
        ASSERT_MSG(m->n_len_slots <= SLOTS, "the answers are sized too small");
        Answers *cold = (Answers *)malloc(sizeof *cold);
        Answers *warm = (Answers *)malloc(sizeof *warm);
        ASSERT_MSG(cold && warm, "allocation");
        const bool cold_ok = cold_answers(m, cold);
        for (int pass = 0; pass < 2 && cold_ok; ++pass) {
            beam_live_cache_drop(m);
            for (int round = 0; round < 2; ++round) {
                memset(warm, 0, sizeof *warm);
                bool ok = true;
                for (uint32_t k = 0; k < N_CALLS; ++k)
                    ok = CALLS[ORDERS[pass][k]].call(m, warm) && ok;
                if (!ok || memcmp(cold, warm, sizeof *cold) != 0) {
                    printf("    %s, order %d, round %d: ok=%d [%s]\n",
                           kind == 0 ? "amino acids" : "nucleotides", pass,
                           round, ok, ok ? "answers differ" : beam_error_message());
                    ++wrong;
                }
            }
        }
        free(cold); free(warm);
        beam_model_destroy(m);
        ASSERT_MSG(cold_ok, "a cold call failed");
    }
    ASSERT_MSG(wrong == 0, "an answer built on remembered jets is not the one "
                           "computed with nothing remembered");
    PASS();
}

/**
 * What is remembered is answered without a sweep.
 *
 * The budget is set one byte below what a single jet sweep needs, so nothing
 * that sweeps can run -- which is asserted, at a tilt the model has not seen.
 * A tilt it has seen still answers, with the same bits, and so does a call of
 * a lower order than the one remembered.
 */
static void test_a_remembered_jet_is_answered_without_a_sweep(void) {
    BeamModel *m = build_aa();
    ASSERT_MSG(m != NULL, "model did not build");
    beam_model_set_memory_budget(0);

    double first[3] = {0}, again[3] = {0}, other[3] = {0};
    double high[HIGH + 1u];
    const BeamError e_first = beam_model_surprisal_tilt(m, 0.4, &first[0],
                                                       &first[1], &first[2]);
    /* Remembered at a high order, at another tilt, by another analytic. */
    const BeamError e_high = beam_model_surprisal_moments(m, 1.7, HIGH, high);
    double cold_low[3] = {0};
    beam_model_set_memory_budget(0);
    BeamModel *fresh = build_aa();
    const BeamError e_cold = fresh
        ? beam_model_surprisal_tilt(fresh, 1.7, &cold_low[0], &cold_low[1],
                                    &cold_low[2])
        : BEAM_ERR_ALLOC;
    if (fresh) beam_model_destroy(fresh);

    beam_model_set_memory_budget(no_sweep_fits(m));
    const BeamError e_again = beam_model_surprisal_tilt(m, 0.4, &again[0],
                                                       &again[1], &again[2]);
    double low[3] = {0};
    const BeamError e_low = beam_model_surprisal_tilt(m, 1.7, &low[0], &low[1],
                                                     &low[2]);
    const BeamError e_other = beam_model_surprisal_tilt(m, 0.9, &other[0],
                                                       &other[1], &other[2]);
    beam_model_set_memory_budget(0);
    beam_model_destroy(m);

    ASSERT_MSG(e_first == BEAM_OK && e_high == BEAM_OK && e_cold == BEAM_OK,
               "a call failed under the shipped budget");
    ASSERT_MSG(e_other == BEAM_ERR_BUDGET,
               "a tilt the model had not swept was answered under a budget no "
               "sweep fits in, so the budget is not stopping sweeps and this "
               "proves nothing");
    ASSERT_MSG(e_again == BEAM_OK,
               "a tilt the model had already swept was swept again");
    ASSERT_MSG(memcmp(first, again, sizeof first) == 0,
               "the remembered answer is not the first one");
    ASSERT_MSG(e_low == BEAM_OK,
               "a jet remembered at a higher order was swept again for a "
               "lower one");
    ASSERT_MSG(memcmp(low, cold_low, sizeof low) == 0,
               "the answer taken from a higher-order jet is not the one "
               "computed cold");
    PASS();
}

/**
 * The length weights of a tilt are answered without a sweep too.
 *
 * After the moments at a tilt, the Mellin transform there, the cumulants and
 * the per-length moments all answer under a budget no sweep fits in: the
 * first is the sum of the weights the moments mixed their lengths by, and
 * the other two need those weights and the jets, both remembered. Asked for
 * several orders at once, the transform sweeps only the orders it does not
 * hold, so a call whose orders are all held answers and one with a new order
 * among them is refused.
 */
static void test_remembered_length_weights_are_answered_without_a_sweep(void) {
    BeamModel *m = build_aa();
    BeamModel *fresh = build_aa();
    ASSERT_MSG(m != NULL && fresh != NULL, "model did not build");
    ASSERT_MSG(m->n_len_slots <= SLOTS, "the answers are sized too small");
    beam_model_set_memory_budget(0);

    static const double held[2] = { 1.7, 0.4 }, mixed[2] = { 1.7, 0.9 };
    double mom[5], cold_cum[4], cold_len[SLOTS * 5u], cold_mellin[2];
    double cum[4], len[SLOTS * 5u], mellin[2], v[2], one = 0.0;
    memset(cold_len, 0, sizeof cold_len);
    memset(len, 0, sizeof len);
    bool ok = beam_model_surprisal_moments(m, 1.7, 4u, mom) == BEAM_OK
           && beam_model_log_mellin(m, 0.4, &one) == BEAM_OK;
    ok = ok && beam_model_surprisal_cumulants(fresh, 1.7, 4u, cold_cum) == BEAM_OK
            && beam_model_length_derivatives(fresh, 1.7, 4u, cold_len) == BEAM_OK
            && beam_model_log_mellin_many(fresh, held, 2u, cold_mellin) == BEAM_OK;
    beam_model_destroy(fresh);
    const uint32_t kept = beam_live_cache_mellin_entries(m);

    beam_model_set_memory_budget(no_sweep_fits(m));
    const BeamError e_cum = beam_model_surprisal_cumulants(m, 1.7, 4u, cum);
    const BeamError e_len = beam_model_length_derivatives(m, 1.7, 4u, len);
    const BeamError e_held = beam_model_log_mellin_many(m, held, 2u, mellin);
    const BeamError e_mixed = beam_model_log_mellin_many(m, mixed, 2u, v);
    const BeamError e_new = beam_model_log_mellin(m, 0.9, &v[0]);
    beam_model_set_memory_budget(0);
    beam_model_destroy(m);

    ASSERT_MSG(ok, "a call failed under the shipped budget");
    ASSERT_MSG(e_new == BEAM_ERR_BUDGET && e_mixed == BEAM_ERR_BUDGET,
               "an order the model had not swept was answered under a budget "
               "no sweep fits in, so the budget is not stopping sweeps and "
               "this proves nothing");
    ASSERT_MSG(kept == 2u, "the length weights of the two tilts asked about "
                           "were not both kept");
    ASSERT_MSG(e_held == BEAM_OK,
               "orders the model had already swept were swept again");
    ASSERT_MSG(memcmp(mellin, cold_mellin, sizeof mellin) == 0,
               "a transform read from remembered weights is not the cold one");
    ASSERT_MSG(e_cum == BEAM_OK && e_len == BEAM_OK,
               "the cumulants or the per-length moments swept again at a tilt "
               "whose jets and length weights were both remembered");
    ASSERT_MSG(memcmp(cum, cold_cum, sizeof cum) == 0
               && memcmp(len, cold_len, sizeof len) == 0,
               "an answer mixed by remembered weights is not the cold one");
    PASS();
}

/**
 * A model that changes forgets its jets.
 *
 * The same sequences added in two steps, with every analytic run in between,
 * must give what they give added in one step and never asked anything.
 */
static void test_a_changed_model_forgets_its_jets(void) {
    beam_model_set_memory_budget(0);
    BeamModel *whole = build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA);
    BeamModel *grown = build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA / 2u);
    ASSERT_MSG(whole && grown, "model did not build");
    Answers *before = (Answers *)malloc(sizeof *before);
    Answers *after  = (Answers *)malloc(sizeof *after);
    Answers *want   = (Answers *)malloc(sizeof *want);
    ASSERT_MSG(before && after && want, "allocation");
    memset(before, 0, sizeof *before);
    memset(after, 0, sizeof *after);
    memset(want, 0, sizeof *want);

    bool ok = true;
    for (uint32_t k = 0; k < N_CALLS; ++k) ok = CALLS[k].call(grown, before) && ok;
    const uint32_t held = beam_live_cache_jet_entries(grown);
    const uint32_t weights = beam_live_cache_mellin_entries(grown);
    ok = beam_model_observe(grown, AA + N_AA / 2u, NULL, N_AA / 2u) == BEAM_OK
      && beam_model_finalize(grown) == BEAM_OK && ok;
    const uint32_t held_after = beam_live_cache_jet_entries(grown)
                              + beam_live_cache_mellin_entries(grown);
    for (uint32_t k = 0; k < N_CALLS; ++k) {
        ok = CALLS[k].call(grown, after) && ok;
        ok = CALLS[k].call(whole, want) && ok;
    }
    const bool moved = memcmp(before, after, sizeof *before) != 0;
    const bool same = memcmp(after, want, sizeof *after) == 0;
    free(before); free(after); free(want);
    beam_model_destroy(whole);
    beam_model_destroy(grown);

    ASSERT_MSG(ok, "a call failed");
    ASSERT_MSG(held > 0u && weights > 0u,
               "nothing was remembered, so there was nothing to forget and "
               "this proves nothing");
    ASSERT_MSG(held_after == 0u, "a model that changed kept jets or length "
                                 "weights of the model it was");
    ASSERT_MSG(moved, "the added sequences changed no answer, so a stale jet "
                      "would not have shown");
    ASSERT_MSG(same, "after a change the answers are not those of the model "
                     "built in one step");
    PASS();
}

/**
 * The memory is bounded, and what falls out of it is still answered rightly.
 *
 * A saddlepoint solve asks for a new tilt at every step, so the tilts a
 * model is asked about are unbounded where the jets it keeps are not.
 */
static void test_the_jets_a_model_keeps_are_bounded(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa();
    ASSERT_MSG(m != NULL, "model did not build");
    enum { ASKED = 3 * BEAM_JET_MEMO_ENTRIES };
    double first[3] = {0}, again[3] = {0}, v[3];
    bool ok = beam_model_surprisal_tilt(m, 0.5, &first[0], &first[1],
                                        &first[2]) == BEAM_OK;
    const uint64_t bytes_one = beam_live_cache_bytes(m);
    uint32_t most = 0;
    for (int k = 1; k < ASKED && ok; ++k) {
        ok = beam_model_surprisal_tilt(m, 0.5 + 0.01 * k, &v[0], &v[1], &v[2])
             == BEAM_OK;
        const uint32_t held = beam_live_cache_jet_entries(m);
        if (held > most) most = held;
    }
    const uint64_t bytes_all = beam_live_cache_bytes(m);
    /* Under a budget no sweep fits in, the tilt asked last is still answered
     * and the one asked first, long since pushed out, is not. */
    beam_model_set_memory_budget(no_sweep_fits(m));
    const BeamError e_newest = beam_model_surprisal_tilt(
        m, 0.5 + 0.01 * (ASKED - 1), &v[0], &v[1], &v[2]);
    const BeamError e_oldest = beam_model_surprisal_tilt(
        m, 0.5, &again[0], &again[1], &again[2]);
    beam_model_set_memory_budget(0);
    ok = ok && beam_model_surprisal_tilt(m, 0.5, &again[0], &again[1],
                                         &again[2]) == BEAM_OK;
    const uint64_t per_entry = (uint64_t)m->n_len_slots
                             * (4u * sizeof(double) + 1u);
    /* The same of the length weights, which have their own room. */
    uint32_t most_weights = 0;
    for (int k = 0; k < ASKED && ok; ++k) {
        ok = beam_model_log_mellin(m, 0.5 + 0.01 * k, &v[0]) == BEAM_OK;
        const uint32_t held = beam_live_cache_mellin_entries(m);
        if (held > most_weights) most_weights = held;
    }
    beam_model_set_memory_budget(no_sweep_fits(m));
    const BeamError w_newest = beam_model_log_mellin(
        m, 0.5 + 0.01 * (ASKED - 1), &v[0]);
    const BeamError w_oldest = beam_model_log_mellin(m, 0.5, &v[1]);
    beam_model_set_memory_budget(0);
    beam_model_destroy(m);

    ASSERT_MSG(ok, "a call failed");
    ASSERT_MSG(most == BEAM_JET_MEMO_ENTRIES,
               "the model did not keep exactly as many tilts as it has room "
               "for");
    ASSERT_MSG(bytes_all - bytes_one
               <= (uint64_t)(BEAM_JET_MEMO_ENTRIES - 1u) * per_entry,
               "the cache grew by more than the jets it has room for");
    ASSERT_MSG(e_newest == BEAM_OK,
               "the tilt asked about last was not kept");
    ASSERT_MSG(e_oldest == BEAM_ERR_BUDGET,
               "the tilt asked about first was still kept after three times "
               "as many as there is room for");
    ASSERT_MSG(memcmp(first, again, sizeof first) == 0,
               "a tilt swept again after it was forgotten gave another answer");
    ASSERT_MSG(most_weights == BEAM_JET_MEMO_ENTRIES,
               "the model did not keep exactly as many tilts' length weights "
               "as it has room for");
    ASSERT_MSG(w_newest == BEAM_OK && w_oldest == BEAM_ERR_BUDGET,
               "the length weights kept are not those of the tilts asked "
               "about last");
    PASS();
}

/**
 * A tilt remembered for some lengths is completed, not trusted for the rest.
 *
 * Two analytics need not want the same lengths, so an entry can hold some
 * and not others. Here the jets of every other length are remembered by
 * hand, and the slots of the lengths in between are filled with a value no
 * sweep returns: an answer that read one of them would show it.
 */
static void test_a_tilt_remembered_for_some_lengths_is_completed(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa();
    ASSERT_MSG(m != NULL, "model did not build");
    const uint32_t n = m->n_len_slots;
    double cold[3] = {0}, part[3] = {0}, whole[3] = {0};
    const BeamError e_cold = beam_model_surprisal_tilt(m, 0.4, &cold[0],
                                                      &cold[1], &cold[2]);
    beam_live_cache_drop(m);

    double  *jets = (double *)malloc((size_t)n * 3u * sizeof(double));
    double  *lz   = (double *)malloc((size_t)n * sizeof(double));
    uint8_t *have = (uint8_t *)calloc(n, 1u);
    ASSERT_MSG(jets && lz && have, "allocation");
    for (uint32_t i = 0; i < n * 3u; ++i) jets[i] = 12345.0;
    for (uint32_t L = 0; L < n; ++L) lz[L] = 12345.0;
    uint32_t given = 0, withheld = 0;
    bool swept = true;
    for (uint32_t L = 1; L < n; ++L) {
        if (!beam_length_live(m, L)) continue;
        if (L % 2u) { ++withheld; continue; }
        swept = jet_sweep(m, L, 0.4, 2u, jets + (size_t)L * 3u, &lz[L])
                == BEAM_OK && swept;
        have[L] = 1u;
        ++given;
    }
    beam_live_cache_jets_publish(m, 0.4, 2u, jets, lz, have);
    free(jets); free(lz); free(have);

    const BeamError e_part = beam_model_surprisal_tilt(m, 0.4, &part[0],
                                                      &part[1], &part[2]);
    /* And now it holds every length, so it answers without a sweep. */
    beam_model_set_memory_budget(no_sweep_fits(m));
    const BeamError e_whole = beam_model_surprisal_tilt(m, 0.4, &whole[0],
                                                       &whole[1], &whole[2]);
    beam_model_set_memory_budget(0);
    const uint32_t entries = beam_live_cache_jet_entries(m);
    beam_model_destroy(m);

    ASSERT_MSG(e_cold == BEAM_OK && swept, "a cold call failed");
    ASSERT_MSG(given > 0u && withheld > 0u,
               "the lengths were not split, so this proves nothing");
    ASSERT_MSG(e_part == BEAM_OK, beam_error_message());
    ASSERT_MSG(memcmp(part, cold, sizeof cold) == 0,
               "an answer completed from a partly remembered tilt is not the "
               "cold one");
    ASSERT_MSG(e_whole == BEAM_OK && memcmp(whole, cold, sizeof cold) == 0,
               "the lengths swept to complete a tilt were not remembered");
    ASSERT_MSG(entries == 1u, "one tilt at one order was kept as more than "
                              "one entry");
    PASS();
}

/**
 * Readers on several threads may ask at once.
 *
 * Each thread asks for the same tilts on the same model, so they race to
 * remember the same jets. Every one of them must get the cold answer, and
 * the race detector runs this suite.
 */
static void test_readers_on_several_threads_get_the_same_answers(void) {
    beam_model_set_memory_budget(0);
    BeamModel *m = build_aa();
    ASSERT_MSG(m != NULL, "model did not build");
    Answers *cold = (Answers *)malloc(sizeof *cold);
    ASSERT_MSG(cold != NULL, "allocation");
    const bool cold_ok = cold_answers(m, cold);

    enum { READERS = 4 };
    Answers *got = (Answers *)calloc(READERS, sizeof *got);
    ASSERT_MSG(got != NULL, "allocation");
    bool ok[READERS] = { false, false, false, false };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 1) num_threads(READERS)
#endif
    for (int r = 0; r < READERS; ++r) {
        bool mine = true;
        for (uint32_t k = 0; k < N_CALLS; ++k)
            mine = CALLS[(k + (uint32_t)r) % N_CALLS].call(m, &got[r]) && mine;
        ok[r] = mine;
    }
    uint32_t wrong = 0;
    for (int r = 0; r < READERS; ++r)
        if (!ok[r] || memcmp(&got[r], cold, sizeof *cold) != 0) ++wrong;
    free(got); free(cold);
    beam_model_destroy(m);

    ASSERT_MSG(cold_ok, "a cold call failed");
    ASSERT_MSG(wrong == 0, "a reader racing others to remember a jet got "
                           "another answer than the cold one");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("the jets a model remembers\n");
    RUN_TEST(test_a_jet_does_not_depend_on_the_order_carried_or_the_threads);
    RUN_TEST(test_every_answer_is_the_one_computed_with_nothing_remembered);
    RUN_TEST(test_a_remembered_jet_is_answered_without_a_sweep);
    RUN_TEST(test_remembered_length_weights_are_answered_without_a_sweep);
    RUN_TEST(test_a_changed_model_forgets_its_jets);
    RUN_TEST(test_the_jets_a_model_keeps_are_bounded);
    RUN_TEST(test_a_tilt_remembered_for_some_lengths_is_completed);
    RUN_TEST(test_readers_on_several_threads_get_the_same_answers);
    return beam_test_finish();
}
