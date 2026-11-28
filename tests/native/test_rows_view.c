/**
 * @file test_rows_view.c
 * @brief A reader sweeps through the rows' homes, and reads the same rows.
 *
 * `beam_rows_view` hands a whole-model analytic a shallow copy of the model
 * that carries the homes of every top row, so that a lookup is one load
 * where it was a walk down the hierarchy. The homes are held by the model's
 * cache. It exists to be faster and for no other reason, so two things are
 * pinned here.
 *
 * That it is not different. With the memory budget set so the cache has no
 * room for the homes, every analytic reads through the model as it always
 * did; with room, through the view. The two must agree to the bit, and the
 * test asserts which of the two paths each run took, so that it cannot pass
 * by comparing a path with itself.
 *
 * That nothing is owned twice or by the wrong party. A view borrows what the
 * cache holds: dropping the view's scratch must not free it, the model itself
 * must never be written, the live sets a reader builds through a view must
 * land in the model's cache and not in one the view grew for itself, readers
 * that arrive together must end up sharing one copy, and anything that
 * changes the tables must take the homes with it. Several of these are
 * double frees or leaks when wrong, which a plain allocator may let pass;
 * the file is meant to be run under `-fsanitize=address` as well.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"
#include "beam/rng.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/memory.h"

#include "test_utils.h"

#define N_AA 14
static const char *AA[N_AA] = {
    "CASSF",   "CASSY",   "CAGSF",  "CGSSF",   "CASSL",  "CTSSF",  "CASSQ",
    "CASSFGH", "CASSYWM", "CAGSFK", "CGSSFPD", "CASSLN", "CTSSFR", "CASSQEV",
};
#define N_NT 3
static const char *NT[N_NT] = { "ACGTACGGTCA", "ACGTTTGACCAGT", "GGCATCA" };

#define AA_ORDER 3u
#define AA_MAXLEN 12u
/* The model the answers are compared on. Order 2, and longer: the budget
 * that leaves the cache no room is four times the homes, which grow with
 * the length, and the sweeps still have to fit under it. At order 3 and
 * length 12 they do not -- sampling is refused -- and the test would be
 * comparing an error with an answer. */
#define AA_SMALL_ORDER 2u
#define AA_SMALL_MAXLEN 24u
#define NT_ORDER 4u
#define NT_MAXLEN 13u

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

static BeamModel *build_aa(bool sparse) {
    return build(BEAM_ALPHABET_AA, AA_ORDER, AA_MAXLEN, sparse, AA, N_AA);
}

static BeamModel *build_aa_small(void) {
    return build(BEAM_ALPHABET_AA, AA_SMALL_ORDER, AA_SMALL_MAXLEN, true,
                 AA, N_AA);
}

static BeamModel *build_nt(void) {
    return build(BEAM_ALPHABET_NT, NT_ORDER, NT_MAXLEN, true, NT, N_NT);
}

/* Everything the converted analytics return, laid out to be compared with
 * memcmp: the bits, not the values. */
#define N_DRAWS 48u
#define DRAW_BYTES (N_DRAWS * 32u)
typedef struct {
    double entropy, hill_0, hill_half, hill_2, s_min, s_max, paths;
    char draws[DRAW_BYTES];
    uint32_t draw_len[N_DRAWS];
} Answers;

static bool answers(const BeamModel *m, Answers *a) {
    memset(a, 0, sizeof *a);
    if (m->max_len + 1u > 32u) return false;
    BeamRng rng;
    beam_rng_seed(&rng, 20261123u);
    if (beam_model_entropy(m, &a->entropy) != BEAM_OK) return false;
    if (beam_model_hill_number(m, 0.0, &a->hill_0) != BEAM_OK) return false;
    if (beam_model_hill_number(m, 0.5, &a->hill_half) != BEAM_OK) return false;
    if (beam_model_hill_number(m, 2.0, &a->hill_2) != BEAM_OK) return false;
    if (beam_model_surprisal_range(m, &a->s_min, &a->s_max) != BEAM_OK)
        return false;
    a->paths = beam_model_path_count_total(m);
    if (beam_model_sample(m, N_DRAWS, 0u, &rng, a->draws, a->draw_len)
        != BEAM_OK)
        return false;
    return isfinite(a->entropy) && a->hill_2 > 0.0 && a->paths > 0.0;
}

/* The largest budget under which the cache has no room for `m`'s homes: its
 * bound is a quarter of the budget. */
static uint64_t budget_without_room(const BeamModel *m) {
    return 4u * beam_row_home_bytes(m) - 4u;
}

/**
 * The first whole-model analytic leaves the homes in the model's cache.
 *
 * And leaves the model alone: `row_home` on the model itself stays NULL, the
 * bytes are in the cache's own count, and the live sets that analytic built
 * while reading through its view are in the MODEL's cache. That last one is
 * the check on the order `beam_rows_view` works in -- a view copied before
 * the cache exists would grow a cache of its own, which nothing would ever
 * find again or free.
 */
static void test_an_analytic_leaves_the_homes_in_the_cache(void) {
    BeamModel *m = build_aa(true);
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "homes held before any reader");
    ASSERT_MSG(beam_live_cache_bytes(m) == 0u, "bytes held before any reader");

    double h = 0.0;
    ASSERT_MSG(beam_model_entropy(m, &h) == BEAM_OK, "entropy");
    ASSERT_MSG(beam_live_cache_holds_homes(m), "the analytic cached no homes");
    ASSERT_MSG(m->row_home[BEAM_FWD] == NULL && m->row_home[BEAM_BWD] == NULL,
               "the model itself was written");
    ASSERT_MSG(beam_live_cache_entries(m) > 0u,
               "the live sets did not land in the model's cache");
    ASSERT_MSG(beam_live_cache_bytes(m) > beam_row_home_bytes(m),
               "the cache does not count the homes it holds");

    beam_live_cache_drop(m);
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "drop left the homes");
    ASSERT_MSG(beam_live_cache_bytes(m) == 0u, "drop left bytes behind");
    beam_live_cache_drop(m);                         /* twice is safe */
    beam_model_destroy(m);
    PASS();
}

/**
 * Every converted analytic returns the bits it returns without the homes.
 *
 * The reference is the same library with the cache given no room, which is
 * the path every one of these took before. Each run asserts which path it
 * was on.
 */
static void test_every_answer_is_the_one_read_without_them(void) {
    const uint64_t budget = beam_model_memory_budget();
    static const char *const kinds[2] = { "amino acid", "nucleotide" };
    for (int kind = 0; kind < 2; ++kind) {
        BeamModel *m = kind == 0 ? build_aa_small() : build_nt();
        ASSERT_MSG(m != NULL, "model did not build");
        Answers *walked = (Answers *)malloc(sizeof(Answers));
        Answers *homed  = (Answers *)malloc(sizeof(Answers));
        ASSERT_MSG(walked && homed, "allocation");

        beam_model_set_memory_budget(budget_without_room(m));
        const bool ok_walked = answers(m, walked);
        const bool held_walked = beam_live_cache_holds_homes(m);
        beam_model_set_memory_budget(budget);
        beam_live_cache_drop(m);

        const bool ok_homed = answers(m, homed);
        const bool held_homed = beam_live_cache_holds_homes(m);

        const bool same = memcmp(walked, homed, sizeof(Answers)) == 0;
        if (!ok_walked || !ok_homed || held_walked || !held_homed || !same) {
            printf("FAIL: %s: walked ok=%d held=%d, homed ok=%d held=%d, "
                   "same=%d (entropy %a vs %a) [%s]\n", kinds[kind],
                   ok_walked, held_walked, ok_homed, held_homed, same,
                   walked->entropy, homed->entropy, beam_error_message());
            fail_count++;
            free(walked); free(homed);
            beam_model_destroy(m);
            return;
        }
        free(walked); free(homed);
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * Without room the reader is handed the model itself, and nothing is kept.
 *
 * Not an error: a model too large for its cache is read as it always was.
 * The bound is exact, which the second half checks from the other side --
 * four bytes more of budget is one more of bound, and then the homes fit.
 */
static void test_without_room_the_model_is_read_as_it_is(void) {
    const uint64_t budget = beam_model_memory_budget();
    BeamModel *m = build_aa(true);
    ASSERT_MSG(m != NULL, "model did not build");

    beam_model_set_memory_budget(budget_without_room(m));
    BeamModel view;
    const BeamModel *r = beam_rows_view(m, &view);
    const bool held = beam_live_cache_holds_homes(m);
    const uint64_t bytes = beam_live_cache_bytes(m);
    beam_model_set_memory_budget(budget);

    ASSERT_MSG(r == m, "a view was made with no room for its homes");
    ASSERT_MSG(!held && bytes == 0u, "homes were built with no room for them");

    /* One byte more of bound, and they fit. */
    beam_model_set_memory_budget(budget_without_room(m) + 4u);
    r = beam_rows_view(m, &view);
    const bool held_now = beam_live_cache_holds_homes(m);
    beam_model_set_memory_budget(budget);
    ASSERT_MSG(r == &view && held_now, "the homes fit and were not held");
    beam_model_destroy(m);
    PASS();
}

/**
 * A view borrows. Dropping its scratch frees nothing the cache holds.
 *
 * `beam_row_scratch_drop` is what finalize, tempering and the by-layer
 * partition call on the copies THEY install homes on, where the homes are
 * the copy's own. Called on a view it must only let go. The cache's arrays
 * are then compared, entry for entry, with homes resolved afresh: freed
 * memory would not survive that, and the comparison is also the check that
 * what the cache published is what the walk finds.
 */
static void test_a_view_borrows_what_the_cache_holds(void) {
    BeamModel *m = build_aa(true);
    ASSERT_MSG(m != NULL, "model did not build");

    BeamModel view;
    const BeamModel *r = beam_rows_view(m, &view);
    ASSERT_MSG(r == &view, "no view was made");
    ASSERT_MSG(view.row_home_borrowed, "the view does not know it borrows");
    ASSERT_MSG(view.live_cache == m->live_cache && m->live_cache != NULL,
               "the view does not share the model's cache");
    const uint32_t *held[BEAM_DIRS] = { view.row_home[0], view.row_home[1] };
    ASSERT_MSG(held[BEAM_FWD] && held[BEAM_BWD], "the view carries no homes");

    /* A view of a view is the view: it already carries them. */
    BeamModel again;
    ASSERT_MSG(beam_rows_view(&view, &again) == &view,
               "a view that carries homes was copied again");

    /* A second reader is handed the same arrays. */
    BeamModel other;
    ASSERT_MSG(beam_rows_view(m, &other) == &other
               && other.row_home[BEAM_FWD] == held[BEAM_FWD]
               && other.row_home[BEAM_BWD] == held[BEAM_BWD],
               "a second reader was not handed the cached homes");

    /* The scratch a by-length driver installs beside borrowed homes is its
     * own; the homes are not. */
    BeamModel scratch = view;
    (void)beam_row_scratch_install(&scratch, 0u);
    ASSERT_MSG(scratch.row_home[BEAM_FWD] == held[BEAM_FWD],
               "installing scratch replaced borrowed homes");
    beam_row_scratch_drop(&scratch);
    ASSERT_MSG(scratch.row_home[BEAM_FWD] == NULL, "drop left the pointer");

    BeamModel own = *m;
    ASSERT_MSG(own.row_home[BEAM_FWD] == NULL, "the model itself was written");
    ASSERT_MSG(beam_row_home_install(&own), "homes did not install");
    const size_t n = (size_t)m->max_len * m->n_ctx * sizeof(uint32_t);
    const bool same = memcmp(own.row_home[BEAM_FWD], held[BEAM_FWD], n) == 0
                   && memcmp(own.row_home[BEAM_BWD], held[BEAM_BWD], n) == 0;
    beam_row_home_drop(&own);
    ASSERT_MSG(same, "the cached homes are not the ones the walk resolves");
    ASSERT_MSG(beam_live_cache_holds_homes(m), "the cache lost its homes");
    beam_model_destroy(m);
    PASS();
}

/** A dense model has no hierarchy to walk, so there is nothing to carry. */
static void test_a_dense_model_is_read_as_it_is(void) {
    BeamModel *m = build_aa(false);
    ASSERT_MSG(m != NULL, "model did not build");
    BeamModel view;
    ASSERT_MSG(beam_rows_view(m, &view) == m, "a dense model was given a view");
    double h = 0.0;
    ASSERT_MSG(beam_model_entropy(m, &h) == BEAM_OK, "entropy");
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "a dense model cached homes");
    beam_model_destroy(m);
    PASS();
}

/**
 * Whatever changes the tables takes the homes with it.
 *
 * They name slots in the finalized tables, so homes that outlived a
 * re-finalize would point every lookup at rows of a model that is gone. The
 * answers after the change are compared with a model built from the same
 * sequences in one go.
 */
static void test_changing_the_tables_drops_the_homes(void) {
    BeamModel *m = build(BEAM_ALPHABET_AA, AA_SMALL_ORDER, AA_SMALL_MAXLEN,
                         true, AA, 7u);
    BeamModel *ref = build_aa_small();
    ASSERT_MSG(m && ref, "models did not build");
    Answers *a = (Answers *)malloc(sizeof(Answers));
    Answers *b = (Answers *)malloc(sizeof(Answers));
    ASSERT_MSG(a && b, "allocation");

    ASSERT_MSG(answers(m, a), "answers before");
    ASSERT_MSG(beam_live_cache_holds_homes(m), "no homes to drop");
    ASSERT_MSG(beam_model_observe(m, AA + 7, NULL, N_AA - 7u) == BEAM_OK,
               "observe");
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "observe left the homes");
    ASSERT_MSG(beam_model_finalize(m) == BEAM_OK, "refinalize");
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "finalize brought homes back");

    ASSERT_MSG(answers(m, a) && answers(ref, b), "answers after");
    ASSERT_MSG(beam_live_cache_holds_homes(m), "the homes were not rebuilt");
    const bool same = memcmp(a, b, sizeof(Answers)) == 0;
    free(a); free(b);
    beam_model_destroy(m);
    beam_model_destroy(ref);
    ASSERT_MSG(same, "after a re-finalize the answers are not a fresh build's");
    PASS();
}

/**
 * Readers that arrive together end up sharing one copy.
 *
 * Each may resolve the homes for itself; one publishes and the rest free
 * theirs and take the winner's. So every view names the same two arrays and
 * the cache has counted them once.
 */
static void test_readers_arriving_together_share_one_copy(void) {
    enum { READERS = 8 };
    for (int round = 0; round < 6; ++round) {
        BeamModel *m = build_nt();
        ASSERT_MSG(m != NULL, "model did not build");
        const uint32_t *seen[READERS][BEAM_DIRS];
        memset(seen, 0, sizeof seen);
#ifdef _OPENMP
        #pragma omp parallel num_threads(READERS)
#endif
        {
#ifdef _OPENMP
            #pragma omp for schedule(static, 1)
#endif
            for (int t = 0; t < READERS; ++t) {
                BeamModel view;
                const BeamModel *r = beam_rows_view(m, &view);
                seen[t][BEAM_FWD] = r->row_home[BEAM_FWD];
                seen[t][BEAM_BWD] = r->row_home[BEAM_BWD];
            }
        }
        bool one = seen[0][BEAM_FWD] != NULL && seen[0][BEAM_BWD] != NULL;
        for (int t = 1; t < READERS; ++t)
            one = one && seen[t][BEAM_FWD] == seen[0][BEAM_FWD]
                      && seen[t][BEAM_BWD] == seen[0][BEAM_BWD];
        const uint64_t bytes = beam_live_cache_bytes(m);
        const uint64_t want = beam_row_home_bytes(m);
        beam_model_destroy(m);
        ASSERT_MSG(one, "readers were handed different homes");
        ASSERT_MSG(bytes == want, "the homes were not counted exactly once");
    }
    PASS();
}

/**
 * A few draws do not resolve the homes, many do, and both read what is held.
 *
 * Resolving them costs about what four full-length sweeps save, so sampling
 * does it only when its backward passes add up to that. One draw is one
 * pass: on a cold model it must leave the cache without homes, or the
 * cheapest call in the library pays for every row of the model. Once an
 * earlier reader has left them there the same draw reads through them, and
 * gives the same sequence.
 *
 * The model has one sequence of every length from 4 to 13, so that a few
 * hundred draws land on lengths adding up to well past the threshold.
 */
static void test_a_short_draw_does_not_pay_for_the_homes(void) {
    static const char *SPREAD[10] = {
        "ACGT", "ACGTA", "ACGTAC", "GGCATCA", "ACGTACGG", "TTGACCAGT",
        "ACGTACGGTC", "ACGTACGGTCA", "GGCATCATTGAC", "ACGTTTGACCAGT",
    };
    enum { MANY = 600 };
    BeamModel *m = build(BEAM_ALPHABET_NT, NT_ORDER, NT_MAXLEN, true,
                         SPREAD, 10u);
    ASSERT_MSG(m != NULL, "model did not build");
    char one_cold[NT_MAXLEN + 1u], one_held[NT_MAXLEN + 1u];
    char *many = (char *)malloc((size_t)MANY * (NT_MAXLEN + 1u));
    ASSERT_MSG(many != NULL, "allocation");
    BeamRng rng;

    beam_rng_seed(&rng, 7u);
    ASSERT_MSG(beam_model_sample(m, 1u, 0u, &rng, one_cold, NULL) == BEAM_OK,
               "one draw");
    const bool held_after_one = beam_live_cache_holds_homes(m);

    beam_rng_seed(&rng, 11u);
    ASSERT_MSG(beam_model_sample(m, MANY, 0u, &rng, many, NULL) == BEAM_OK,
               "many draws");
    const bool held_after_many = beam_live_cache_holds_homes(m);
    free(many);

    beam_rng_seed(&rng, 7u);
    ASSERT_MSG(beam_model_sample(m, 1u, 0u, &rng, one_held, NULL) == BEAM_OK,
               "one draw, homes held");
    const bool same = strcmp(one_cold, one_held) == 0;
    beam_model_destroy(m);

    ASSERT_MSG(!held_after_one, "one draw resolved every row of the model");
    ASSERT_MSG(held_after_many, "many draws did not resolve the homes");
    ASSERT_MSG(same, "a draw read through the homes is not the same draw");
    PASS();
}

/* ── The Mellin, tilt and moment analytics ───────────────────── */

/* The models the line sweep is compared on. The reference is read with the
 * budget too small for the homes, and the line sweep needs megabytes of
 * scratch on any model, so the homes have to be larger than a quarter of
 * that: a higher order and a longer maximum length than the models above.
 * Only the line is run on these; they are slow. */
static BeamModel *build_aa_long(void) {
    return build(BEAM_ALPHABET_AA, 3u, 48u, true, AA, N_AA);
}
static BeamModel *build_nt_long(void) {
    return build(BEAM_ALPHABET_NT, 6u, 31u, true, NT, N_NT);
}

/* What those analytics return, laid out to be compared with memcmp. Sized
 * for the comparison models: at most 49 length slots. */
#define MM_SLOTS 64u
#define MM_ORDER 3u
typedef struct {
    double mellin, many[3];
    double cx_re[2], cx_im[2], line_re[5], line_im[5];
    double tilt[3], moments[MM_ORDER + 1u];
    double by_length[MM_SLOTS * (MM_ORDER + 1u)];
    double marg[4][MM_SLOTS];
    double by_depth[MM_SLOTS], by_depth_constant;
    double accumulator_max;
} MellinAnswers;

/* One of them at a time, so a test can ask which resolved the homes. */
typedef bool (*MellinCall)(const BeamModel *m, MellinAnswers *a);

static bool call_mellin(const BeamModel *m, MellinAnswers *a) {
    return beam_model_log_mellin(m, 0.5, &a->mellin) == BEAM_OK;
}
static bool call_mellin_many(const BeamModel *m, MellinAnswers *a) {
    const double qs[3] = {0.25, 1.0, 2.5};
    return beam_model_log_mellin_many(m, qs, 3u, a->many) == BEAM_OK;
}
static bool call_mellin_complex(const BeamModel *m, MellinAnswers *a) {
    const double re[2] = {1.0, 0.75}, im[2] = {0.5, -1.25};
    return beam_model_log_mellin_complex(m, re, im, 2u, a->cx_re, a->cx_im)
           == BEAM_OK;
}
static bool call_mellin_line(const BeamModel *m, MellinAnswers *a) {
    return beam_model_log_mellin_line(m, 0.8, 0.0, 0.3, 5u, a->line_re,
                                      a->line_im) == BEAM_OK;
}
static bool call_tilt(const BeamModel *m, MellinAnswers *a) {
    return beam_model_surprisal_tilt(m, 1.5, &a->tilt[0], &a->tilt[1],
                                     &a->tilt[2]) == BEAM_OK;
}
static bool call_moments(const BeamModel *m, MellinAnswers *a) {
    return beam_model_surprisal_moments(m, 1.0, MM_ORDER, a->moments)
           == BEAM_OK;
}
static bool call_by_length(const BeamModel *m, MellinAnswers *a) {
    return beam_model_length_derivatives(m, 1.0, MM_ORDER, a->by_length)
           == BEAM_OK;
}
static bool call_marginals(const BeamModel *m, MellinAnswers *a) {
    return beam_model_length_marginals(m, a->marg[0], a->marg[1], a->marg[2],
                                       a->marg[3]) == BEAM_OK;
}
static bool call_by_depth(const BeamModel *m, MellinAnswers *a) {
    return beam_model_surprisal_by_depth(m, 1.0, a->by_depth,
                                         &a->by_depth_constant) == BEAM_OK;
}
static bool call_accumulator_max(const BeamModel *m, MellinAnswers *a) {
    a->accumulator_max = beam_model_accumulator_max(m);
    return a->accumulator_max > 0.0;
}

/* `long_model`: compared on the longer models, for the reason given there. */
static const struct { const char *name; MellinCall call; bool long_model; }
MELLIN_CALLS[] = {
    {"log_mellin", call_mellin, false},
    {"log_mellin_many", call_mellin_many, false},
    {"log_mellin_complex", call_mellin_complex, false},
    {"log_mellin_line", call_mellin_line, true},
    {"surprisal_tilt", call_tilt, false},
    {"surprisal_moments", call_moments, false},
    {"length_derivatives", call_by_length, false},
    {"length_marginals", call_marginals, false},
    {"surprisal_by_depth", call_by_depth, false},
    {"accumulator_max", call_accumulator_max, false},
};
#define N_MELLIN_CALLS (sizeof MELLIN_CALLS / sizeof MELLIN_CALLS[0])

/**
 * Each of them resolves the homes, and reads through them.
 *
 * They run one sweep per length over the same tables entropy reads, and
 * entropy has read through the homes since they were kept in the cache.
 * These did not: every row they read was found by walking the hierarchy.
 * Asked one at a time on a model whose cache is empty, each must leave the
 * homes behind it.
 */
static void test_the_mellin_and_moment_analytics_resolve_the_homes(void) {
    BeamModel *m = build_aa_small();
    ASSERT_MSG(m != NULL, "model did not build");
    ASSERT_MSG(m->n_len_slots <= MM_SLOTS, "the answers are sized too small");
    MellinAnswers *a = (MellinAnswers *)malloc(sizeof *a);
    ASSERT_MSG(a != NULL, "allocation");
    uint32_t without = 0;
    for (uint32_t k = 0; k < N_MELLIN_CALLS; ++k) {
        beam_live_cache_drop(m);
        memset(a, 0, sizeof *a);
        const bool ok = MELLIN_CALLS[k].call(m, a);
        const bool held = beam_live_cache_holds_homes(m);
        if (!ok || !held) {
            printf("    %s: ok=%d, homes held=%d [%s]\n", MELLIN_CALLS[k].name,
                   ok, held, ok ? "" : beam_error_message());
            without++;
        }
    }
    free(a);
    beam_model_destroy(m);
    ASSERT_MSG(without == 0, "an analytic did not resolve the homes");
    PASS();
}

/**
 * And returns the bits it returns without them.
 *
 * The reference is the same call with the cache given no room, which hands
 * the reader the model itself: the path each of these took before.
 */
static void test_the_mellin_and_moment_answers_are_the_ones_read_without_them(void) {
    const uint64_t budget = beam_model_memory_budget();
    static const char *const kinds[2] = { "amino acid", "nucleotide" };
    uint32_t wrong = 0;
    for (int kind = 0; kind < 2; ++kind) {
        BeamModel *small = kind == 0 ? build_aa_small() : build_nt();
        BeamModel *large = kind == 0 ? build_aa_long() : build_nt_long();
        ASSERT_MSG(small != NULL && large != NULL, "model did not build");
        ASSERT_MSG(large->n_len_slots <= MM_SLOTS && small->n_len_slots <= MM_SLOTS,
                   "the answers are sized too small");
        MellinAnswers *walked = (MellinAnswers *)malloc(sizeof *walked);
        MellinAnswers *homed  = (MellinAnswers *)malloc(sizeof *homed);
        ASSERT_MSG(walked && homed, "allocation");
        for (uint32_t k = 0; k < N_MELLIN_CALLS; ++k) {
            BeamModel *m = MELLIN_CALLS[k].long_model ? large : small;
            memset(walked, 0, sizeof *walked);
            memset(homed, 0, sizeof *homed);
            beam_live_cache_drop(m);
            beam_model_set_memory_budget(budget_without_room(m));
            const bool ok_walked = MELLIN_CALLS[k].call(m, walked);
            const bool held_walked = beam_live_cache_holds_homes(m);
            beam_model_set_memory_budget(budget);
            beam_live_cache_drop(m);
            const bool ok_homed = MELLIN_CALLS[k].call(m, homed);
            const bool held_homed = beam_live_cache_holds_homes(m);
            const bool same = memcmp(walked, homed, sizeof *walked) == 0;
            if (!ok_walked || !ok_homed || held_walked || !held_homed || !same) {
                printf("    %s, %s: walked ok=%d held=%d, homed ok=%d held=%d, "
                       "same=%d [%s]\n", kinds[kind], MELLIN_CALLS[k].name,
                       ok_walked, held_walked, ok_homed, held_homed, same,
                       beam_error_message());
                wrong++;
            }
        }
        free(walked); free(homed);
        beam_model_destroy(small);
        beam_model_destroy(large);
    }
    beam_model_set_memory_budget(budget);
    ASSERT_MSG(wrong == 0, "an analytic's answer or its path was not as expected");
    PASS();
}

/* ── The partition function by layer ─────────────────────────── */

/**
 * A by-layer sweep reads through the cache's homes, and leaves them there.
 *
 * It is asked once per scored sequence by anything that splits a score
 * across positions, and each call resolved every row's home again into a
 * private copy and threw it away -- with a linear copy of every stored row
 * beside it, 913 MB on the foundation model for a sweep of one length.
 */
static void test_a_by_layer_sweep_reads_through_the_cached_homes(void) {
    BeamModel *m = build_aa_small();
    ASSERT_MSG(m != NULL, "model did not build");
    double out[AA_SMALL_MAXLEN + 1u];
    ASSERT_MSG(!beam_live_cache_holds_homes(m), "homes held before any reader");
    ASSERT_MSG(beam_model_log_partition_by_layer(m, 6u, out) == BEAM_OK, "sweep");
    const bool held = beam_live_cache_holds_homes(m);
    const bool model_untouched = !m->row_home[BEAM_FWD] && !m->row_home[BEAM_BWD]
        && !m->row_lin_store[BEAM_FWD] && !m->row_lin_store[BEAM_BWD];
    beam_model_destroy(m);
    ASSERT_MSG(held, "the sweep resolved homes of its own and kept none");
    ASSERT_MSG(model_untouched, "the sweep wrote its scratch into the model");
    PASS();
}

/* A model with many stored rows for its state space, so that the linear copy
 * outgrows a short sweep: order 2, and 300 random sequences where the models
 * above have 14. */
static BeamModel *build_aa_many_rows(void) {
    enum { N = 300, W = AA_SMALL_MAXLEN };
    static char buf[N][W + 1];
    static const char *seqs[N];
    const char aa[] = "ACDEFGHIKLMNPQRSTVWY";
    uint32_t x = 2026u;
    for (uint32_t i = 0; i < N; ++i) {
        x = x * 1664525u + 1013904223u;
        const uint32_t len = 6u + (x >> 16) % (W - 5u);
        for (uint32_t j = 0; j < len; ++j) {
            x = x * 1664525u + 1013904223u;
            buf[i][j] = aa[(x >> 16) % 20u];
        }
        buf[i][len] = '\0';
        seqs[i] = buf[i];
    }
    return build(BEAM_ALPHABET_AA, AA_SMALL_ORDER, AA_SMALL_MAXLEN, true, seqs, N);
}

/* What the function did before: a private view carrying homes it resolves
 * itself and the linear copy of every stored row, both dropped afterwards. */
static BeamError by_layer_with_private_scratch(const BeamModel *m, uint32_t len,
                                               double *out) {
    BeamModel view = *m;
    (void)beam_row_scratch_install(
        &view, beam_logz_sweep_bytes(m->n_states, m->n_residues, m->state_shift));
    double z = 0.0;
    const BeamError e = beam_compute_log_z(&view, len, &z, out);
    beam_row_scratch_drop(&view);
    return e;
}

/**
 * Every layer's mass is the one the private scratch gave, whichever way the
 * rows are read.
 *
 * The linear copy is now made only when it is smaller than the sweep that
 * would use it, and the sweep exponentiates what it reads otherwise. Both
 * take every factor from `beam_lin_cell`, so the masses cannot differ; this
 * checks that on lengths that go each way.
 */
static void test_by_layer_masses_are_the_ones_the_private_scratch_gave(void) {
    static const char *const kinds[3] = { "amino acid", "nucleotide",
                                          "amino acid, many rows" };
    uint32_t wrong = 0, with_copy = 0, without_copy = 0;
    for (int kind = 0; kind < 3; ++kind) {
        BeamModel *m = kind == 0 ? build_aa_small() : kind == 1 ? build_nt()
                                                    : build_aa_many_rows();
        ASSERT_MSG(m != NULL, "model did not build");
        for (uint32_t len = 1; len < m->n_len_slots; ++len) {
            double got[64], want[64];
            memset(got, 0, sizeof got); memset(want, 0, sizeof want);
            const BeamError eg = beam_model_log_partition_by_layer(m, len, got);
            const BeamError ew = by_layer_with_private_scratch(m, len, want);
            if (beam_row_lin_repays(m, len)) with_copy++; else without_copy++;
            if (eg != ew || memcmp(got, want, sizeof got) != 0) {
                if (!wrong++)
                    printf("    %s, length %u: err %d vs %d, last layer %a vs %a\n",
                           kinds[kind], len, (int)eg, (int)ew, got[len - 1u],
                           want[len - 1u]);
            }
        }
        beam_model_destroy(m);
    }
    printf("    with the copy %u lengths, without %u\n", with_copy, without_copy);
    ASSERT_MSG(wrong == 0u, "a layer's mass moved with how the rows were read");
    ASSERT_MSG(with_copy > 0u && without_copy > 0u,
               "the lengths were meant to go both ways");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nreading through the rows' homes\n");
    RUN_TEST(test_an_analytic_leaves_the_homes_in_the_cache);
    RUN_TEST(test_every_answer_is_the_one_read_without_them);
    RUN_TEST(test_without_room_the_model_is_read_as_it_is);
    RUN_TEST(test_a_view_borrows_what_the_cache_holds);
    RUN_TEST(test_a_dense_model_is_read_as_it_is);
    RUN_TEST(test_changing_the_tables_drops_the_homes);
    RUN_TEST(test_readers_arriving_together_share_one_copy);
    RUN_TEST(test_the_mellin_and_moment_analytics_resolve_the_homes);
    RUN_TEST(test_the_mellin_and_moment_answers_are_the_ones_read_without_them);
    RUN_TEST(test_a_by_layer_sweep_reads_through_the_cached_homes);
    RUN_TEST(test_by_layer_masses_are_the_ones_the_private_scratch_gave);
    RUN_TEST(test_a_short_draw_does_not_pay_for_the_homes);

    return beam_test_finish();
}
