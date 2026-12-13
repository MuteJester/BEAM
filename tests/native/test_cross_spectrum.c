/**
 * @file test_cross_spectrum.c
 * @brief One model's surprisal spectrum under another model's draws.
 *
 * `beam_model_cross_spectrum` is `beam_model_spectrum` with the probability
 * taken from a second model. What is pinned:
 *
 *   - with the second model the first, it IS the spectrum, to the bit;
 *   - its bins and its unspellable mass total the source's prior of the
 *     length, whatever the two models are;
 *   - what the scored model cannot spell is counted beside the grid and is
 *     exactly the enumerated probability of those sequences;
 *   - models of different shapes, a length one of them lacks, and a grid
 *     that does not fit the budget are refused.
 *
 * And for `beam_model_cross_lower_tail`, the first bins of the same grid:
 *
 *   - split, they are the whole grid's bins to the bit, also where the last
 *     step moves mass down;
 *   - rounded down, their running total is never under the enumerated lower
 *     tail and, `length + 1` bins earlier, never over it;
 *   - an alphabet too wide for the fused pass gives the same grids.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_NT 8
static const char *NT[N_NT] = { "ACGTACG", "ACGTTTG", "GGCATCA", "ACGTACC",
                                "GGCATC", "ACGTTT", "ACGAAC", "TTGCA" };
#define N_BG 9
static const char *BG[N_BG] = { "TTGACCA", "CAGTCAG", "GATTACA", "CCGGTTA",
                                "AGCTAG", "TCGATC", "GGGCCC", "ATATA", "CGCGC" };
#define N_AA 5
static const char *AA[N_AA] = { "CASSLGQ", "CASSLGN", "CASRLGQ", "CASSPG",
                                "CASSF" };

static BeamModel *build(BeamAlphabet alphabet, uint32_t order, bool sparse,
                        const char **seqs, uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = 8u;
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

#define BINS 128u

static void test_a_model_against_itself_is_its_spectrum(void) {
    BeamModel *ms[4] = {
        build(BEAM_ALPHABET_NT, 2, true, NT, N_NT),
        build(BEAM_ALPHABET_NT, 3, false, NT, N_NT),
        build(BEAM_ALPHABET_AA, 2, true, AA, N_AA),
        build(BEAM_ALPHABET_NT, 3, true, BG, N_BG),
    };
    /* The same model built twice: a second object, not a second pointer. */
    BeamModel *twin = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    ASSERT_MSG(ms[0] && ms[1] && ms[2] && ms[3] && twin, "model did not build");
    static const int TEAMS[] = { 0, 1, 3 };
    uint32_t wrong = 0, checked = 0;
    for (int t = 0; t < 3; ++t) {
        beam_model_set_threads(TEAMS[t]);
        for (int i = 0; i < 4; ++i) {
            for (uint32_t L = 1; L <= 8u; ++L) {
                double want[BINS], got[BINS], ds_w = 0.0, ds_g = 0.0, lost = -1.0;
                if (beam_model_spectrum(ms[i], false, L, BINS, 0.0, want, &ds_w)
                    != BEAM_OK) continue;
                const BeamModel *src = (i == 0 && (L & 1u)) ? twin : ms[i];
                if (beam_model_cross_spectrum(ms[i], src, L, BINS, 0.0, got,
                                              &lost, &ds_g) != BEAM_OK
                    || memcmp(got, want, sizeof got) != 0 || ds_g != ds_w
                    || lost != 0.0)
                    wrong++;
                checked++;
            }
        }
    }
    beam_model_set_threads(0);
    for (int i = 0; i < 4; ++i) beam_model_destroy(ms[i]);
    beam_model_destroy(twin);
    ASSERT_MSG(checked >= 60u, "too few lengths were compared");
    ASSERT_MSG(wrong == 0u, "a model against itself is not its own spectrum");
    PASS();
}

static void test_the_mass_is_the_sources_prior_of_the_length(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    BeamModel *b = build(BEAM_ALPHABET_NT, 2, false, BG, N_BG);
    ASSERT_MSG(a && b, "model did not build");
    double worst = 0.0;
    for (uint32_t L = 1; L <= 8u; ++L) {
        double w[BINS], lost = 0.0, tot = 0.0;
        if (beam_model_cross_spectrum(a, b, L, BINS, 0.0, w, &lost, NULL)
            != BEAM_OK) { worst = 1.0; break; }
        for (uint32_t i = 0; i < BINS; ++i) tot += w[i];
        const double want = exp(b->log_pi[L]);
        const double err = fabs(tot + lost - want) / want;
        if (err > worst) worst = err;
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(worst < 1e-12, "the bins do not total the source's length prior");
    PASS();
}

static void test_what_cannot_be_spelt_is_counted_beside_the_grid(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, false, NT, N_NT);
    BeamModel *b = build(BEAM_ALPHABET_NT, 2, false, BG, N_BG);
    ASSERT_MSG(a && b, "model did not build");
    /* Forbid residue C at position 2 and residue G at the last position of
     * the scored model, in every context: one in the walk and one that the
     * backward expert only settles at the sink. */
    for (uint32_t c = 0; c < a->n_ctx; ++c) {
        a->lp[BEAM_FWD][beam_ix(a, 2u, c, 1u)] = -INFINITY;
        a->lp[BEAM_BWD][beam_ix(a, 0u, c, 2u)] = -INFINITY;
    }
    const uint32_t L = 5u, R = a->n_residues;
    double w[BINS], lost = 0.0, in_grid = 0.0;
    const BeamError e = beam_model_cross_spectrum(a, b, L, BINS, 0.0, w, &lost, NULL);
    for (uint32_t i = 0; i < BINS; ++i) in_grid += w[i];
    double want_lost = 0.0, want_grid = 0.0;
    uint32_t n = 1;
    for (uint32_t i = 0; i < L; ++i) n *= R;
    char s[8];
    for (uint32_t code = 0; code < n; ++code) {
        uint32_t v = code;
        for (uint32_t i = 0; i < L; ++i) { s[i] = a->alpha->idx_to_char[v % R]; v /= R; }
        s[L] = '\0';
        const double pb = exp(beam_model_log_pseq(b, s));
        if (beam_model_log_pseq(a, s) == -INFINITY) want_lost += pb;
        else want_grid += pb;
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(e == BEAM_OK, "the cross spectrum failed");
    ASSERT_MSG(want_lost > 0.05 * (want_lost + want_grid)
               && want_grid > 0.05 * (want_lost + want_grid),
               "the test forbids too little or too much");
    ASSERT_MSG(fabs(lost - want_lost) < 1e-12 * want_lost,
               "the unspellable mass is not the enumerated one");
    ASSERT_MSG(fabs(in_grid - want_grid) < 1e-12 * want_grid,
               "the mass in the grid is not the enumerated one");
    PASS();
}

/* A source of lower order is the same distribution written with conditionals
 * that ignore the extra context: the grid totals the source's prior of the
 * length, and its mean is the enumerated mean of the scored model's
 * surprisal under the source. */
static void test_a_source_of_lower_order_is_read_as_its_distribution(void) {
    BeamModelConfig cfg;
    uint32_t wrong = 0, tried = 0;
    for (int dense = 0; dense < 2; ++dense) {
        BeamModel *a = build(BEAM_ALPHABET_NT, 3, dense == 0, NT, N_NT);
        ASSERT_MSG(a, "model did not build");
        for (uint32_t lower = 0; lower <= 3u; ++lower) {
            beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
            cfg.order = (uint8_t)(lower ? lower : 1u);
            cfg.max_length = 8u;
            cfg.sparse = dense != 0;
            if (lower == 0u) cfg.alpha[1] = INFINITY;      /* no context at all */
            BeamModel *b = beam_model_new(&cfg);
            ASSERT_MSG(b && beam_model_observe(b, BG, NULL, N_BG) == BEAM_OK
                       && beam_model_finalize(b) == BEAM_OK, "source did not build");
            const uint32_t L = 5u, R = a->n_residues;
            double w[512], lost = -1.0, ds = 0.0, tot = 0.0, mean = 0.0;
            const BeamError e = beam_model_cross_spectrum(a, b, L, 512u, 0.0, w, &lost, &ds);
            for (uint32_t i = 0; i < 512u; ++i) { tot += w[i]; mean += w[i] * (double)i * ds; }
            double want_tot = 0.0, want_mean = 0.0;
            char s[8];
            for (uint32_t code = 0; code < 3125u; ++code) {
                uint32_t v = code;
                for (uint32_t i = 0; i < L; ++i) { s[i] = a->alpha->idx_to_char[v % R]; v /= R; }
                s[L] = '\0';
                const double pb = exp(beam_model_log_pseq(b, s));
                want_tot += pb;
                want_mean += pb * -beam_model_log_pseq(a, s);
            }
            if (e != BEAM_OK || lost != 0.0
                || fabs(tot - want_tot) > 1e-12 * want_tot
                || fabs(mean - want_mean) > 1e-11 * want_mean)
                wrong++;
            tried++;
            beam_model_destroy(b);
        }
        beam_model_destroy(a);
    }
    ASSERT_MSG(tried == 8u && wrong == 0u,
               "a lower-order source did not give its own distribution's grid");
    PASS();
}

/* A model long enough that a budget with no room for its rows' homes still
 * has room for a walk: the homes grow with the longest length and the walk's
 * histograms with the bins asked for. */
static BeamModel *build_long(uint32_t order, const char **seqs, uint32_t n) {
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = (uint8_t)order;
    cfg.max_length = 24u;
    cfg.sparse = true;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, seqs, NULL, n) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/**
 * The walk reads both models through their rows' homes, and reads the same
 * rows.
 *
 * Every layer of the walk asks each model for the rows of the states it has
 * reached, and on a sparse model a row nothing was observed at is found by
 * walking down the hierarchy to its nearest observed ancestor. The whole-model
 * analytics resolve every row once and keep the answers in the model's cache
 * (`beam_rows_view`); this walk did not, and walked again at every layer of
 * every call -- for the source too, which a method that tests thousands of
 * families against one background reads thousands of times.
 *
 * Two things are held, as they are for every other reader. That it is not
 * different: with the budget set so that neither cache has room for the
 * homes, the walk reads the models as it always did, and with room it reads
 * through the views; the weights must be the same bytes. And that each run
 * took the path it is meant to stand for, so the comparison cannot pass by
 * comparing a path with itself.
 */
static void test_the_walk_reads_both_models_through_their_homes(void) {
    enum { KEEP = 12 };
    const uint64_t budget = beam_model_memory_budget();
    BeamModel *a = build_long(2, NT, N_NT);
    BeamModel *b = build_long(2, BG, N_BG);
    ASSERT_MSG(a && b, "model did not build");
    ASSERT_MSG(!beam_live_cache_holds_homes(a) && !beam_live_cache_holds_homes(b),
               "homes held before any reader");

    /* Three calls: the capped tail split and rounded down, and a whole grid. */
    double got[2][3][KEEP], lost[2] = { -1.0, -1.0 };
    bool ok[2] = { true, true }, held[2][2];
    for (int homed = 0; homed < 2; ++homed) {
        /* A quarter of the budget is the cache's bound: four times the homes,
         * less a little, is the largest budget with no room for them. */
        if (!homed) beam_model_set_memory_budget(4u * beam_row_home_bytes(a) - 4u);
        ok[homed] = ok[homed]
            && beam_model_cross_lower_tail(a, b, 7u, 1.0, KEEP, false,
                                           got[homed][0]) == BEAM_OK
            && beam_model_cross_lower_tail(a, b, 7u, 1.0, KEEP, true,
                                           got[homed][1]) == BEAM_OK
            && beam_model_cross_spectrum(a, b, 7u, KEEP, 2.5, got[homed][2],
                                         &lost[homed], NULL) == BEAM_OK;
        held[homed][0] = beam_live_cache_holds_homes(a);
        held[homed][1] = beam_live_cache_holds_homes(b);
        if (!homed) {
            beam_model_set_memory_budget(budget);
            beam_live_cache_drop(a);
            beam_live_cache_drop(b);
        }
    }
    const bool same = memcmp(got[0], got[1], sizeof got[0]) == 0
                   && lost[0] == lost[1];
    double mass = 0.0;
    for (int i = 0; i < KEEP; ++i) mass += got[1][2][i];
    if (!ok[0] || !ok[1])
        printf("    walked ok=%d, homed ok=%d [%s]\n", ok[0], ok[1],
               beam_error_message());
    beam_model_destroy(a);
    beam_model_destroy(b);
    ASSERT_MSG(ok[0] && ok[1], "a walk was refused or failed");
    ASSERT_MSG(mass > 0.0, "the grid holds no mass, so equal bytes prove "
                           "nothing");
    ASSERT_MSG(!held[0][0] && !held[0][1],
               "homes were held with no room for them, so the reference is "
               "not the walk it is meant to be");
    ASSERT_MSG(held[1][0], "the walk left the scored model's homes unresolved");
    ASSERT_MSG(held[1][1], "the walk left the source's homes unresolved");
    ASSERT_MSG(same, "the weights changed with how the rows were found");
    PASS();
}

static void test_a_pair_that_cannot_be_compared_is_refused(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    BeamModel *o3 = build(BEAM_ALPHABET_NT, 3, true, NT, N_NT);
    BeamModel *aa = build(BEAM_ALPHABET_AA, 2, true, AA, N_AA);
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = 2; cfg.max_length = 8u;
    BeamModel *only7 = beam_model_new(&cfg);
    BeamModel *raw = beam_model_new(&cfg);
    ASSERT_MSG(a && o3 && aa && only7 && raw, "model did not build");
    const bool built = beam_model_set_lengths(only7, BEAM_LENGTHS_OBSERVED, NULL, 0) == BEAM_OK
        && beam_model_observe(only7, NT, NULL, 4u) == BEAM_OK
        && beam_model_finalize(only7) == BEAM_OK;
    double w[BINS];
    const BeamError order = beam_model_cross_spectrum(a, o3, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError alpha = beam_model_cross_spectrum(a, aa, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError len_src = beam_model_cross_spectrum(a, only7, 5u, BINS, 0.0, w, NULL, NULL);
    const BeamError len_own = beam_model_cross_spectrum(only7, a, 5u, BINS, 0.0, w, NULL, NULL);
    const BeamError ok7 = beam_model_cross_spectrum(only7, a, 7u, BINS, 0.0, w, NULL, NULL);
    const BeamError unbuilt = beam_model_cross_spectrum(a, raw, 7u, BINS, 0.0, w, NULL, NULL);
    const uint64_t budget = beam_model_memory_budget();
    beam_model_set_memory_budget(4096u);
    const BeamError poor = beam_model_cross_spectrum(a, a, 7u, BINS, 0.0, w, NULL, NULL);
    beam_model_set_memory_budget(budget);
    beam_model_destroy(a); beam_model_destroy(o3); beam_model_destroy(aa);
    beam_model_destroy(only7); beam_model_destroy(raw);
    ASSERT_MSG(built, "the observed-lengths model did not build");
    ASSERT_MSG(order == BEAM_ERR_VARIANT_MISMATCH && alpha == BEAM_ERR_VARIANT_MISMATCH,
               "models of different shapes were compared");
    ASSERT_MSG(len_src != BEAM_OK && len_own != BEAM_OK && ok7 == BEAM_OK,
               "a length one model lacks was not refused, or a shared one was");
    ASSERT_MSG(unbuilt == BEAM_ERR_NOT_BUILT, "an unfinalized source was read");
    ASSERT_MSG(poor == BEAM_ERR_BUDGET, "a grid over the budget was allocated");
    PASS();
}

/* ── The lower tail only: a capped grid, and one-way rounding ────── */

/* A source of order `lower` (0..3) over BG; order 0 is order 1 with its top
 * level pinned to its parent. */
static BeamModel *source_of_order(uint32_t lower, bool sparse) {
    BeamModelConfig cfg;
    beam_model_config_default_for(BEAM_ALPHABET_NT, &cfg);
    cfg.order = (uint8_t)(lower ? lower : 1u);
    cfg.max_length = 8u;
    cfg.sparse = sparse;
    if (lower == 0u) cfg.alpha[1] = INFINITY;
    BeamModel *b = beam_model_new(&cfg);
    if (!b) return NULL;
    if (beam_model_observe(b, BG, NULL, N_BG) != BEAM_OK
        || beam_model_finalize(b) != BEAM_OK) {
        beam_model_destroy(b);
        return NULL;
    }
    return b;
}

#define WIDE 512u

/* The bins a capped call keeps are the uncapped call's, to the bit: every
 * bin is the same products added in the same order, and what the cap drops
 * only ever moved further up. */
static void test_a_capped_grid_is_the_uncapped_one_below_the_cap(void) {
    static const uint32_t KEEP[] = { 1u, 2u, 9u, 40u, 137u, 300u, WIDE };
    static const int TEAMS[] = { 1, 3 };
    uint32_t wrong = 0, tried = 0, held = 0;
    for (int dense = 0; dense < 2; ++dense) {
        BeamModel *a = build(BEAM_ALPHABET_NT, 3, dense == 0, NT, N_NT);
        ASSERT_MSG(a, "model did not build");
        for (uint32_t lower = 0; lower <= 3u; ++lower) {
            BeamModel *b = source_of_order(lower, dense != 0);
            ASSERT_MSG(b, "source did not build");
            for (uint32_t L = 2u; L <= 8u; ++L) {
                double full[WIDE], ds = 0.0;
                if (beam_model_cross_spectrum(a, b, L, WIDE, 0.0, full, NULL, &ds)
                    != BEAM_OK) continue;
                for (int t = 0; t < 2; ++t) {
                    beam_model_set_threads(TEAMS[t]);
                    for (size_t q = 0; q < sizeof KEEP / sizeof KEEP[0]; ++q) {
                        double got[WIDE];
                        memset(got, 0x7f, sizeof got);
                        if (beam_model_cross_lower_tail(a, b, L, ds, KEEP[q], false, got)
                            != BEAM_OK
                            || memcmp(got, full, KEEP[q] * sizeof(double)) != 0)
                            wrong++;
                        for (uint32_t i = 0; i < KEEP[q]; ++i) if (got[i] > 0.0) { held++; break; }
                        tried++;
                    }
                }
                beam_model_set_threads(0);
            }
            beam_model_destroy(b);
        }
        beam_model_destroy(a);
    }
    ASSERT_MSG(tried >= 600u, "too few capped grids were compared");
    ASSERT_MSG(held >= tried / 3u, "the caps tried hold no mass, so they show nothing");
    ASSERT_MSG(wrong == 0u, "a capped grid is not the uncapped one below its cap");
    PASS();
}

/* The last step adds the length's constant, which can be negative: mass that
 * stood above the cap can come back under it there. The walk keeps the bins
 * that could. */
static void test_a_last_step_that_moves_mass_down_is_still_exact(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 3, true, NT, N_NT);
    BeamModel *b = source_of_order(1u, true);
    ASSERT_MSG(a && b, "model did not build");
    uint32_t wrong = 0, tried = 0, moved = 0;
    for (uint32_t L = 4u; L <= 7u; ++L) {
        double before[WIDE], full[WIDE], ds = 0.0;
        ASSERT_MSG(beam_model_cross_spectrum(a, b, L, WIDE, 0.0, before, NULL, &ds)
                   == BEAM_OK, "the cross spectrum failed");
        /* 2.6 nats down at the sink: many bins at this spacing. */
        a->log_z[L] -= 2.6;
        ASSERT_MSG(beam_model_cross_spectrum(a, b, L, WIDE, ds, full, NULL, NULL)
                   == BEAM_OK, "the cross spectrum failed");
        if (memcmp(before, full, sizeof full) != 0 && 2.6 / ds > 8.0) moved++;
        for (uint32_t keep = 1u; keep <= 260u; keep += 37u) {
            double got[WIDE];
            if (beam_model_cross_lower_tail(a, b, L, ds, keep, false, got) != BEAM_OK
                || memcmp(got, full, keep * sizeof(double)) != 0)
                wrong++;
            double down_full[WIDE], down[WIDE];
            if (beam_model_cross_lower_tail(a, b, L, ds, WIDE, true, down_full) != BEAM_OK
                || beam_model_cross_lower_tail(a, b, L, ds, keep, true, down) != BEAM_OK
                || memcmp(down, down_full, keep * sizeof(double)) != 0)
                wrong++;
            tried++;
        }
        a->log_z[L] += 2.6;
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(moved == 4u, "the constant did not move the grid, so nothing was tried");
    ASSERT_MSG(tried >= 28u && wrong == 0u,
               "a capped grid lost bins the last step brings back under the cap");
    PASS();
}

/* Rounding every step down puts a sequence's whole mass in ONE bin, at or
 * below the bin its own surprisal is in and fewer than `length + 1` bins
 * below it. So the running total of those bins is never under the true
 * lower tail, and `length + 1` bins earlier is never over it. By
 * enumeration, for sources of every order. */
static void test_rounding_down_bounds_the_true_lower_tail(void) {
    uint32_t wrong = 0, tried = 0, strict = 0;
    for (uint32_t lower = 0; lower <= 3u; ++lower) {
        BeamModel *a = build(BEAM_ALPHABET_NT, 3, true, NT, N_NT);
        BeamModel *b = source_of_order(lower, true);
        ASSERT_MSG(a && b, "model did not build");
        for (uint32_t L = 4u; L <= 5u; ++L) {
            const uint32_t R = a->n_residues;
            double split[WIDE], down[WIDE], ds = 0.0;
            ASSERT_MSG(beam_model_cross_spectrum(a, b, L, WIDE, 0.0, split, NULL, &ds)
                       == BEAM_OK
                       && beam_model_cross_lower_tail(a, b, L, ds, WIDE, true, down)
                       == BEAM_OK, "a transport failed");
            uint32_t n = 1;
            for (uint32_t i = 0; i < L; ++i) n *= R;
            double *x = (double *)malloc(n * sizeof(double));
            double *p = (double *)malloc(n * sizeof(double));
            ASSERT_MSG(x && p, "out of memory");
            double total = 0.0;
            char s[9];
            for (uint32_t code = 0; code < n; ++code) {
                uint32_t v = code;
                for (uint32_t i = 0; i < L; ++i) { s[i] = a->alpha->idx_to_char[v % R]; v /= R; }
                s[L] = '\0';
                x[code] = -beam_model_log_pseq(a, s) / ds;
                p[code] = exp(beam_model_log_pseq(b, s));
                total += p[code];
            }
            double cum_down = 0.0, cum_split = 0.0, all_down = 0.0;
            double cs[WIDE], cd[WIDE];
            for (uint32_t j = 0; j < WIDE; ++j) {
                cum_down += down[j]; cum_split += split[j];
                cd[j] = cum_down; cs[j] = cum_split;
            }
            all_down = cum_down;
            if (fabs(all_down - total) > 1e-12 * total) wrong++;
            for (uint32_t j = 0; j < WIDE; ++j) {
                /* The true tail at the top of bin j, a hair either side of
                 * the edge so a surprisal ON an edge decides nothing. */
                double under = 0.0, over = 0.0;
                for (uint32_t code = 0; code < n; ++code) {
                    if (x[code] < (double)(j + 1u) - 1e-9) under += p[code];
                    if (x[code] < (double)(j + 1u) + 1e-9) over += p[code];
                }
                if (cd[j] < under * (1.0 - 1e-12)) wrong++;
                if (j >= L + 1u && cd[j - L - 1u] > over * (1.0 + 1e-12)) wrong++;
                /* And against the split grid: never under it at the same
                 * bin, never over it `length + 1` bins on. */
                const uint32_t far = j + L + 1u < WIDE ? j + L + 1u : WIDE - 1u;
                if (cd[j] < cs[j] * (1.0 - 1e-12)) wrong++;
                if (cd[j] > cs[far] * (1.0 + 1e-12)) wrong++;
                if (cd[j] > cs[j] * (1.0 + 1e-9) && cd[j] < cs[far] * (1.0 - 1e-9)) strict++;
                tried++;
            }
            free(x); free(p);
        }
        beam_model_destroy(a); beam_model_destroy(b);
    }
    ASSERT_MSG(tried == 8u * WIDE, "not every bin was checked");
    ASSERT_MSG(strict > 200u, "the two roundings never differ, so the test shows nothing");
    ASSERT_MSG(wrong == 0u, "the rounded-down grid does not bound the lower tail");
    PASS();
}

/* Amino acids have more residues than one fused pass takes, so their edges
 * are moved one at a time: the same bins below a cap, and rounded down the
 * same mass, never under the split grid's running total `length + 1` bins on. */
static void test_a_wider_alphabet_takes_the_same_walk(void) {
    BeamModel *a = build(BEAM_ALPHABET_AA, 2, true, AA, N_AA);
    BeamModel *b = build(BEAM_ALPHABET_AA, 2, false, AA, 3u);
    ASSERT_MSG(a && b, "model did not build");
    uint32_t wrong = 0, tried = 0;
    for (uint32_t L = 5u; L <= 7u; ++L) {
        double full[WIDE], down[WIDE], ds = 0.0, lost = 0.0;
        if (beam_model_cross_spectrum(a, b, L, WIDE, 0.0, full, &lost, &ds) != BEAM_OK
            || beam_model_cross_lower_tail(a, b, L, ds, WIDE, true, down) != BEAM_OK) {
            wrong++;
            continue;
        }
        double tot_full = 0.0, tot_down = 0.0, cs[WIDE], cd[WIDE];
        for (uint32_t j = 0; j < WIDE; ++j) {
            tot_full += full[j]; tot_down += down[j];
            cs[j] = tot_full; cd[j] = tot_down;
        }
        if (lost != 0.0 || fabs(tot_full - tot_down) > 1e-12 * tot_full) wrong++;
        for (uint32_t j = 0; j < WIDE; ++j) {
            const uint32_t far = j + L + 1u < WIDE ? j + L + 1u : WIDE - 1u;
            if (cd[j] < cs[j] * (1.0 - 1e-12) || cd[j] > cs[far] * (1.0 + 1e-12)) wrong++;
        }
        for (uint32_t keep = 1u; keep <= WIDE; keep += 73u) {
            double got[WIDE];
            if (beam_model_cross_lower_tail(a, b, L, ds, keep, false, got) != BEAM_OK
                || memcmp(got, full, keep * sizeof(double)) != 0) wrong++;
            if (beam_model_cross_lower_tail(a, b, L, ds, keep, true, got) != BEAM_OK
                || memcmp(got, down, keep * sizeof(double)) != 0) wrong++;
            tried++;
        }
    }
    beam_model_destroy(a); beam_model_destroy(b);
    ASSERT_MSG(tried == 24u && wrong == 0u,
               "an amino-acid pair did not give the grids a nucleotide pair does");
    PASS();
}

static void test_a_capped_call_that_cannot_run_is_refused(void) {
    BeamModel *a = build(BEAM_ALPHABET_NT, 2, true, NT, N_NT);
    BeamModel *o3 = build(BEAM_ALPHABET_NT, 3, true, NT, N_NT);
    ASSERT_MSG(a && o3, "model did not build");
    double w[BINS];
    const BeamError none = beam_model_cross_lower_tail(a, a, 6u, 0.05, 0u, false, w);
    const BeamError flat = beam_model_cross_lower_tail(a, a, 6u, 0.0, 16u, false, w);
    const BeamError back = beam_model_cross_lower_tail(a, a, 6u, -0.05, 16u, true, w);
    const BeamError nan_ = beam_model_cross_lower_tail(a, a, 6u, NAN, 16u, true, w);
    const BeamError inf_ = beam_model_cross_lower_tail(a, a, 6u, INFINITY, 16u, true, w);
    const BeamError order = beam_model_cross_lower_tail(a, o3, 6u, 0.05, 16u, false, w);
    const BeamError null_ = beam_model_cross_lower_tail(a, a, 6u, 0.05, 16u, false, NULL);
    const BeamError dead = beam_model_cross_lower_tail(a, a, 0u, 0.05, 16u, false, w);
    const BeamError fine = beam_model_cross_lower_tail(a, a, 6u, 0.05, 16u, false, w);
    const uint64_t budget = beam_model_memory_budget();
    beam_model_set_memory_budget(4096u);
    const BeamError poor = beam_model_cross_lower_tail(a, a, 6u, 0.05, BINS, true, w);
    beam_model_set_memory_budget(budget);
    beam_model_destroy(a); beam_model_destroy(o3);
    ASSERT_MSG(none == BEAM_ERR_PARAM_OUT_OF_RANGE, "a grid of no bins was accepted");
    ASSERT_MSG(flat == BEAM_ERR_PARAM_OUT_OF_RANGE && back == BEAM_ERR_PARAM_OUT_OF_RANGE
               && nan_ == BEAM_ERR_PARAM_OUT_OF_RANGE && inf_ == BEAM_ERR_PARAM_OUT_OF_RANGE,
               "a spacing that is no width was accepted");
    ASSERT_MSG(order == BEAM_ERR_VARIANT_MISMATCH, "a higher-order source was read");
    ASSERT_MSG(null_ == BEAM_ERR_NULL_ARG, "a missing buffer was written");
    ASSERT_MSG(dead != BEAM_OK && fine == BEAM_OK,
               "a length nothing has was not refused, or a live one was");
    ASSERT_MSG(poor == BEAM_ERR_BUDGET, "a grid over the budget was allocated");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\ncross-model spectrum\n");
    RUN_TEST(test_a_model_against_itself_is_its_spectrum);
    RUN_TEST(test_the_mass_is_the_sources_prior_of_the_length);
    RUN_TEST(test_what_cannot_be_spelt_is_counted_beside_the_grid);
    RUN_TEST(test_a_source_of_lower_order_is_read_as_its_distribution);
    RUN_TEST(test_the_walk_reads_both_models_through_their_homes);
    RUN_TEST(test_a_pair_that_cannot_be_compared_is_refused);
    RUN_TEST(test_a_capped_grid_is_the_uncapped_one_below_the_cap);
    RUN_TEST(test_a_last_step_that_moves_mass_down_is_still_exact);
    RUN_TEST(test_rounding_down_bounds_the_true_lower_tail);
    RUN_TEST(test_a_wider_alphabet_takes_the_same_walk);
    RUN_TEST(test_a_capped_call_that_cannot_run_is_refused);
    return beam_test_finish();
}
