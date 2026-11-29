/**
 * @file test_tilted_logz.c
 * @brief `sum_s P(s)^q` as the partition function it is.
 *
 * `ln sum_s w(s)^q` over the sequences of one length is `ln Z` of the same
 * tables with both expert weights multiplied by `q`. The Hill numbers and
 * the real-order Mellin transform reached it by a sweep of their own, which
 * called `exp` once per edge per layer per length; they now take the sweep
 * `beam_model_finalize` takes (`beam_partition_functions`), which multiplies
 * rows exponentiated once. The value moves in the last digits, as `log_z`
 * itself did when finalize changed over. These tests pin
 *
 *   - what it is: the partition functions a tempered copy of the model
 *     reports -- bit for bit at the default weights, where multiplying a
 *     cell by `q` and then by a half is multiplying it by `q / 2`;
 *   - that it is the old sweep's number to rounding, at every length and
 *     order, and in the Hill number and the transform built on it;
 *   - that the Hill number and the transform are now one computation;
 *   - that its bits do not depend on the thread count, on which route the
 *     memory budget sends the sweeps down, or on which other orders share
 *     the call;
 *   - that an order below zero, or too large for the linear sweep to carry,
 *     is left to the sweep it always had, and so is every order of a model
 *     whose linear rows are large; and that order zero still counts the
 *     sequences;
 *   - that a Hill number falls as its order rises, which at a large order
 *     the Hill number's own sweep did not.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

#include "test_utils.h"

#define N_AA 14
static const char *AA[N_AA] = {
    "CASSF",   "CASSY",   "CAGSF",  "CGSSF",   "CASSL",  "CTSSF",  "CASSQ",
    "CASSFGH", "CASSYWM", "CAGSFK", "CGSSFPD", "CASSLN", "CTSSFR", "CASSQEV",
};
static const double AA_W[N_AA] = { 40, 25, 18, 15, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2 };
#define N_NT 3
static const char *NT[N_NT] = { "ACGTACGGTCA", "ACGTTTGACCAGT", "GGCATCA" };

typedef struct {
    const char *name;
    BeamAlphabet alphabet;
    uint32_t order, max_length;
    bool sparse;
    double wf, wb;
} Kind;

/* Amino acids sparse and dense, nucleotides, and weights that are not a
 * power of two (where a tempered copy rounds differently). */
static const Kind KINDS[] = {
    {"aa order 3 sparse",       BEAM_ALPHABET_AA, 3, 9,  true,  0.5, 0.5},
    {"aa order 2 dense",        BEAM_ALPHABET_AA, 2, 9,  false, 0.5, 0.5},
    {"nt order 4 sparse",       BEAM_ALPHABET_NT, 4, 14, true,  0.5, 0.5},
    {"aa order 3, weights 0.7/0.3", BEAM_ALPHABET_AA, 3, 9, true, 0.7, 0.3},
};
#define N_KINDS (sizeof KINDS / sizeof KINDS[0])
#define N_EVEN 3u          /* the kinds whose weights are a half each */

static const double ORDERS[] = { 0.25, 0.5, 0.9, 1.5, 2.0, 3.5, 8.0 };
#define N_ORDERS (sizeof ORDERS / sizeof ORDERS[0])

static BeamModel *build(const Kind *k) {
    BeamModelConfig cfg;
    beam_model_config_default_for(k->alphabet, &cfg);
    cfg.order = k->order;
    cfg.max_length = k->max_length;
    cfg.sparse = k->sparse;
    cfg.weight_forward = k->wf;
    cfg.weight_backward = k->wb;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    const bool aa = k->alphabet == BEAM_ALPHABET_AA;
    if (beam_model_observe(m, aa ? AA : NT, aa ? AA_W : NULL, aa ? N_AA : N_NT) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

static bool same_bits(double a, double b) { return memcmp(&a, &b, sizeof a) == 0; }

/** |a - b| relative to the larger of 1 and |b|. */
static double rel(double a, double b) {
    const double s = fabs(b) > 1.0 ? fabs(b) : 1.0;
    return fabs(a - b) / s;
}

/**
 * A tilt's partition functions are a tempered copy's.
 *
 * `beam_model_temper(t)` multiplies every cell of the tables by `t` and
 * sweeps again; the tilt multiplies the two weights by `q` and sweeps the
 * tables as they are. An edge's log weight is `weight * cell` either way.
 * At a weight of one half the two products are the same double -- halving
 * is exact -- so the two sweeps see the same factors and must return the
 * same bits. At other weights the products round apart and the functions
 * agree to rounding.
 */
static void test_a_tilt_is_the_tempered_models_partition_functions(void) {
    uint32_t compared = 0;
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        for (size_t o = 0; o < N_ORDERS; ++o) {
            const double q = ORDERS[o];
            BeamModel *m = build(&KINDS[kk]), *t = build(&KINDS[kk]);
            ASSERT_MSG(m && t, "model did not build");
            const uint32_t n = m->n_len_slots;
            double *lz = (double *)malloc((size_t)n * sizeof(double));
            ASSERT_MSG(lz != NULL, "allocation");
            const BeamError e1 = beam_tilted_log_zs(m, q, lz);
            const BeamError e2 = beam_model_temper(t, q);
            int bad = 0;
            for (uint32_t L = 1; L < n && e1 == BEAM_OK && e2 == BEAM_OK; ++L) {
                const bool same = kk < N_EVEN ? same_bits(lz[L], t->log_z[L])
                                              : rel(lz[L], t->log_z[L]) < 1e-13
                                                || (lz[L] == t->log_z[L]);
                if (!same) {
                    printf("FAIL: %s q=%g L=%u: %a, tempered %a\n",
                           KINDS[kk].name, q, L, lz[L], t->log_z[L]);
                    bad = 1;
                    break;
                }
                if (isfinite(lz[L])) compared++;
            }
            free(lz);
            beam_model_destroy(m);
            beam_model_destroy(t);
            ASSERT_MSG(e1 == BEAM_OK, "the tilted partition functions failed");
            ASSERT_MSG(e2 == BEAM_OK, "temper failed");
            if (bad) { fail_count++; return; }
        }
    }
    ASSERT_MSG(compared >= 200u, "too few lengths were compared");
    PASS();
}

/**
 * It is the old sweep's number, to rounding.
 *
 * The Hill number and the transform at every order, by the route they took
 * and by the one they take. Twelve digits is far inside what either sweep
 * holds and far outside what they differ by.
 */
static void test_the_answers_are_the_old_sweeps_to_rounding(void) {
    double worst_m = 0.0, worst_h = 0.0;
    uint32_t moved = 0, compared = 0;
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        for (size_t o = 0; o < N_ORDERS; ++o) {
            const double q = ORDERS[o];
            double m_old = 0, m_new = 0, h_old = 0, h_new = 0;
            beam_tilted_take_partition_route(false);
            beam_live_cache_forget_sweeps(m);
            const BeamError a = beam_model_log_mellin(m, q, &m_old);
            const BeamError b = beam_model_hill_number(m, q, &h_old);
            beam_tilted_take_partition_route(true);
            beam_live_cache_forget_sweeps(m);
            const BeamError c = beam_model_log_mellin(m, q, &m_new);
            const BeamError d = beam_model_hill_number(m, q, &h_new);
            if (a != BEAM_OK || b != BEAM_OK || c != BEAM_OK || d != BEAM_OK) {
                beam_model_destroy(m);
                ASSERT_MSG(0, "a transform or a Hill number failed");
            }
            const double dm = rel(m_new, m_old), dh = fabs(h_new - h_old) / h_old;
            if (dm > worst_m) worst_m = dm;
            if (dh > worst_h) worst_h = dh;
            if (!same_bits(m_new, m_old)) moved++;
            compared++;
        }
        beam_model_destroy(m);
    }
    printf("    worst difference: transform %.2e, Hill number %.2e relative; "
           "%u of %u transforms moved\n", worst_m, worst_h, moved, compared);
    /* If nothing moved, the switch is not switching and this compared a
     * sweep with itself. */
    ASSERT_MSG(moved > 0u, "no transform moved between the two routes");
    ASSERT_MSG(worst_m < 1e-12, "the transform moved by more than rounding");
    ASSERT_MSG(worst_h < 1e-12, "a Hill number moved by more than rounding");
    PASS();
}

/**
 * The transform IS the sum over lengths of those partition functions.
 *
 * `ln M(q) = ln sum_L exp(q (ln pi_L - ln Z_L) + ln Z_q(L))`, added in
 * ascending length around the largest term. Formed here from
 * `beam_tilted_log_zs` and held to the transform bit for bit, at every
 * order in the table: which is what says these orders took this route. The
 * old sweep's `ln Z_q` differs in the last digits at most of them, so with
 * the route off this fails.
 */
static void test_the_transform_is_the_sum_of_the_partition_functions(void) {
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        const uint32_t n = m->n_len_slots;
        double *lz = (double *)malloc((size_t)n * sizeof(double));
        double *term = (double *)malloc((size_t)n * sizeof(double));
        ASSERT_MSG(lz && term, "allocation");
        for (size_t o = 0; o < N_ORDERS; ++o) {
            const double q = ORDERS[o];
            double got = 0.0, mx = -INFINITY, acc = 0.0;
            int ok = beam_tilted_log_zs(m, q, lz) == BEAM_OK
                  && beam_model_log_mellin(m, q, &got) == BEAM_OK;
            for (uint32_t L = 0; L < n; ++L) {
                term[L] = -INFINITY;
                if (L == 0u || !beam_length_live(m, L) || lz[L] == -INFINITY) continue;
                term[L] = q * (m->log_pi[L] - m->log_z[L]) + lz[L];
                if (term[L] > mx) mx = term[L];
            }
            for (uint32_t L = 0; L < n; ++L)
                if (term[L] != -INFINITY) acc += exp(term[L] - mx);
            const double want = mx + log(acc);
            if (!ok || !same_bits(got, want)) {
                printf("FAIL: %s q=%g: transform %a, from the partition "
                       "functions %a\n", KINDS[kk].name, q, got, want);
                free(lz); free(term);
                beam_model_destroy(m);
                fail_count++;
                return;
            }
        }
        free(lz); free(term);
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * The Hill number and the transform are one computation.
 *
 * `D_q = exp(ln M(q) / (1 - q))`. They used to reach `M(q)` by two sweeps
 * that rescaled differently and agreed to rounding; now the Hill number is
 * made from the transform's own per-length terms, and the identity holds to
 * the bit.
 */
static void test_a_hill_number_is_made_from_the_transform(void) {
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        for (size_t o = 0; o < N_ORDERS; ++o) {
            const double q = ORDERS[o];
            double lm = 0, h = 0;
            const BeamError a = beam_model_log_mellin(m, q, &lm);
            const BeamError b = beam_model_hill_number(m, q, &h);
            if (a != BEAM_OK || b != BEAM_OK || !same_bits(h, exp(lm / (1.0 - q)))) {
                printf("FAIL: %s q=%g: Hill %a, from the transform %a\n",
                       KINDS[kk].name, q, h, exp(lm / (1.0 - q)));
                beam_model_destroy(m);
                fail_count++;
                return;
            }
        }
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * The bits do not depend on the threads or on the memory budget.
 *
 * The sweeps take one of three routes by what fits -- rows as linear
 * weights, lengths advanced together, or each sweep exponentiating what it
 * reads -- and the team is as wide as the plan allows. One arithmetic, so
 * one answer: a budget that withholds the linear copy and a team of one,
 * four or seven return what the default does.
 */
static void test_the_bits_do_not_depend_on_threads_or_budget(void) {
    const uint64_t saved = beam_model_memory_budget();
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        const uint32_t n = m->n_len_slots;
        double *want = (double *)malloc((size_t)n * sizeof(double));
        double *got = (double *)malloc((size_t)n * sizeof(double));
        ASSERT_MSG(want && got, "allocation");
        const double q = 1.5;
        int ok = beam_tilted_log_zs(m, q, want) == BEAM_OK;
        static const int TEAMS[] = { 1, 4, 7 };
        for (int t = 0; ok && t < 3; ++t) {
            beam_model_set_threads(TEAMS[t]);
            ok = beam_tilted_log_zs(m, q, got) == BEAM_OK
              && memcmp(got, want, (size_t)n * sizeof(double)) == 0;
        }
        beam_model_set_threads(0);
        /* Room for one sweep and little else: no linear copy beside it. */
        const uint64_t one = beam_logz_sweep_bytes(m->n_states, m->n_residues,
                                                   m->state_shift);
        beam_model_set_memory_budget(one + one / 8u);
        const int tight = beam_tilted_log_zs(m, q, got) == BEAM_OK
                       && memcmp(got, want, (size_t)n * sizeof(double)) == 0;
        beam_model_set_memory_budget(saved);
        free(want); free(got);
        beam_model_destroy(m);
        ASSERT_MSG(ok, "the tilt's bits depend on the thread count");
        ASSERT_MSG(tight, "the tilt's bits depend on the memory budget");
    }
    PASS();
}

/**
 * Orders summed in one call are the orders summed one at a time.
 *
 * A call with several orders equips as many copies of the model as hold
 * their linear rows at once and runs every (order, length) sweep in one
 * loop; what does not fit goes round again, or to the single driver. Each
 * sweep is the one a single order runs, so the transform at each order must
 * be the bits `beam_model_log_mellin` gives it alone -- at the shipped
 * budget, at one that holds the rows of about two copies and a half, at one
 * that holds a sweep and no rows, and on a team of one.
 */
static void test_orders_summed_together_are_the_orders_summed_alone(void) {
    static const double MANY[] = { 0.0, 0.25, 0.5, 0.75, 0.9, 1.25, 1.5, 2.0,
                                   2.5, 3.0, 3.5, 4.0, -0.5, 40.0 };
    enum { N = sizeof MANY / sizeof MANY[0] };
    const uint64_t saved = beam_model_memory_budget();
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        double alone[N], got[N];
        int ok = 1;
        for (int j = 0; j < N && ok; ++j) {
            beam_live_cache_forget_sweeps(m);
            ok = beam_model_log_mellin(m, MANY[j], &alone[j]) == BEAM_OK;
        }
        const uint64_t one = beam_logz_sweep_bytes(m->n_states, m->n_residues,
                                                   m->state_shift);
        const uint64_t rows = beam_row_lin_bytes(m) + beam_row_home_bytes(m);
        /* 0 is the shipped budget. The jet sweep the two orders outside the
         * span take has to fit as well, at every one of these. */
        const uint64_t jet = beam_jet_real_bytes(m->n_states, m->n_residues,
                                                 m->n_alphabet, 8u, 8u);
        const uint64_t budgets[3] = { 0u, one + rows * 5u / 2u + jet,
                                      one + one / 8u + jet };
        int which = -1, team = 0;
        for (int b = 0; b < 3 && ok && which < 0; ++b) {
            for (int t = 0; t < 2 && which < 0; ++t) {
                beam_model_set_threads(t ? 1 : 0);
                beam_model_set_memory_budget(budgets[b]);
                beam_live_cache_forget_sweeps(m);
                const BeamError e = beam_model_log_mellin_many(m, MANY, N, got);
                beam_model_set_memory_budget(saved);
                if (e != BEAM_OK || memcmp(got, alone, sizeof got) != 0) {
                    which = b; team = t;
                }
            }
        }
        beam_model_set_threads(0);
        beam_model_destroy(m);
        ASSERT_MSG(ok, "a single order failed at the shipped budget");
        if (which >= 0) {
            printf("FAIL: %s: budget %d, %s: the orders of one call are not "
                   "the orders alone\n", KINDS[kk].name, which,
                   team ? "one thread" : "the planned team");
            fail_count++;
            return;
        }
    }
    PASS();
}

/**
 * An order the linear sweep cannot carry keeps the sweep it had.
 *
 * A negative order turns the smallest cells into the largest factors, and a
 * large one makes factors too small to multiply as they are: the linear
 * sweep is not slow there but wrong (`beam_model_temper` at a thousand
 * reports lengths with paths as having none). The transform at such an
 * order has the same bits with the new route on and off. That the old sweep
 * is RIGHT at a large order is `test_large_orders_stay_finite_and_in_bounds`
 * in test_mellin_many.c, which fails if these are sent the new way.
 *
 * The Hill number at such an order keeps its own sweep too, with one
 * exception that the next test is about: past a span of 700 its own sweep
 * drops edges it should not, and it is made from the transform instead.
 */
static void test_an_order_the_linear_sweep_cannot_carry_keeps_its_sweep(void) {
    static const double OUTSIDE[] = { -0.5, -2.0, 40.0, 3000.0 };
    uint32_t own = 0, from_transform = 0;
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        for (int o = 0; o < 4; ++o) {
            const double q = OUTSIDE[o];
            const double span = beam_tilt_span(m, q);
            /* What is large depends on the model: on the nucleotide one,
             * whose least cell is nearer zero, order 40 is still carried. */
            if (span <= BEAM_TILT_LINEAR_SPAN) continue;
            double m_old = 0, m_new = 0, h_old = 0, h_new = 0;
            beam_tilted_take_partition_route(false);
            beam_live_cache_forget_sweeps(m);
            const BeamError a = beam_model_log_mellin(m, q, &m_old);
            const BeamError b = beam_model_hill_number(m, q, &h_old);
            beam_tilted_take_partition_route(true);
            beam_live_cache_forget_sweeps(m);
            const BeamError c = beam_model_log_mellin(m, q, &m_new);
            const BeamError d = beam_model_hill_number(m, q, &h_new);
            bool same = a == c && b == d
                     && (a != BEAM_OK || same_bits(m_old, m_new));
            if (same && b == BEAM_OK) {
                if (q > 0.0 && span > BEAM_TILT_EXP_SPAN) {
                    same = same_bits(h_new, exp(m_new / (1.0 - q)));
                    from_transform++;
                } else {
                    same = same_bits(h_old, h_new);
                    own++;
                }
            }
            if (!same) {
                printf("FAIL: %s q=%g (span %.0f): transform %a -> %a, Hill "
                       "%a -> %a\n", KINDS[kk].name, q, span, m_old, m_new,
                       h_old, h_new);
                beam_model_destroy(m);
                fail_count++;
                return;
            }
        }
        beam_model_destroy(m);
    }
    ASSERT_MSG(own > 0u && from_transform > 0u,
               "the orders were meant to fall on both sides of a span of 700");
    PASS();
}

/**
 * A model whose linear rows are large keeps its sweeps, at every order.
 *
 * Past a size the rows cost a call with many orders more than the old
 * sweep's shared traversal saves, and an order's bits may not depend on its
 * company; so such a model takes the old sweep for all of them. The limit
 * is 96 MiB of observed rows, more than a test should build, so it is
 * lowered to a byte here: every order then has the bits it has with the
 * route off.
 *
 * What is measured is what the corpus observed, not what is stored, so the
 * answer is the same for a model kept sparse and the same model kept dense
 * (whose stored rows are every row there is): the two count the same rows.
 */
static void test_a_model_with_large_rows_keeps_its_sweeps(void) {
    /* The same corpus sparse and dense observed the same rows. */
    {
        Kind dense = KINDS[0];
        dense.sparse = false;
        BeamModel *a = build(&KINDS[0]), *b = build(&dense);
        ASSERT_MSG(a && b, "model did not build");
        const bool same = a->top_rows[BEAM_FWD] == b->top_rows[BEAM_FWD]
                       && a->top_rows[BEAM_BWD] == b->top_rows[BEAM_BWD]
                       && a->top_rows[BEAM_FWD] > 0u;
        beam_model_destroy(a);
        beam_model_destroy(b);
        ASSERT_MSG(same, "a sparse and a dense model of one corpus count "
                         "different observed rows");
    }
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        int ok = 1, was_partition = 0;
        for (size_t o = 0; o < N_ORDERS && ok; ++o) {
            const double q = ORDERS[o];
            double m_old = 0, m_big = 0, h_old = 0, h_big = 0;
            was_partition |= beam_tilt_is_partition(m, q) ? 1 : 0;
            beam_tilted_take_partition_route(false);
            beam_live_cache_forget_sweeps(m);
            ok = beam_model_log_mellin(m, q, &m_old) == BEAM_OK
              && beam_model_hill_number(m, q, &h_old) == BEAM_OK;
            beam_tilted_take_partition_route(true);
            beam_tilted_set_rows_limit(1u);
            beam_live_cache_forget_sweeps(m);
            ok = ok && !beam_tilt_is_partition(m, q)
              && beam_model_log_mellin(m, q, &m_big) == BEAM_OK
              && beam_model_hill_number(m, q, &h_big) == BEAM_OK
              && same_bits(m_old, m_big) && same_bits(h_old, h_big);
            beam_tilted_set_rows_limit((uint64_t)96u << 20);
        }
        beam_model_destroy(m);
        ASSERT_MSG(was_partition, "no order here was a partition function "
                                  "to begin with");
        ASSERT_MSG(ok, "an order of a model past the limit did not keep the "
                       "bits of the sweep it had");
    }
    PASS();
}

/**
 * Order zero is taken the new way, and counts what it counted.
 *
 * Every edge factor is exactly one at order zero, in either sweep, so
 * `M(0)` is the number of sequences the model can spell however it is
 * summed -- to rounding, since a layer's mass is still rescaled along the
 * way. The Hill number at zero is not a sweep at all (`path_count`).
 */
static void test_order_zero_counts_what_it_counted(void) {
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        double m_old = 0, m_new = 0, h_old = 0, h_new = 0;
        beam_tilted_take_partition_route(false);
        beam_live_cache_forget_sweeps(m);
        const BeamError a = beam_model_log_mellin(m, 0.0, &m_old);
        const BeamError b = beam_model_hill_number(m, 0.0, &h_old);
        beam_tilted_take_partition_route(true);
        beam_live_cache_forget_sweeps(m);
        const BeamError c = beam_model_log_mellin(m, 0.0, &m_new);
        const BeamError d = beam_model_hill_number(m, 0.0, &h_new);
        const double paths = beam_model_path_count_total(m);
        beam_model_destroy(m);
        ASSERT_MSG(a == BEAM_OK && b == BEAM_OK && c == BEAM_OK && d == BEAM_OK,
                   "a call at order zero failed");
        ASSERT_MSG(same_bits(h_old, h_new) && same_bits(h_new, paths),
                   "the Hill number at zero is not the path count");
        if (!(rel(m_new, m_old) < 1e-13 && rel(m_new, log(paths)) < 1e-13)) {
            printf("FAIL: %s: ln M(0) %a, was %a, ln(paths) %a\n",
                   KINDS[kk].name, m_new, m_old, log(paths));
            fail_count++;
            return;
        }
    }
    PASS();
}

/**
 * A Hill number falls as its order rises, down to one over the mode.
 *
 * `D_q` is non-increasing in `q` and tends, from above, to the reciprocal
 * of the largest probability. On this corpus the most frequent training
 * sequence is the mode, so at a large order `D_q` sits just above one over
 * its probability. The sweep the Hill number used to take on its own broke
 * both: on
 * the first model here `hill_number(3000)` returned 9,713, above
 * `hill_number(40) = 4.34`, where the answer is 4.19.
 */
static void test_a_hill_number_falls_as_its_order_rises(void) {
    static const double RISING[] = { 1.5, 2.0, 3.5, 8.0, 40.0, 300.0, 3000.0 };
    for (size_t kk = 0; kk < N_KINDS; ++kk) {
        if (KINDS[kk].alphabet != BEAM_ALPHABET_AA) continue;
        BeamModel *m = build(&KINDS[kk]);
        ASSERT_MSG(m != NULL, "model did not build");
        const double p_top = exp(beam_model_log_pseq(m, AA[0]));
        double before = INFINITY, last = 0.0;
        int ok = 1;
        for (int o = 0; o < 7 && ok; ++o) {
            double h = 0.0;
            ok = beam_model_hill_number(m, RISING[o], &h) == BEAM_OK
              && h <= before * (1.0 + 1e-12);
            if (!ok)
                printf("FAIL: %s: D(%g) = %.6g after %.6g at the order below\n",
                       KINDS[kk].name, RISING[o], h, before);
            before = last = h;
        }
        beam_model_destroy(m);
        if (!ok) { fail_count++; return; }
        /* D at the largest order against 1 / P(most frequent sequence):
         * never under it, and within a hundredth above (at q = 3000 it is
         * above by a factor p^(-1/2999), about 1.0005 here). */
        if (!(last * p_top > 1.0 - 1e-9 && last * p_top < 1.01)) {
            printf("FAIL: %s: D(3000) = %.6g, one over the top sequence %.6g\n",
                   KINDS[kk].name, last, 1.0 / p_top);
            fail_count++;
            return;
        }
    }
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\ntilted partition functions\n");
    RUN_TEST(test_a_tilt_is_the_tempered_models_partition_functions);
    RUN_TEST(test_the_answers_are_the_old_sweeps_to_rounding);
    RUN_TEST(test_the_transform_is_the_sum_of_the_partition_functions);
    RUN_TEST(test_a_hill_number_is_made_from_the_transform);
    RUN_TEST(test_the_bits_do_not_depend_on_threads_or_budget);
    RUN_TEST(test_orders_summed_together_are_the_orders_summed_alone);
    RUN_TEST(test_an_order_the_linear_sweep_cannot_carry_keeps_its_sweep);
    RUN_TEST(test_a_model_with_large_rows_keeps_its_sweeps);
    RUN_TEST(test_order_zero_counts_what_it_counted);
    RUN_TEST(test_a_hill_number_falls_as_its_order_rises);
    beam_tilted_take_partition_route(true);
    return beam_test_finish();
}
