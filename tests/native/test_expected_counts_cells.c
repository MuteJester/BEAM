/**
 * @file test_expected_counts_cells.c
 * @brief Every expected count is the sum the serial sweep makes, to the bit.
 *
 * `beam_model_expected_counts` adds one number per edge of the trellis into
 * the table cell that edge would have incremented in training. A cell that
 * several lengths reach is a floating-point sum of several terms, and a
 * floating-point sum depends on the order it is taken in, so "the same
 * answer" has one meaning here: the same terms, added to each cell in the
 * same order.
 *
 * That order is written out below as the reference, in the plainest form it
 * has: lengths ascending, layers ascending, states ascending, residues
 * ascending, one `+=` per edge into a table the shape of the model's own. It
 * is slow and it holds the whole dense table, which is why it is here and not
 * in the library. The library is free to reach the same cells any way it
 * likes -- in parallel, through any layout -- provided each cell receives its
 * terms in that order, and these tests are what holds it to that.
 *
 * Three things are pinned:
 *
 *   - every block, row for row and bit for bit, is the reference's, for one
 *     length and for the pooled answer, over both alphabets and with layers
 *     both shorter and longer than the context;
 *   - the answer does not depend on how many threads computed it;
 *   - a row no mass reaches is left out of the answer rather than returned as
 *     a row of zeros, which is what the reference does by never creating it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/math_internal.h"
#include "../../src/native/internal/beam/fb_sweep.h"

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

static BeamModel *build(BeamAlphabet alphabet, uint32_t order,
                        uint32_t max_length, const char **seqs, uint32_t n,
                        double weight) {
    BeamModelConfig cfg;
    beam_model_config_default_for(alphabet, &cfg);
    cfg.order = order;
    cfg.max_length = max_length;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    double *w = (double *)malloc((size_t)n * sizeof(double));
    if (!w) { beam_model_destroy(m); return NULL; }
    for (uint32_t i = 0; i < n; ++i) w[i] = weight * (double)(1u + i % 7u);
    const bool ok = beam_model_observe(m, seqs, w, n) == BEAM_OK
                 && beam_model_finalize(m) == BEAM_OK;
    free(w);
    if (!ok) { beam_model_destroy(m); return NULL; }
    return m;
}

/* ── The reference: the serial sweep, into the dense table ───── */

typedef struct {
    double  *cell[2];     /* [max_len * n_ctx * R], the table's own shape */
    uint8_t *made[2];     /* [max_len * n_ctx], a row an edge has reached */
} Dense;

static void dense_free(Dense *d) {
    for (int a = 0; a < 2; ++a) { free(d->cell[a]); free(d->made[a]); }
    memset(d, 0, sizeof *d);
}

static bool dense_new(const BeamModel *m, Dense *d) {
    const size_t rows = (size_t)m->max_len * m->n_ctx;
    memset(d, 0, sizeof *d);
    for (int a = 0; a < 2; ++a) {
        d->cell[a] = (double *)calloc(rows * m->n_residues, sizeof(double));
        d->made[a] = (uint8_t *)calloc(rows, 1u);
        if (!d->cell[a] || !d->made[a]) { dense_free(d); return false; }
    }
    return true;
}

static void put(const BeamModel *m, Dense *d, BeamDir dir, uint32_t row,
                uint32_t x, double g) {
    d->made[dir][row] = 1u;
    d->cell[dir][(size_t)row * m->n_residues + x] += g;
}

/* One length's edge posterior, added in the serial order. */
static bool reference_one_length(const BeamModel *m, uint32_t len,
                                 double weight, Dense *d) {
    const uint32_t A = m->n_alphabet, R = m->n_residues, S = m->n_states;
    const uint32_t SK = m->state_shift, K = m->state_order, nc = m->n_ctx;

    BeamMemAccount pool;
    memset(&pool, 0, sizeof pool);
    BeamFBWork k;
    if (beam_fb_alloc(m, len, &k, &pool) != BEAM_OK) return false;
    if (beam_fb_betas(m, len, NULL, k.beta, k.w) != BEAM_OK) {
        beam_fb_free(&k);
        return false;
    }
    const double logz = k.beta[0][S - 1u];
    bool ok = isfinite(logz);

    for (uint32_t s = 0; s < S; ++s) k.cur[s] = -INFINITY;
    k.cur[S - 1u] = 0.0;
    for (uint32_t i = 0; i < len && ok; ++i) {
        beam_layer_weights(m, i, len, k.w, NULL);
        const bool settle_back = (i >= K);
        const uint32_t r = settle_back ? (len - 1u - (i - K)) : 0u;
        const double *bn = k.beta[i + 1];
        for (uint32_t s = 0; s < S; ++s) {
            if (k.cur[s] == -INFINITY) continue;
            const double la = k.cur[s] - logz;
            const double *row = k.w + (size_t)s * R;
            const uint32_t base = (s % SK) * A;
            const uint32_t fw = beam_row(m, i, s % nc);
            const uint32_t scored = beam_state_oldest(s, SK);
            const bool back = settle_back && scored < R;
            for (uint32_t x = 0; x < R; ++x) {
                if (row[x] == -INFINITY) continue;
                const double nb = bn[base + x];
                if (nb == -INFINITY) continue;
                const double g = weight * exp(la + row[x] + nb);
                if (g == 0.0) continue;
                put(m, d, BEAM_FWD, fw, x, g);
                if (!back) continue;
                const uint32_t bw = beam_row(m, r,
                    beam_ctx_backward_counts_from_state(s, x, K, m->order, A));
                put(m, d, BEAM_BWD, bw, scored, g);
            }
        }
        if (!beam_fb_advance(m, k.w, k.cur, k.next, 0u, R)) { ok = false; break; }
        double *tmp = k.cur; k.cur = k.next; k.next = tmp;
    }

    if (ok) {
        beam_tail_weights(m, len, k.tail);
        const uint32_t n_tail = (K < len) ? K : len;
        for (uint32_t s = 0; s < S; ++s) {
            if (k.cur[s] == -INFINITY || k.tail[s] == -INFINITY) continue;
            const double g = weight * exp(k.cur[s] + k.tail[s] - logz);
            if (g == 0.0) continue;
            uint8_t slot[BEAM_MAX_ORDER + 1];
            uint32_t q = s;
            for (int32_t t = (int32_t)K - 1; t >= 0; --t) {
                slot[t] = (uint8_t)(q % A);
                q /= A;
            }
            for (uint32_t rr = 0; rr < n_tail; ++rr) {
                const uint32_t pos = K - 1u - rr;
                const uint32_t scored = slot[pos];
                if (scored >= R) break;
                uint32_t cw = 0;
                for (uint32_t j = m->order; j >= 1u; --j)
                    cw = cw * A + ((j <= rr) ? slot[pos + j] : m->none_idx);
                put(m, d, BEAM_BWD, beam_row(m, rr, cw), scored, g);
            }
        }
    }
    beam_fb_free(&k);
    return ok;
}

/* The whole reference answer for `length`, 0 for the pooled one. */
static bool reference(const BeamModel *m, uint32_t length, Dense *d) {
    if (!dense_new(m, d)) return false;
    if (length != 0u) return reference_one_length(m, length, 1.0, d);
    for (uint32_t L = 1; L <= m->max_len; ++L) {
        if (!beam_length_live(m, L)) continue;
        const double pi = exp(m->log_pi[L]);
        if (pi == 0.0) continue;
        if (!reference_one_length(m, L, pi, d)) return false;
    }
    return true;
}

/* Rows the reference made, in one direction. */
static uint32_t made_rows(const BeamModel *m, const Dense *d, int dir) {
    uint32_t n = 0;
    for (size_t row = 0; row < (size_t)m->max_len * m->n_ctx; ++row)
        n += d->made[dir][row];
    return n;
}

/* Rows the trellis can form at all: R^min(depth, order) per depth. */
static uint64_t formable_rows(const BeamModel *m, uint32_t depths) {
    uint64_t rows = 0;
    for (uint32_t d = 0; d < depths; ++d) {
        uint64_t n = 1;
        for (uint32_t k = 0; k < d && k < m->order; ++k) n *= m->n_residues;
        rows += n;
    }
    return rows;
}

/**
 * Is the library's answer the reference's, row for row and bit for bit?
 * Writes what differs to `why`.
 */
static bool same_answer(const BeamModel *m, const Dense *d,
                        const BeamExpectedCounts *ec, char *why, size_t n_why) {
    const uint32_t R = m->n_residues;
    for (int dir = 0; dir < 2; ++dir) {
        const BeamCountBlock *b = &ec->block[dir];
        const uint32_t want = made_rows(m, d, dir);
        if (b->n_rows != want) {
            snprintf(why, n_why, "direction %d has %u rows, the serial sweep "
                     "makes %u", dir, (unsigned)b->n_rows, (unsigned)want);
            return false;
        }
        uint32_t at = 0;
        for (size_t row = 0; row < (size_t)m->max_len * m->n_ctx; ++row) {
            if (!d->made[dir][row]) continue;
            if (b->rows[at] != (uint32_t)row) {
                snprintf(why, n_why, "direction %d, row %u of the answer is "
                         "table row %u, the serial sweep's is %u", dir,
                         (unsigned)at, (unsigned)b->rows[at], (unsigned)row);
                return false;
            }
            const double *got = b->counts + (size_t)at * R;
            const double *ref = d->cell[dir] + row * R;
            if (memcmp(got, ref, (size_t)R * sizeof(double)) != 0) {
                uint32_t x = 0;
                while (memcmp(&got[x], &ref[x], sizeof(double)) == 0) ++x;
                snprintf(why, n_why, "direction %d, table row %u, residue %u: "
                         "%.17g, the serial sweep gives %.17g", dir,
                         (unsigned)row, (unsigned)x, got[x], ref[x]);
                return false;
            }
            ++at;
        }
    }
    return true;
}

/* Compare one call with its reference. Returns false and prints on a miss. */
static bool agrees(const BeamModel *m, const char *name, uint32_t length) {
    Dense d;
    BeamExpectedCounts ec;
    char why[256] = "";
    bool ok = reference(m, length, &d);
    if (!ok) snprintf(why, sizeof why, "the reference sweep failed");
    if (ok) {
        ok = beam_model_expected_counts(m, length, &ec) == BEAM_OK;
        if (!ok) snprintf(why, sizeof why, "%s", beam_error_message());
        else {
            ok = same_answer(m, &d, &ec, why, sizeof why);
            beam_model_expected_counts_free(&ec);
        }
    }
    dense_free(&d);
    if (!ok) printf("    %s, length %u: %s\n", name, (unsigned)length, why);
    return ok;
}

/* ── The tests ───────────────────────────────────────────────── */

/**
 * Bit for bit the serial sweep's, on every kind of call.
 *
 * Lengths below, at and above the order are all here because they take
 * different paths: a walk shorter than the context never settles a
 * C-anchored score before the sink, and one longer settles one per layer.
 * Several threads, so that whatever the library does in parallel is what is
 * being compared.
 */
static void test_every_cell_is_the_sum_the_serial_sweep_makes(void) {
    const int threads_before = beam_model_threads();
    beam_model_set_threads(4);
    beam_model_set_memory_budget(0);
    struct { const char *name; BeamModel *m; } models[3] = {
        { "amino acids, order 2",
          build(BEAM_ALPHABET_AA, 2u, 12u, AA, N_AA, 1.0) },
        { "amino acids, order 3",
          build(BEAM_ALPHABET_AA, 3u, 9u, AA, N_AA, 1.0) },
        { "nucleotides, order 4",
          build(BEAM_ALPHABET_NT, 4u, 20u, NT, N_NT, 1.0) },
    };
    uint32_t wrong = 0, compared = 0;
    for (int k = 0; k < 3; ++k) {
        BeamModel *m = models[k].m;
        if (!m) { printf("    %s did not build\n", models[k].name); ++wrong; continue; }
        const uint32_t K = m->order;
        const uint32_t lengths[6] = { 0u, 1u, K - 1u, K, K + 1u, m->max_len };
        for (int j = 0; j < 6; ++j) {
            if (lengths[j] != 0u && !beam_length_live(m, lengths[j])) continue;
            ++compared;
            if (!agrees(m, models[k].name, lengths[j])) ++wrong;
        }
        beam_model_destroy(m);
    }
    beam_model_set_threads(threads_before);
    ASSERT_MSG(compared >= 15u, "too few lengths were live to compare");
    ASSERT_MSG(wrong == 0, "an expected count is not the serial sweep's");
    PASS();
}

/** The same bytes whether one thread computed them or several. */
static void test_the_answer_does_not_depend_on_the_thread_count(void) {
    const int threads_before = beam_model_threads();
    beam_model_set_memory_budget(0);
    BeamModel *m = build(BEAM_ALPHABET_AA, 3u, 9u, AA, N_AA, 1.0);
    ASSERT_MSG(m, "model did not build");

    BeamExpectedCounts one, many;
    beam_model_set_threads(1);
    const BeamError e1 = beam_model_expected_counts(m, 0u, &one);
    bool same = e1 == BEAM_OK;
    static const int counts[3] = { 2, 3, 8 };
    for (int t = 0; t < 3 && same; ++t) {
        beam_model_set_threads(counts[t]);
        if (beam_model_expected_counts(m, 0u, &many) != BEAM_OK) {
            same = false;
            break;
        }
        for (int dir = 0; dir < 2 && same; ++dir) {
            const BeamCountBlock *a = &one.block[dir], *b = &many.block[dir];
            same = a->n_rows == b->n_rows
                && memcmp(a->rows, b->rows,
                          (size_t)a->n_rows * sizeof(uint32_t)) == 0
                && memcmp(a->counts, b->counts, (size_t)a->n_rows
                          * one.n_residues * sizeof(double)) == 0;
        }
        beam_model_expected_counts_free(&many);
    }
    const uint32_t rows = e1 == BEAM_OK ? one.block[0].n_rows : 0u;
    if (e1 == BEAM_OK) beam_model_expected_counts_free(&one);
    beam_model_destroy(m);
    beam_model_set_threads(threads_before);
    ASSERT_MSG(e1 == BEAM_OK, beam_error_message());
    ASSERT_MSG(rows > 0u, "the model produced no rows, so this proves nothing");
    ASSERT_MSG(same, "the expected counts changed with the thread count");
    PASS();
}

/**
 * A row no mass reaches is not in the answer.
 *
 * Weights this large make an unseen residue so improbable that the posterior
 * of every edge through some rows underflows to exactly zero. The serial
 * sweep skips a zero and so never creates those rows; an answer laid out by
 * the trellis's shape has a place for them, and has to leave them out.
 */
static void test_a_row_no_mass_reaches_is_left_out(void) {
    const int threads_before = beam_model_threads();
    beam_model_set_threads(4);
    beam_model_set_memory_budget(0);
    static const char *ONE[2] = {
        "ACGTACGTACGTACGTACGTACGTACGTAC", "ACGTACGTACGTACGTACGTACGTACGTACGT",
    };
    BeamModel *m = build(BEAM_ALPHABET_NT, 3u, 32u, ONE, 2u, 1e120);
    ASSERT_MSG(m, "model did not build");

    Dense d;
    const bool ref_ok = reference(m, 0u, &d);
    const uint32_t made = ref_ok ? made_rows(m, &d, 0) : 0u;
    const uint64_t formable = formable_rows(m, m->max_len);
    BeamExpectedCounts ec;
    char why[256] = "";
    bool same = false;
    const BeamError err = ref_ok ? beam_model_expected_counts(m, 0u, &ec)
                                 : BEAM_OK;
    if (ref_ok && err == BEAM_OK) {
        same = same_answer(m, &d, &ec, why, sizeof why);
        beam_model_expected_counts_free(&ec);
    }
    if (why[0]) printf("    %s\n", why);
    dense_free(&d);
    beam_model_destroy(m);
    beam_model_set_threads(threads_before);

    ASSERT_MSG(ref_ok, "the reference sweep failed");
    ASSERT_MSG(made > 0u && made < formable,
               "every row the trellis can form received mass, so nothing was "
               "left out and this proves nothing");
    ASSERT_MSG(err == BEAM_OK, beam_error_message());
    ASSERT_MSG(same, "the answer is not the serial sweep's when some rows "
                     "receive no mass");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("expected-count cells\n");
    RUN_TEST(test_every_cell_is_the_sum_the_serial_sweep_makes);
    RUN_TEST(test_the_answer_does_not_depend_on_the_thread_count);
    RUN_TEST(test_a_row_no_mass_reaches_is_left_out);
    return beam_test_finish();
}
