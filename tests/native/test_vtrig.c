/**
 * @file test_vtrig.c
 * @brief The line sweeps' sine, cosine and exponential against long double.
 *
 * `beam_sincos_many` replaces libm's sincos in the line sweep, where each edge
 * needs a handful per stretch and libm's had become a third of the line's
 * time. It must be as good as libm where the sweep uses it: angles up to
 * about 1e5 radians (t up to ~1e3, an edge's log-weight up to ~1e2), within
 * two units in the last place of 1, and exactly right where the sweep leans
 * on exactness -- sin 0 = 0 and cos 0 = 1, which is what makes t = 0 real.
 * It must also give the same bits however many angles a call is handed,
 * since a call covers one target's edges and that count varies.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"

static char msg[256];

#include "test_utils.h"

static double worst_error(const double *x, size_t n) {
    double *s = malloc(n * sizeof *s), *c = malloc(n * sizeof *c);
    beam_sincos_many(x, s, c, n);
    double worst = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const long double xs = sinl((long double)x[k]), xc = cosl((long double)x[k]);
        const double es = (double)fabsl((long double)s[k] - xs);
        const double ec = (double)fabsl((long double)c[k] - xc);
        if (es > worst) { worst = es; snprintf(msg, sizeof msg, "sin(%.17g)", x[k]); }
        if (ec > worst) { worst = ec; snprintf(msg, sizeof msg, "cos(%.17g)", x[k]); }
    }
    free(s); free(c);
    return worst;
}

static void test_random_angles_within_two_ulp(void) {
    enum { N = 400000 };
    double *x = malloc(N * sizeof *x);
    uint64_t st = 12345u;
    const double scales[] = {1e-8, 1.0, 10.0, 1e3, 1e5};
    for (size_t k = 0; k < N; ++k) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const double u = (double)(st >> 11) / 9007199254740992.0;   /* [0,1) */
        x[k] = (2.0 * u - 1.0) * scales[k % 5];
    }
    const double worst = worst_error(x, N);
    printf("    worst %.2e (%.2f ulp of 1) at %s\n", worst, worst / DBL_EPSILON, msg);
    free(x);
    ASSERT_MSG(worst <= 2.0 * DBL_EPSILON, "an angle lost more than two ulp");
    PASS();
}

static void test_near_multiples_of_half_pi(void) {
    /* The reduction's hard cases: x within a few ulp of k pi/2, where the
     * reduced angle is tiny and everything rests on pi/2's lower bits. */
    enum { K = 2000, D = 9 };
    double *x = malloc((size_t)K * D * sizeof *x);
    size_t n = 0;
    for (int k = -K / 2; k < K / 2; ++k) {
        const double m = (double)k * 1.57079632679489661923 * 37.0;
        double y = m;
        for (int d = 0; d < 4; ++d) y = nextafter(y, -INFINITY);
        for (int d = 0; d < D; ++d) { x[n++] = y; y = nextafter(y, INFINITY); }
    }
    const double worst = worst_error(x, n);
    printf("    worst %.2e (%.2f ulp of 1) at %s\n", worst, worst / DBL_EPSILON, msg);
    free(x);
    ASSERT_MSG(worst <= 2.0 * DBL_EPSILON, "a near-multiple of pi/2 lost digits");
    PASS();
}

static void test_zero_is_exact(void) {
    const double x[] = {0.0, -0.0};
    double s[2], c[2];
    beam_sincos_many(x, s, c, 2);
    ASSERT_MSG(s[0] == 0.0 && s[1] == 0.0 && c[0] == 1.0 && c[1] == 1.0,
               "sin 0 or cos 0 is not exact");
    PASS();
}

static void test_bits_do_not_depend_on_the_call_size(void) {
    enum { N = 67 };
    double x[N], s1[N], c1[N], s2[N], c2[N];
    for (int k = 0; k < N; ++k) x[k] = 0.37 * k * k - 11.0 * k + 0.5;
    beam_sincos_many(x, s1, c1, N);
    for (int k = 0; k < N; ++k) beam_sincos_many(x + k, s2 + k, c2 + k, 1);
    ASSERT_MSG(memcmp(s1, s2, sizeof s1) == 0 && memcmp(c1, c2, sizeof c1) == 0,
               "an angle's bits moved with how many came with it");
    PASS();
}

static void test_beyond_the_reduction_range(void) {
    /* Past the three-part reduction's range the result must still be right
     * (it falls back to libm), never silently wrong. */
    const double x[] = {3e6, -7.5e7, 1e12, 1e300};
    double s[4], c[4];
    beam_sincos_many(x, s, c, 4);
    int ok = 1;
    for (int k = 0; k < 4; ++k) ok &= (s[k] == sin(x[k]) && c[k] == cos(x[k]));
    ASSERT_MSG(ok, "a large angle was not handed to libm");
    PASS();
}

/* ── exp, eight at a time ────────────────────────────────────── */

static void test_exp_within_two_ulp(void) {
    /* The real-order sweep's edge factors exp(q w - qmax) lie in
     * [-inf, 0]; anything below the smallest normal double is flushed. */
    enum { N = 400000 };
    double *x = malloc(N * sizeof *x), *y = malloc(N * sizeof *y);
    uint64_t st = 777u;
    for (size_t k = 0; k < N; ++k) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const double u = (double)(st >> 11) / 9007199254740992.0;
        const double span = (k % 3 == 0) ? 1.0 : (k % 3 == 1) ? 40.0 : 708.0;
        x[k] = -u * span + (k % 7 == 0 ? 0.5 : 0.0);
    }
    beam_exp_many(x, y, N);
    double worst = 0.0;
    for (size_t k = 0; k < N; ++k) {
        const long double want = expl((long double)x[k]);
        const double rel = (double)fabsl(((long double)y[k] - want) / want);
        if (rel > worst) { worst = rel; snprintf(msg, sizeof msg, "exp(%.17g)", x[k]); }
    }
    printf("    worst %.2e relative (%.2f ulp) at %s\n", worst, worst / DBL_EPSILON, msg);
    free(x); free(y);
    ASSERT_MSG(worst <= 2.0 * DBL_EPSILON, "an exponential lost more than two ulp");
    PASS();
}

static void test_exp_is_exact_at_zero_and_flushes_below_the_normals(void) {
    const double x[] = {0.0, -0.0, -708.5, -800.0, -INFINITY, -708.3};
    double y[6];
    beam_exp_many(x, y, 6);
    ASSERT_MSG(y[0] == 1.0 && y[1] == 1.0, "exp 0 is not exactly 1");
    ASSERT_MSG(y[2] == 0.0 && y[3] == 0.0 && y[4] == 0.0,
               "below the smallest normal double is not flushed to 0");
    ASSERT_MSG(y[5] >= DBL_MIN && fabs(y[5] / exp(-708.3) - 1.0) < 1e-15,
               "just above the flush the value is wrong");
    PASS();
}

static void test_exp_bits_do_not_depend_on_the_call_size(void) {
    enum { N = 67 };
    double x[N], y1[N], y2[N];
    for (int k = 0; k < N; ++k) x[k] = -0.37 * k * k + 0.25;
    beam_exp_many(x, y1, N);
    for (int k = 0; k < N; ++k) beam_exp_many(x + k, y2 + k, 1);
    ASSERT_MSG(memcmp(y1, y2, sizeof y1) == 0,
               "an exponential's bits moved with how many came with it");
    PASS();
}

/* vm_exp8 one lane at a time, in scalar arithmetic: the same operations in
 * the same order, with the two decisions written as the comparisons they are.
 * This is the definition; the vector code is an implementation of it. */
static double exp_one_lane(double x) {
    const double lim = -708.3964185322641, toint = 6755399441055744.0;
    const int under = x < lim;
    const double xc = under ? lim : x;
    const double kd = xc * 1.44269504088896338700e+00 + toint;
    const double fn = kd - toint;
    const double r = (xc - fn * 6.93147180369123816490e-01)
                   - fn * 1.90821492927058770002e-10;
    double p = r * (1.0 / 6227020800.0) + (1.0 / 479001600.0);
    p = p * r + (1.0 / 39916800.0);
    p = p * r + (1.0 / 3628800.0);
    p = p * r + (1.0 / 362880.0);
    p = p * r + (1.0 / 40320.0);
    p = p * r + (1.0 / 5040.0);
    p = p * r + (1.0 / 720.0);
    p = p * r + (1.0 / 120.0);
    p = p * r + (1.0 / 24.0);
    p = p * r + (1.0 / 6.0);
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    int64_t kb, tb;
    memcpy(&kb, &kd, sizeof kb); memcpy(&tb, &toint, sizeof tb);
    const uint64_t two = (uint64_t)(kb - tb + 1023) << 52;
    double two_n;
    memcpy(&two_n, &two, sizeof two_n);
    return under ? 0.0 : p * two_n;
}

static void test_exp_is_its_scalar_definition_in_every_lane(void) {
    /* The inputs a comparison could get wrong: either side of the flush,
     * the flush itself, both zeros, both infinities, and NaN with either
     * sign -- which is below nothing, so it must come out NaN, not 0. */
    const double lim = -708.3964185322641;
    double neg_nan = NAN;
    uint64_t nb;
    memcpy(&nb, &neg_nan, sizeof nb);
    nb |= 0x8000000000000000ull;
    memcpy(&neg_nan, &nb, sizeof nb);
    double pos_nan;
    nb &= 0x7fffffffffffffffull;
    memcpy(&pos_nan, &nb, sizeof nb);
    const double special[] = {
        lim, nextafter(lim, 0.0), nextafter(lim, -INFINITY), lim * 2.0,
        0.0, -0.0, DBL_MIN, -DBL_MIN, 4.9e-324, -4.9e-324, 1.0, -1.0,
        -INFINITY, INFINITY, pos_nan, neg_nan, -DBL_MAX, 700.0, -745.2,
    };
    enum { NS = sizeof special / sizeof special[0], N = 20000 + NS };
    double *x = malloc(N * sizeof *x), *y = malloc(N * sizeof *y);
    uint64_t st = 4242u;
    for (size_t k = 0; k < N - NS; ++k) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        x[k] = -((double)(st >> 11) / 9007199254740992.0) * 760.0 + 5.0;
    }
    /* The special values are spread over all eight lanes. */
    for (size_t k = 0; k < NS; ++k) x[N - NS + k] = special[k];
    beam_exp_many(x, y, N);
    size_t bad = 0, flushed = 0, nans = 0;
    for (size_t k = 0; k < N; ++k) {
        const double want = exp_one_lane(x[k]);
        if (isnan(want) || isnan(y[k])) {
            nans += isnan(y[k]) ? 1u : 0u;
            if (!(isnan(want) && isnan(y[k]))) {
                if (!bad++) snprintf(msg, sizeof msg, "exp(%.17g): got %.17g, "
                                     "the definition gives %.17g", x[k], y[k], want);
            }
            continue;
        }
        if (want == 0.0) flushed++;
        if (memcmp(&want, &y[k], sizeof want) != 0 && !bad++)
            snprintf(msg, sizeof msg, "exp(%.17g): got %a, the definition gives %a",
                     x[k], y[k], want);
    }
    free(x); free(y);
    if (bad) printf("    %zu lanes differ; first: %s\n", bad, msg);
    ASSERT_MSG(bad == 0, "a lane is not what the scalar definition gives");
    ASSERT_MSG(flushed > 100, "the inputs were meant to reach the flush");
    ASSERT_MSG(nans >= 2, "and to carry a NaN of each sign through");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("Vector sine and cosine for the line sweep\n");
    RUN_TEST(test_random_angles_within_two_ulp);
    RUN_TEST(test_near_multiples_of_half_pi);
    RUN_TEST(test_zero_is_exact);
    RUN_TEST(test_bits_do_not_depend_on_the_call_size);
    RUN_TEST(test_beyond_the_reduction_range);
    RUN_TEST(test_exp_within_two_ulp);
    RUN_TEST(test_exp_is_exact_at_zero_and_flushes_below_the_normals);
    RUN_TEST(test_exp_bits_do_not_depend_on_the_call_size);
    RUN_TEST(test_exp_is_its_scalar_definition_in_every_lane);
    return beam_test_finish();
}
