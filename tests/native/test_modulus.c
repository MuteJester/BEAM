/**
 * @file test_modulus.c
 * @brief The modulus of a complex number, the same bits on every machine.
 *
 * `beam_modulus` (beam/modulus.h) replaces libm's `hypot` where a complex
 * sum's modulus is taken. `hypot` is accurate everywhere and the same
 * nowhere in particular: glibc chooses its algorithm when the library is
 * compiled, so two builds of one glibc version -- the baseline one and the
 * x86-64-v3 one a distribution may install instead -- return values one unit
 * in the last place apart for the same arguments, and a number hashed bit
 * for bit agrees between machines only by luck.
 *
 * These tests pin
 *
 *   - the bits: the root of the summed squares, in operations IEEE 754
 *     fixes the result of, with four values recorded from a run where the
 *     two library builds disagreed;
 *   - the accuracy: within two units in the last place of the true modulus
 *     over the whole range of doubles;
 *   - the corners: parts whose squares overflow or vanish, zeros,
 *     infinities and NaN.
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
#include "../../src/native/internal/beam/modulus.h"

#include "test_utils.h"

/* A small generator of its own, so the values do not move with the C library. */
static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
/** A double with a random mantissa and sign and an exponent in [lo, hi]. */
static double random_double(int lo, int hi) {
    const double f = 1.0 + (double)(next_u64() >> 11) * 0x1p-53;
    const int e = lo + (int)(next_u64() % (uint64_t)(hi - lo + 1));
    const double v = ldexp(f, e);
    return (next_u64() & 1u) ? -v : v;
}

/** How far `got` is from `want`, in units in the last place of `want`. */
static double ulps(double got, long double want) {
    int e;
    (void)frexpl(want, &e);
    /* Among the subnormals the step no longer shrinks with the value. */
    const long double ulp = ldexpl(1.0L, e - 53 > -1074 ? e - 53 : -1074);
    return (double)(fabsl((long double)got - want) / ulp);
}

/**
 * The bits are the root of the summed squares.
 *
 * Four pairs taken from the end of a complex line sweep, where the baseline
 * and x86-64-v3 builds of glibc 2.43 returned different `hypot`s for three
 * of them. The values here are what plain multiplies, an add and a square
 * root give, which no library has a say in; on the first build `hypot`
 * itself misses the third and the fourth.
 */
static void test_the_bits_are_the_root_of_the_summed_squares(void) {
    static const double pinned[4][3] = {
        { 0x1.144585b1eb9cfp-21, -0x1.e4e5fa07590e4p-25, 0x1.15edc8df674eep-21},
        { 0x1.3fa6a1130b21ap-1,   0x1.aa3612cad1708p+2,  0x1.ac147d56ecde8p+2 },
        { 0x1.fa9dd7705c835p+3,  -0x1.2522b84ead816p+2,  0x1.07b231b394334p+4 },
        {-0x1.bc405011ba8d9p-3,   0x1.e7c32954b5f79p-1,  0x1.f43f3b149c3f1p-1 },
    };
    for (int k = 0; k < 4; ++k) {
        const double got = beam_modulus(pinned[k][0], pinned[k][1]);
        if (got != pinned[k][2]) {
            printf("FAIL: pair %d: %a, recorded %a\n", k, got, pinned[k][2]);
            fail_count++;
            return;
        }
    }
    uint32_t wrong = 0;
    for (int k = 0; k < 200000; ++k) {
        /* Volatile, so the compiler computes these and does not fold them. */
        volatile double re = random_double(-300, 300), im = random_double(-300, 300);
        volatile double sq = re * re;
        volatile double sum = sq + im * im;
        if (beam_modulus(re, im) != sqrt(sum)) wrong++;
    }
    ASSERT_MSG(wrong == 0u, "an ordinary pair is not the root of its summed squares");
    PASS();
}

/**
 * Within two units in the last place of the true modulus, everywhere.
 *
 * Against `hypotl` in the 64-bit mantissa of a long double: parts of like
 * and of very different size, and exponents out to where a square overflows
 * or underflows on its own.
 */
static void test_the_modulus_is_within_two_ulp(void) {
    double worst = 0.0, wr = 0.0, wi = 0.0;
    for (int k = 0; k < 400000; ++k) {
        const int centre = -1000 + (int)(next_u64() % 2001u);
        const int spread = (int)(next_u64() % 60u);
        int lo = centre - spread, hi = centre + spread;
        if (lo < -1021) lo = -1021;
        if (hi > 1022) hi = 1022;
        const double re = random_double(lo, hi), im = random_double(lo, hi);
        const long double want = hypotl((long double)re, (long double)im);
        if (want > (long double)DBL_MAX) continue;
        const double u = ulps(beam_modulus(re, im), want);
        if (u > worst) { worst = u; wr = re; wi = im; }
    }
    printf("    worst %.2f ulp at (%a, %a)\n", worst, wr, wi);
    ASSERT_MSG(worst < 2.0, "the modulus is more than two ulp from the truth");
    PASS();
}

/**
 * Parts whose squares overflow, or vanish, still have a modulus.
 *
 * The plain formula returns infinity for (1e200, 1e200) and zero for
 * (1e-200, 1e-200). A sweep's sums are scaled to order one and never come
 * near either, but a modulus of zero is read as "no mass here", so the
 * corner is closed rather than argued away.
 */
static void test_squares_that_overflow_or_vanish_still_have_a_modulus(void) {
    static const double pairs[][2] = {
        {1e200, 1e200}, {-3e250, 4e250}, {1e-200, 1e-200}, {3e-250, -4e-250},
        {0x1p-1040, 0x1p-1041}, {DBL_MIN, DBL_MIN}, {1e300, 1e-300},
        {DBL_MAX / 2.0, DBL_MAX / 2.0},
    };
    for (size_t k = 0; k < sizeof pairs / sizeof pairs[0]; ++k) {
        const double got = beam_modulus(pairs[k][0], pairs[k][1]);
        const long double want = hypotl((long double)pairs[k][0], (long double)pairs[k][1]);
        const double u = ulps(got, want);
        if (!(got > 0.0) || !isfinite(got) || !(u < 2.0)) {
            printf("FAIL: (%a, %a): %a, true %La, %.2f ulp\n",
                   pairs[k][0], pairs[k][1], got, want, u);
            fail_count++;
            return;
        }
    }
    /* Among the subnormals an ulp is a fixed step, so the bound is the step. */
    const double tiny = beam_modulus(3.0 * 0x1p-1074, 4.0 * 0x1p-1074);
    ASSERT_MSG(fabs(tiny - 5.0 * 0x1p-1074) <= 0x1p-1074,
               "the modulus of a subnormal pair is off by more than one step");
    ASSERT_MSG(isinf(beam_modulus(DBL_MAX, DBL_MAX)),
               "a modulus too large for a double is not infinity");
    PASS();
}

/** Zeros, a lone part, infinities and NaN. */
static void test_zeros_infinities_and_nan(void) {
    ASSERT_MSG(beam_modulus(0.0, 0.0) == 0.0, "|0| is not 0");
    ASSERT_MSG(beam_modulus(-0.0, 0.0) == 0.0, "|-0| is not 0");
    ASSERT_MSG(beam_modulus(0.0, -5.0) == 5.0, "a lone imaginary part is not its size");
    ASSERT_MSG(beam_modulus(-7.25, 0.0) == 7.25, "a lone real part is not its size");
    ASSERT_MSG(beam_modulus(3.0, 4.0) == 5.0, "|3 + 4i| is not 5");
    ASSERT_MSG(isinf(beam_modulus(INFINITY, 1.0)) && beam_modulus(INFINITY, 1.0) > 0.0,
               "an infinite part does not give infinity");
    ASSERT_MSG(isinf(beam_modulus(2.0, -INFINITY)), "an infinite part does not give infinity");
    ASSERT_MSG(isnan(beam_modulus(NAN, 1.0)), "NaN in, not NaN out");
    ASSERT_MSG(isnan(beam_modulus(1.0, NAN)), "NaN in, not NaN out");
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\nthe modulus of a complex number\n");
    RUN_TEST(test_the_bits_are_the_root_of_the_summed_squares);
    RUN_TEST(test_the_modulus_is_within_two_ulp);
    RUN_TEST(test_squares_that_overflow_or_vanish_still_have_a_modulus);
    RUN_TEST(test_zeros_infinities_and_nan);
    return beam_test_finish();
}
