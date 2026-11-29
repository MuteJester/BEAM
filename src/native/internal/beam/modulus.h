/**
 * @file modulus.h
 * @brief |re + i im|, the same bits on every machine.
 *
 * WHY NOT `hypot`. It is accurate to under a unit in the last place, and
 * that is all it promises. glibc chooses its algorithm when the library is
 * compiled, by whether the target has a fused multiply-add, and there is no
 * run-time choice to pin: the baseline build of glibc 2.43 and the
 * x86-64-v3 build of the same version -- which Ubuntu 26.04 installs where
 * its package variants are enabled, as on GitHub's runners -- return doubles
 * one unit apart for the same arguments, and glibc 2.34 a third answer.
 * `log_mellin_line` ended in a `hypot`, the verification gate hashes that
 * array bit for bit, and the gate failed on a tree nobody had changed.
 *
 * WHAT THIS IS. Two multiplies, an add and a square root. IEEE 754 fixes the
 * result of each, and the core is compiled with contraction off, so no
 * library and no CPU has a say in the value. Within two units in the last
 * place of the true modulus (tests/native/test_modulus.c holds it to
 * `hypotl`); `hypot` is closer, by a margin nothing here reads.
 *
 * THE CORNERS. Squares overflow above about 1e154 and vanish below about
 * 1e-154, where the plain formula would return infinity or zero for a
 * modulus that is neither. Outside a band well inside both, the parts are
 * scaled by a power of two -- exact, so still nobody's choice -- and the
 * result scaled back. A sweep's sums are of order one and do not come near;
 * the corner is closed because a zero modulus is read as "no mass".
 */
#ifndef BEAM_INTERNAL_MODULUS_H
#define BEAM_INTERNAL_MODULUS_H

#include <math.h>

static inline double beam_modulus(double re, double im) {
    const double s = re * re + im * im;
    if (s >= 0x1p-900 && s <= 0x1p+1000) return sqrt(s);

    const double a = fabs(re), b = fabs(im);
    if (a == INFINITY || b == INFINITY) return INFINITY;
    const double big = a > b ? a : b;
    if (!(big > 0.0)) return a + b;          /* both zero, or NaN */
    int e;
    (void)frexp(big, &e);                    /* big = f * 2^e, 1/2 <= f < 1 */
    const double x = ldexp(re, -e), y = ldexp(im, -e);
    return ldexp(sqrt(x * x + y * y), e);
}

#endif
