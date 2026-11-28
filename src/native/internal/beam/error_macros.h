/**
 * @file error_macros.h
 * @brief Diagnosable failure macros.
 *
 * Named error_macros.h, not errors.h, because the public
 * include/beam/errors.h owns that path: -Iinclude precedes
 * -Isrc/native/internal, so an internal header of the same name would be
 * silently shadowed and every macro here would vanish into an implicit
 * declaration.
 *
 * Internal to src/native/. Not a public header and not installed.
 * Included through beam/internal.h, which is the umbrella every
 * translation unit still uses; include this directly only once the
 * owning file has been narrowed to it.
 */
#ifndef BEAM_INTERNAL_ERROR_MACROS_H
#define BEAM_INTERNAL_ERROR_MACROS_H

#include "beam/model.h"
/* NOT model_state.h. `BEAM_EBADLEN` was the only macro here that
 * dereferenced a model, and it took the whole model layout, the sparse-row
 * representation and the frozen-count representation into six translation
 * units that never mention a model: the four Poisson-binomial occupancy
 * files, `query/automaton.c` and `query/constraint.c`. None of them calls
 * it. The macro now lives beside the struct it reads. */

/* ── Diagnosable failures ────────────────────────────────────── */

/*
 * Every BEAM entry point returns an error CODE, and a bare code reaches Python
 * as "invalid argument" with nothing to act on. These attach the message that
 * `beam_error_message()` reports, so a caller learns which argument, which
 * length, or which table ran out.
 *
 * `__func__` names the function that refused, which for a static helper is the
 * helper: that is the more useful half of the answer, since the public entry
 * point is already obvious from the call site.
 */
#define BEAM_ENULL(what)                                                  \
    BEAM_FAIL(BEAM_ERR_NULL_ARG, "%s: %s must not be NULL", __func__, (what))

#define BEAM_ENOTBUILT()                                                  \
    BEAM_FAIL(BEAM_ERR_NOT_BUILT,                                               \
             "%s: the model is not finalized; observe sequences and call "    \
             "finalize before scoring or analysing it", __func__)

#define BEAM_ECOMPACTED(what)                                             \
    BEAM_FAIL(BEAM_ERR_NOT_BUILT,                                               \
             "%s: the model is compacted, so %s", __func__, (what))

#define BEAM_EALLOC(what)                                                 \
    BEAM_FAIL(BEAM_ERR_ALLOC, "%s: out of memory allocating %s", __func__, (what))

#define BEAM_ERANGE(...)                                                  \
    BEAM_FAIL(BEAM_ERR_PARAM_OUT_OF_RANGE, __VA_ARGS__)

#define BEAM_ENOPATHS(what)                                               \
    BEAM_FAIL(BEAM_ERR_NO_LIVE_PATHS, "%s: %s", __func__, (what))


/* ── The error a parallel loop is left with ──────────────────── */

/*
 * A loop whose iterations can each fail on their own -- one sweep per length,
 * one per pair of models -- cannot return at the first failure, so it keeps
 * one code and reports it after the loop. Which one must not depend on which
 * thread got there first, so it is the highest code any iteration met:
 * `BEAM_OK` is 0 and every error is above it.
 *
 * The accumulator is an `int` and not a `BeamError` because it is the
 * variable of an OpenMP `reduction(max:...)`, which wants an arithmetic type
 * and is not given an enum by every compiler. `BeamWorst` is that `int` with
 * its meaning in the name, and the two functions below are where the
 * conversions are written, once:
 *
 *     BeamWorst failed = BEAM_OK;
 *     #pragma omp parallel for reduction(max:failed) ...
 *     for (...) {
 *         const BeamError e = sweep(...);
 *         if (e != BEAM_OK) failed = beam_worst_of(failed, e);
 *     }
 *     if (failed != BEAM_OK)
 *         return BEAM_FAIL(beam_worst_error(failed), "...");
 *
 * A loop that runs on one thread and stops at its first failure needs none
 * of this and keeps a plain `BeamError`.
 */
typedef int BeamWorst;

/* `worst`, or `e` if that is above it. `BEAM_OK` never is. */
static inline BeamWorst beam_worst_of(BeamWorst worst, BeamError e) {
    return (int)e > worst ? (int)e : worst;
}

/* The code a loop was left with, as the error it is. */
static inline BeamError beam_worst_error(BeamWorst worst) {
    return (BeamError)worst;
}

#endif /* BEAM_INTERNAL_ERROR_MACROS_H */
