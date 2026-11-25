/**
 * @file check.h
 * @brief Invariants: checked in a checked build, free in every other.
 *
 * This library states a great many things about itself in comments -- a
 * depth is below the maximum length, a frontier's states ascend, a view
 * never reaches a function that changes the model -- and until now nothing
 * checked any of them. A wrong one shows up, if at all, as a number that is
 * slightly off some distance from the cause.
 *
 * `BEAM_INVARIANT(condition, what)` is where such a statement goes when it
 * can be tested where it is made.
 *
 *   - In a CHECKED build (`-DBEAM_CHECKED=1`: `make checked`, or
 *     `BEAM_CHECKED=1` in the environment of a `setup.py` build) a false
 *     condition reports the file, line, function, the condition as written
 *     and `what`, and aborts.
 *   - In every other build, which is every build that ships, it compiles to
 *     nothing. The condition is still parsed and type-checked, inside a
 *     `sizeof`, so it cannot rot; it is not evaluated, so it may be as
 *     expensive as it needs to be and must not be relied on for an effect.
 *
 * It is for things that cannot happen. A condition a caller can bring about
 * -- a bad argument, a full budget, a file that does not parse -- is an
 * error with a code and a message (errors.h), in every build.
 */
#ifndef BEAM_CHECK_H
#define BEAM_CHECK_H

#include <stdbool.h>

#ifndef BEAM_CHECKED
#define BEAM_CHECKED 0
#endif

/**
 * Report a broken invariant and do not return.
 *
 * Calls the installed handler, if any. If there is none, or it comes back,
 * prints the report to stderr and aborts. Called by `BEAM_INVARIANT`; not
 * for direct use.
 */
_Noreturn void beam_invariant_failed(const char *file, int line,
                                     const char *func, const char *condition,
                                     const char *what);

typedef void (*BeamInvariantHandler)(const char *file, int line,
                                     const char *func, const char *condition,
                                     const char *what);

/**
 * Replace what a broken invariant does before it aborts, and return what was
 * installed before. NULL restores the default, which prints to stderr.
 *
 * For tests, which need to see a report without dying of it: the handler may
 * leave by `longjmp`, and must simply return when it is called somewhere it
 * cannot leave from, such as a worker thread. One handler for the process,
 * read without a lock, so install it before anything runs in parallel.
 */
BeamInvariantHandler beam_invariant_handler_set(BeamInvariantHandler handler);

/** Whether the LIBRARY was compiled checked, which a caller's own flags do
 * not tell it. */
bool beam_checked_build(void);

#if BEAM_CHECKED
#define BEAM_INVARIANT(condition, what)                                      \
    ((condition) ? (void)0                                                   \
                 : beam_invariant_failed(__FILE__, __LINE__, __func__,       \
                                         #condition, (what)))
#else
#define BEAM_INVARIANT(condition, what) ((void)sizeof((condition) ? 1 : 0))
#endif

#endif /* BEAM_CHECK_H */
