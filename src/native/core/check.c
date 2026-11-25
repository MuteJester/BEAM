/**
 * @file check.c
 * @brief What a broken invariant does. See check.h.
 */
#include <stdio.h>
#include <stdlib.h>

#include "beam/check.h"

static BeamInvariantHandler g_invariant_handler = NULL;

BeamInvariantHandler beam_invariant_handler_set(BeamInvariantHandler handler) {
    const BeamInvariantHandler before = g_invariant_handler;
    g_invariant_handler = handler;
    return before;
}

bool beam_checked_build(void) {
    return BEAM_CHECKED != 0;
}

_Noreturn void beam_invariant_failed(const char *file, int line,
                                     const char *func, const char *condition,
                                     const char *what) {
    /* A handler that takes the report does not come back. One that does
     * has declined it -- a test's, called on a thread it cannot leave from
     * -- and the report is then printed like any other. */
    const BeamInvariantHandler handler = g_invariant_handler;
    if (handler) handler(file, line, func, condition, what);
    fprintf(stderr,
            "BEAM: an invariant does not hold: %s\n"
            "  checked:  %s\n"
            "  at:       %s:%d, in %s\n"
            "This is a bug in BEAM, not in how it was called.\n",
            what, condition, file, line, func);
    fflush(stderr);
    abort();
}
