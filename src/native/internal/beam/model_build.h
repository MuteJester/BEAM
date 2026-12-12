/**
 * @file model_build.h
 * @brief Helpers shared between the model's build-time translation units.
 *
 * These were static functions inside a single build.c. Splitting that file by
 * responsibility left six of them with callers in another unit, so they are
 * declared here rather than duplicated.
 *
 * `beam_ipow_u32` stays `static inline` deliberately. It is small, it is called
 * while computing table dimensions, and giving it external linkage would stop
 * it being inlined at those call sites. The rest are large enough that their
 * call overhead is irrelevant, and they are called once per table.
 */
#ifndef BEAM_INTERNAL_MODEL_BUILD_H
#define BEAM_INTERNAL_MODEL_BUILD_H

#include "beam/model.h"
#include "beam/model_state.h"

/** Integer power, for table dimensions. */
static inline uint32_t beam_ipow_u32(uint32_t base, uint32_t exp) {
    uint32_t r = 1;
    while (exp--) r *= base;
    return r;
}

/**
 * The same, in 64 bits, for computing a bound rather than a dimension.
 *
 * `beam_ipow_u32` is a `uint32_t` multiply loop that WRAPS silently, which is
 * why each alphabet's order ceiling is chosen to keep `radix^max_order` in
 * range (`alphabet.h`). A bound on the row count is the one place that cannot
 * use it: the question being asked is whether a product exceeds what 32 bits
 * hold, and a helper that wraps would answer no every time it mattered.
 */
static inline uint64_t beam_ipow_u64(uint64_t base, uint32_t exp) {
    uint64_t r = 1;
    while (exp--) r *= base;
    return r;
}

/** True if the configuration is self-consistent and within its bounds. */
/** Room for the longest sentence `beam_config_invalid_reason` can produce. */
#define BEAM_CONFIG_REASON_MAX 320

/**
 * NULL when `c` is valid; otherwise `buf`, filled with the reason.
 *
 * One sentence naming the field that failed, the value it was given, and what
 * was required. The caller supplies the buffer so this needs no state and can
 * be called from anywhere.
 *
 * It exists because the refusal used to be assembled by the caller from a
 * fixed list of fields, which could not name a rule that was not on the list:
 * a config rejected for asking sparse storage without the closed world was
 * reported by printing order, max_length, the anchor weights and
 * the anchor weights, all of them valid.
 */
const char *beam_config_invalid_reason(const BeamModelConfig *c,
                                       char *buf, size_t cap);

/** `beam_config_invalid_reason` with the sentence discarded. */
bool beam_config_valid(const BeamModelConfig *c);

/**
 * `beam_model_add` and then `beam_model_finalize`: what a caller that adds
 * wants next, as one step.
 *
 * WHEN `m` HOLDS NOTHING and is configured as `o` is, the sum is a copy of
 * `o`, and the prior strengths `o` estimated are the estimates for exactly
 * these counts. The finalize then runs under them instead of deriving them
 * again -- which is what loading a saved model does, and for the same
 * reason: the same numbers, at a sixth of the time. The auto flags are left
 * as they were, so a later change to the counts is estimated as it would
 * have been. In every other case this is the two calls, unchanged.
 */
BeamError beam_model_add_finalized(BeamModel *m, const BeamModel *o);

/** Release the count tables, dense or sparse. */
void beam_free_counts(BeamModel *m);

/** Release the finalized log-probability tables, dense or sparse. */
void beam_free_tables(BeamModel *m);

/**
 * Whether the prior-strength fit computes a row's term of the evidence once
 * per distinct row total (the default) or once per row. The two give the
 * same strengths to the bit; this exists so that a test can build one model
 * each way and require exactly that. Process-wide and not synchronised:
 * for tests only.
 */
void beam_finalize_share_row_terms(bool share);

/**
 * The same for a CELL's term, which depends on the cell only through its
 * count and its parent's probability: computed once per distinct pair (the
 * default) or once per cell. The same strengths to the bit, and a switch for
 * the same reason. Process-wide and not synchronised: for tests only.
 */
void beam_finalize_share_cell_terms(bool share);

/**
 * How many terms of the evidence the prior-strength fit has computed since
 * the last reset, over every model finalized in the process. What sharing a
 * term saves is this number, and a test that only compared two builds'
 * strengths would pass on a switch that did nothing. For tests only.
 */
unsigned long long beam_finalize_fit_terms(void);
void beam_finalize_fit_terms_reset(void);

/**
 * Three more counts since that reset: evaluations of the evidence the fit
 * has made, levels the fast search (`BEAM_FIT_FAST`) has fitted, and how
 * many of those it handed to the standard search. The fast search is held to
 * being cheaper, to never running unasked and to falling back where it
 * promises to, and none of the three shows in a model's bytes. For tests.
 */
unsigned long long beam_finalize_fit_evaluations(void);
unsigned long long beam_finalize_fast_searches(void);
unsigned long long beam_finalize_fast_fallbacks(void);

/**
 * How many peaks `n` values have: entries strictly above both neighbours, an
 * end counting with its one. What the fast search asks of its coarse grid
 * before trusting the best cell -- anything but exactly one goes to the
 * standard search.
 */
uint32_t beam_fit_peaks(const double *values, uint32_t n);

/**
 * Make the fast search hand every level to the standard one, as it does for
 * a grid with more than one peak. No small corpus has such a grid, so this is
 * how a test reaches that branch. Process-wide and not synchronised: for
 * tests only.
 */
void beam_finalize_fast_always_falls_back(bool always);

#endif /* BEAM_INTERNAL_MODEL_BUILD_H */
