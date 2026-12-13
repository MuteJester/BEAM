/**
 * @file memory.h
 * @brief The library's memory-management surface, in one place.
 *
 * Internal to src/native/. Not a public header and not installed.
 *
 * Everything that decides how much memory BEAM uses, reports, or gives back
 * is implemented under src/native/memory/ and declared here:
 *
 *   allocator.c    how the process allocator is configured, and why
 *   budget.c       the scratch one operation may hold at once
 *   account.c      the running total one operation has taken against it
 *   accounting.c   what a model reports about its own size
 *   live_cache.c   what the per-length cache keeps, and when it lets go
 *
 * They were previously spread across core/runtime.c, model/introspection.c
 * and dp/liveness.c, each sharing a file with an unrelated responsibility.
 * The allocator policy in particular is the one place the library edits
 * global process state, and it should not take reading a file about thread
 * counts to find it.
 */
#ifndef BEAM_INTERNAL_MEMORY_H
#define BEAM_INTERNAL_MEMORY_H

#include "beam/model.h"
#include "beam/model_state.h"
#include "beam/live_frontier.h"   /* BeamLive, named below */

/* ── account.c ───────────────────────────────────────────────── */

/**
 * What a single operation currently holds against the memory budget.
 *
 * The budget is "the most scratch ONE OPERATION may hold at once", and an
 * operation is usually several allocations that are live together: a
 * forward-backward workspace, a set of accumulators, the answer they emit.
 * Checking each against the whole budget independently is not observing it --
 * four allocations that each pass at 90% of the figure hold three and a half
 * times it between them. One account, opened by the entry point, and each
 * allocation asks for what is left.
 *
 * ZERO-INITIALISE and pass by pointer. There is deliberately no constructor
 * and no null-account convenience: an optional account is what
 * `math/positional.c` had first, where the reader tested for null and the
 * writer did not, so the one caller that passed nothing dereferenced it. An
 * account that is always there has no half of the contract to get wrong.
 *
 * `peak` is the high-water mark, which is what an operation should REPORT: a
 * caller sizing a job needs what was actually held, and for anything whose
 * footprint depends on its answer rather than on its inputs that figure
 * cannot be predicted, only measured.
 *
 * `err` carries a refusal out of a function with no room to return one --
 * `double *` with NULL for failure, say. Without it a budget refusal and a
 * genuine allocation failure reach the caller as the same bare code and the
 * message naming the figure and the way out is lost. The account records
 * WHICH; the wording stays with the caller, which is the only place that
 * knows what it was allocating.
 */
typedef struct {
    uint64_t  held;     /**< bytes this operation currently holds   */
    uint64_t  peak;     /**< the most it held at once, for reporting */
    BeamError err;      /**< BEAM_OK, or the refusal that stopped it */
} BeamMemAccount;

/** How much of the budget is still unclaimed. Zero, never negative. */
uint64_t beam_account_room(const BeamMemAccount *a);

/**
 * Take `bytes` if they fit, and say whether they did. Sets no error: the
 * caller words its own, because only the caller knows what it was for.
 *
 * REFUSE BEFORE ALLOCATING, as budget.h requires. Charge the figure you are
 * about to hand `malloc`, and allocate only if this returns true.
 */
bool beam_account_take(BeamMemAccount *a, uint64_t bytes);

/** Give `bytes` back. Never more than was taken. */
void beam_account_release(BeamMemAccount *a, uint64_t bytes);


/* ── allocator.c ─────────────────────────────────────────────── */

/**
 * The mmap threshold BEAM pinned at start-up, or 0 if it pinned none --
 * because the caller had already set `MALLOC_MMAP_THRESHOLD_`, because
 * `BEAM_MMAP_THRESHOLD` is 0, or because this is not glibc.
 */
int beam_applied_mmap_threshold(void);

/**
 * Apply the allocator policy, once per process.
 *
 * A constructor in allocator.c calls this, and so does model construction.
 * Both are needed: the constructor runs earliest, but a static archive drops
 * an object nothing references, and this file's symbols are referenced by
 * nobody else. Idempotent.
 */
void beam_memory_init(void);

/* ── live_cache.c ────────────────────────────────────────────── */

/**
 * The cached live set for `len`, or NULL. Takes the cache lock.
 */
const BeamLive *beam_live_cache_lookup(const BeamModel *m, uint32_t len);

/**
 * Offer a freshly built live set to the cache, under one lock.
 *
 * Returns the entry the caller should use. `*took_ownership` says whether the
 * cache adopted `built` -- in which case the caller must not free it -- and
 * is false both when another thread published first and when the cache
 * declined for want of budget. Those two are distinguished by the return
 * value: an entry that is not `built` came from the winner, and NULL means
 * the caller keeps and frees its own copy.
 *
 * One function rather than a lookup and an insert, because the check and the
 * insert must happen under the same lock or two threads publish the same
 * length and one of the entries is leaked.
 */
const BeamLive *beam_live_cache_publish(const BeamModel *m, uint32_t len,
                                        const BeamLive *built, uint64_t bytes,
                                        bool *took_ownership);

/**
 * The frontier of the model's longest length, which the lengths of a model
 * with no dead edge all read a prefix of (dp/liveness.c), or NULL if the
 * cache does not hold it. Immutable once published, like a slot's entry.
 * `*worth_building` says, when it is not held, whether to build and offer
 * it: false once it has been declined and would be declined again.
 */
const BeamLive *beam_live_cache_longest(const BeamModel *m, bool *worth_building);

/**
 * Offer that frontier. Returns the one the cache holds afterwards -- `built`
 * adopted (`*took_ownership`, and the caller must not free it), another
 * thread's, or NULL when it does not fit under the cache's bound, in which
 * case the caller frees its own and builds a frontier per length.
 */
const BeamLive *beam_live_cache_longest_publish(const BeamModel *m,
                                                const BeamLive *built,
                                                uint64_t bytes,
                                                bool *took_ownership);

/**
 * The rows' homes the cache holds for `m` (dp/row_home.c), into `home`.
 *
 * False when it holds none, and then `*room` says whether `bytes` more would
 * fit under the bound -- the caller builds only if so, and offers what it
 * built to `beam_live_cache_homes_publish`.
 */
bool beam_live_cache_homes(const BeamModel *m, uint64_t bytes,
                           const uint32_t *home[BEAM_DIRS], bool *room);

/**
 * Offer freshly built homes to the cache, under one lock.
 *
 * True when the cache holds homes afterwards, with `home` set to them:
 * `built` if it was adopted, which `*took_ownership` reports, or the ones
 * another thread published first. False when it holds none, for want of room
 * or memory. Unless adopted, `built` stays the caller's to free.
 */
bool beam_live_cache_homes_publish(const BeamModel *m,
                                   uint32_t *built[BEAM_DIRS], uint64_t bytes,
                                   const uint32_t *home[BEAM_DIRS],
                                   bool *took_ownership);

/**
 * The least log cell of `m`'s finalized tables, if the cache knows it.
 *
 * False until `beam_live_cache_least_cell_publish` has been called since the
 * cache was last dropped. What the number is, and what it is for, is
 * `beam_rows_least_cell` in dp.h.
 */
bool beam_live_cache_least_cell(const BeamModel *m, double *least);

/** Tell the cache the least cell of `m`'s tables. Kept until the next drop;
 * does nothing if the cache cannot be made. */
void beam_live_cache_least_cell_publish(const BeamModel *m, double least);

/**
 * The extremes of the model's surprisal, if a call has swept for them since
 * the cache was last dropped: `beam_model_accumulator_max`'s answer, and
 * `beam_model_surprisal_range`'s. False until the matching `_publish`.
 *
 * Each is a function of the finalized tables and of nothing else -- a
 * maximum does not depend on the order it is taken in, so not on the team --
 * which is what lets the first answer stand for every later one. Only a
 * sweep that succeeded publishes: a refusal's zero is not an answer. They go
 * with the cache when the tables change, and `beam_live_cache_forget_sweeps`
 * forgets them with the jets.
 */
bool beam_live_cache_accumulator_max(const BeamModel *m, double *hi);
void beam_live_cache_accumulator_max_publish(const BeamModel *m, double hi);
/**
 * The accumulator maximum the cache holds and whether it was supplied by the
 * caller rather than swept for; `_supply` puts one there, replacing what was
 * held, and returns false only if the cache could not be made; `_forget`
 * removes it, whichever it was. `beam_model_supply_accumulator_max` and its
 * siblings in beam/model.h are these with their arguments checked.
 */
bool beam_live_cache_accumulator_max_held(const BeamModel *m, double *hi,
                                          bool *supplied);
bool beam_live_cache_accumulator_max_supply(const BeamModel *m, double hi);
void beam_live_cache_accumulator_max_forget(const BeamModel *m);
bool beam_live_cache_surprisal_range(const BeamModel *m, double *least,
                                     double *greatest);
void beam_live_cache_surprisal_range_publish(const BeamModel *m, double least,
                                             double greatest);

/** Whether the cache holds the rows' homes, for the tests that assert it. */
bool beam_live_cache_holds_homes(const BeamModel *m);

/** Release every cached live set, the rows' homes, the least cell and the
 * remembered jets. Safe on a model that never built any. */
void beam_live_cache_drop(BeamModel *m);

/** What the published entries hold. Zero when there is no cache. */
uint64_t beam_live_cache_bytes(const BeamModel *m);

/** How many lengths are published, for the tests that assert cache use. */
uint32_t beam_live_cache_entries(const BeamModel *m);

/* ── The per-length jets a model remembers ───────────────────── */

/**
 * Tilts whose jets a model keeps at once. A saddlepoint solve asks for a new
 * tilt at every step, so the tilts asked about are unbounded and the jets
 * kept cannot be; the least recently used goes first.
 */
#define BEAM_JET_MEMO_ENTRIES 16u

/**
 * Copy out what the model remembers of the jets at tilt `q`: for every
 * length it has swept there at `order` or higher, the moments `0 .. order`
 * into `jets[L * (order + 1) ..]`, the sweep's log mass into `lz[L]`, and a
 * 1 into `have[L]`. Lengths it has not swept are left alone, `have` included,
 * so the caller clears `have` first. Returns whether anything was copied.
 *
 * A jet of a higher order answers a lower one because the moments up to `j`
 * are the same bits whichever was carried; `tests/native/test_jet_memo.c`
 * pins that, and the copy is taken under the cache's lock.
 */
bool beam_live_cache_jets(const BeamModel *m, double q, uint32_t order,
                          double *jets, double *lz, uint8_t *have);

/**
 * Remember the jets at tilt `q` and `order` for the lengths `have` marks, in
 * the layout `beam_live_cache_jets` writes. Copies; the caller keeps its
 * buffers. Skipped silently when the cache has no room, exactly as a live
 * set is: the model stays correct and merely sweeps again.
 */
void beam_live_cache_jets_publish(const BeamModel *m, double q, uint32_t order,
                                  const double *jets, const double *lz,
                                  const uint8_t *have);

/**
 * Forget the remembered jets and length weights and keep everything else the
 * cache holds. For the tests that hold one sweep to another: asked twice, a
 * model answers the second time from the first, and a comparison of the two
 * would be comparing a number with itself.
 */
void beam_live_cache_forget_sweeps(BeamModel *m);

/** Tilts whose jets are kept now, for the tests that assert they are. */
uint32_t beam_live_cache_jet_entries(const BeamModel *m);

/**
 * The length weights the model remembers at tilt `q`: each length's log
 * tilted mass from the real-order sweep (math/mellin.c), `-inf` for a length
 * that carries none, copied into `lz[0 .. n_len_slots)`. Returns false, and
 * writes nothing, if the tilt is not held.
 *
 * Kept apart from the jets, with room for as many tilts again, because the
 * two come from different sweeps -- the jet's log mass and this one are not
 * the same arithmetic -- and because a profile over many orders should not
 * push the jets out. Whole vectors only: the sweep that produces them does
 * every live length of a tilt at once.
 */
bool beam_live_cache_mellin(const BeamModel *m, double q, double *lz);

/** Remember the length weights at tilt `q`. Copies `lz[0 .. n_len_slots)`;
 * skipped silently when the cache has no room. */
void beam_live_cache_mellin_publish(const BeamModel *m, double q,
                                    const double *lz);

/** Tilts whose length weights are kept now, for the same tests. */
uint32_t beam_live_cache_mellin_entries(const BeamModel *m);

/**
 * Free one live set's arrays. Implemented in dp/liveness.c, which builds
 * them; declared here because the cache is what ultimately frees them.
 */
void beam_live_free(BeamLive *L);

#endif /* BEAM_INTERNAL_MEMORY_H */
