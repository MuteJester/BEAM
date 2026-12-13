/**
 * @file live_cache.c
 * @brief What the per-length live cache keeps, and when it lets go.
 *
 * One of the files under src/native/memory/. It owns the cache's storage,
 * its bound and its lifetime; dp/liveness.c owns building a live set and
 * deciding when one is wanted. The two met in a single function before, with
 * the DP's construction and the cache's locking interleaved, which is why the
 * cache's cost was invisible to anyone reading either concern alone.
 *
 * NOT counted by `beam_model_memory_bytes`, which reports the model's tables.
 * `beam_model_live_cache_bytes` reports this, and on a per-repertoire model
 * it is the larger of the two: 41.5 MB of cache against a 13.2 MB model,
 * nearly all of it the rows' homes.
 */
#include <stdlib.h>
#include <string.h>

#include "beam/internal.h"
#include "beam/memory.h"

/**
 * One live set per length, held on the model until something invalidates it.
 *
 * WHY THIS IS NOT AN OPTIMISATION YOU CAN SKIP. Once a dynamic program
 * iterates the live index instead of all 194,481 states, the structure build
 * becomes the largest single term left in it -- 78% of a converted DP on a
 * fifteen-thousand-sequence donor and 52% on the 927M foundation. Eight
 * analytics each rebuilding it is 3.6x and 2.1x of pure waste, and at the top
 * end it is worse than that: converting the sweeps WITHOUT sharing the
 * structure measures as a 1.4x regression against the unconverted code on the
 * foundation and 1.5x on an open-world model, because the build is repaid
 * over one sweep rather than eight.
 *
 * WHAT IT COSTS. Index lists, edge masks and a one-bit-per-state liveness
 * map. A model with no dead edge -- every model the library builds -- keeps
 * them for its longest length only, and a shorter length reads the same
 * arrays as far as its own last layer (dp/liveness.c): 1.4 MB for an
 * amino-acid model at order 4, 0.2 MB for a nucleotide one at order 6,
 * whatever was observed. It kept a copy per length before, 33 MB and 10 MB
 * on those two. A model with a dead edge still keeps one per length. The
 * bound below refuses anything past a quarter of the process budget and
 * falls back to building per call, so a model whose live structure does not
 * fit stays correct and merely stops being fast.
 *
 * THE ROWS' HOMES are held here too (dp/row_home.c): where every top row of
 * the sparse tables is stored, which a reader that sweeps every length would
 * otherwise find by walking the hierarchy once per read. One pair of arrays
 * per model rather than one entry per length, but the same terms otherwise:
 * a projection of the finalized tables, counted against the same bound,
 * skipped when it does not fit and released by the same drop.
 *
 * AND THE LEAST CELL of those tables, which is what lets a frontier be listed
 * without reading a weight (dp/liveness.c). One number, found by one pass
 * over the stored rows the first time a frontier is built.
 *
 * AND THE JETS of the tilts it has been asked about (dp/jet.c): for each
 * length, the moments one forward pass carries. Seven analytics start from
 * them, and a jet is a function of the model, the length and the tilt, so
 * the second analytic to ask is answered from what the first one swept.
 * These are the one thing here that is copied in and out under the lock
 * rather than published once and read freely, because an entry is filled
 * in a length at a time and replaced when the tilts outnumber the room.
 * The LENGTH WEIGHTS of a tilt (math/mellin.c) are kept the same way and
 * for the same reason: the Mellin transform is their sum, and the moments
 * and the per-depth profile mix their lengths by them.
 *
 * THREAD SAFETY. Entries are immutable once published, so concurrent readers
 * need no lock; only the publish is serialised, and it happens at most once
 * per length. Two threads racing on the same length both build, one publishes
 * and the other frees its own copy and uses the winner's. Mutating a model
 * while an analytic runs on it is unsupported here exactly as it is
 * everywhere else in the library.
 */
/**
 * The jets of one tilt at one order: per length, `order + 1` moments and the
 * sweep's log mass, and which lengths have been swept so far.
 */
typedef struct {
    double    q;        /* the tilt, matched by its bits                  */
    uint32_t  order;
    uint64_t  used;     /* when it was last read or written; 0 = empty    */
    uint64_t  bytes;    /* what it holds, for the bound                   */
    double   *jets;     /* [n_slots * (order + 1)]; NULL for the weights  */
    double   *lz;       /* [n_slots]                                      */
    uint8_t  *have;     /* [n_slots]; NULL for the weights, held whole    */
} JetMemo;

struct BeamLiveCache {
    BeamLive **slot;     /* [n_slots], NULL until a length is first asked for */
    uint32_t   n_slots;
    /* The frontier of the longest length, when every length's is a prefix
     * of it (dp/liveness.c), or NULL. The slots that borrow hold its arrays
     * and own none of them. Counted in `bytes`, once. */
    BeamLive  *longest;
    /* What it was found to need when it was last declined, or 0: a model
     * whose longest frontier does not fit is not made to build it again on
     * every read to learn the same thing. */
    uint64_t   longest_needs;
    uint64_t   bytes;    /* what the published entries hold, for the bound    */
    /* The rows' homes (dp/row_home.c), or NULL. Held on the same terms as a
     * live set: immutable once published, counted in `bytes`. */
    uint32_t  *home[BEAM_DIRS];
    /* The least log cell the tables hold (dp/row_home.c), once a frontier
     * has asked. A fact about the same tables, so it lives and dies with
     * what else is here; one double, so there are no bytes to count. */
    double     least_cell;
    bool       least_known;
    /* The extremes of the model's surprisal (math/extrema.c), once a call has
     * swept for them: the largest value the spectrum's accumulator reaches,
     * and the least and greatest surprisal. Functions of the same tables and
     * of nothing else, so they live and die with what else is here; three
     * doubles, so there are no bytes to count. */
    double     accumulator_max;
    bool       accumulator_known;
    /* Whether it was handed over rather than swept for (math/extrema.c). */
    bool       accumulator_supplied;
    double     surprisal_least, surprisal_greatest;
    bool       range_known;
    /* The jets of the tilts asked about most recently. See below. */
    JetMemo    jet[BEAM_JET_MEMO_ENTRIES];
    /* And their length weights: `lz` alone, every length at once. */
    JetMemo    mellin[BEAM_JET_MEMO_ENTRIES];
    uint64_t   jet_clock;
};

/* The cache of `mm`, made if there is none. Call with the lock held. */
static BeamLiveCache *live_cache_ensure(BeamModel *mm) {
    if (mm->live_cache) return mm->live_cache;
    BeamLiveCache *c = (BeamLiveCache *)calloc(1, sizeof(BeamLiveCache));
    if (!c) return NULL;
    c->slot = (BeamLive **)calloc(mm->n_len_slots, sizeof(BeamLive *));
    c->n_slots = mm->n_len_slots;
    if (!c->slot) { free(c); return NULL; }
    mm->live_cache = c;
    return c;
}

void beam_live_cache_drop(BeamModel *m) {
    if (!m) return;
    /* Only something that changes the model drops its cache, and a view is
     * a reader's: dropping through one would free what the model still
     * points at. */
    BEAM_INVARIANT(!m->row_home_borrowed,
                   "a reader's view of a model is never handed to something "
                   "that changes the model");
    if (!m->live_cache) return;
    BeamLiveCache *c = m->live_cache;
    /* Unhook first, so a caller that somehow re-enters sees no cache rather
     * than half of one. */
    m->live_cache = NULL;
    for (uint32_t i = 0; i < c->n_slots; ++i) {
        if (!c->slot[i]) continue;
        beam_live_free(c->slot[i]);
        free(c->slot[i]);
    }
    if (c->longest) {
        beam_live_free(c->longest);
        free(c->longest);
    }
    for (uint32_t d = 0; d < BEAM_DIRS; ++d) free(c->home[d]);
    for (uint32_t k = 0; k < BEAM_JET_MEMO_ENTRIES; ++k) {
        free(c->jet[k].jets); free(c->jet[k].lz); free(c->jet[k].have);
        free(c->mellin[k].lz);
    }
    free(c->slot);
    free(c);
}

uint64_t beam_live_cache_bytes(const BeamModel *m) {
    if (!m || !m->live_cache) return 0u;
    return m->live_cache->bytes;
}

/**
 * Ceiling on what the cache may hold, in bytes.
 *
 * A quarter of the process memory budget. The budget's other job is capping
 * how many per-length dynamic programs run at once, and the cache is a
 * PERSISTENT claim against the same pool, so it takes a minority share rather
 * than the whole of it. At the 4 GB default that is 1 GB, where an
 * amino-acid model at order 4 holds 41.5 MB; lowering the budget lowers
 * this with it.
 */
static uint64_t live_cache_cap(void) {
    return beam_model_memory_budget() / 4u;
}

const BeamLive *beam_live_cache_lookup(const BeamModel *m, uint32_t len) {
    BeamModel *mm = (BeamModel *)m;      /* the cache is state a const model keeps */
    const BeamLive *hit = NULL;
    BEAM_INVARIANT(len < m->n_len_slots,
                   "the cache is asked about a length the model has a slot for");
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        if (mm->live_cache && mm->live_cache->slot[len])
            hit = mm->live_cache->slot[len];
    }
    return hit;
}

const BeamLive *beam_live_cache_publish(const BeamModel *m, uint32_t len,
                                        const BeamLive *built, uint64_t bytes,
                                        bool *took_ownership) {
    BeamModel *mm = (BeamModel *)m;
    const BeamLive *hit = NULL, *moved = NULL;
    *took_ownership = false;
    BEAM_INVARIANT(len < m->n_len_slots,
                   "the cache is offered a length the model has a slot for");
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        if (live_cache_ensure(mm)) {
            if (mm->live_cache->slot[len]) {
                hit = mm->live_cache->slot[len];      /* another thread won */
            } else if (mm->live_cache->bytes + bytes <= live_cache_cap()) {
                BeamLive *e = (BeamLive *)malloc(sizeof(BeamLive));
                if (e) {
                    *e = *built;
                    mm->live_cache->slot[len] = e;
                    mm->live_cache->bytes += bytes;
                    moved = e;
                }
            }
        }
    }
    if (moved) { *took_ownership = true; return moved; }
    return hit;                       /* NULL means: keep and free your own */
}

/* Whether `bytes` more fit under the bound. Call with the lock held. */
static bool live_cache_has_room(const BeamLiveCache *c, uint64_t bytes) {
    const uint64_t used = c ? c->bytes : 0u;
    return bytes <= live_cache_cap() && used <= live_cache_cap() - bytes;
}

const BeamLive *beam_live_cache_longest(const BeamModel *m, bool *worth_building) {
    const BeamLive *hit = NULL;
    *worth_building = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = m->live_cache;
        if (c && c->longest) hit = c->longest;
        else *worth_building = !c || c->longest_needs == 0u
                            || live_cache_has_room(c, c->longest_needs);
    }
    return hit;
}

const BeamLive *beam_live_cache_longest_publish(const BeamModel *m,
                                                const BeamLive *built,
                                                uint64_t bytes,
                                                bool *took_ownership) {
    BeamModel *mm = (BeamModel *)m;
    const BeamLive *held = NULL;
    *took_ownership = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        if (c) {
            if (!c->longest) {
                if (live_cache_has_room(c, bytes)) {
                    BeamLive *e = (BeamLive *)malloc(sizeof(BeamLive));
                    if (e) {
                        *e = *built;
                        c->longest = e;
                        c->bytes += bytes;
                        c->longest_needs = 0u;
                        *took_ownership = true;
                    }
                } else {
                    c->longest_needs = bytes;
                }
            }
            held = c->longest;         /* ours, another thread's, or none */
        }
    }
    return held;
}

bool beam_live_cache_homes(const BeamModel *m, uint64_t bytes,
                           const uint32_t *home[BEAM_DIRS], bool *room) {
    const BeamModel *mm = m;
    bool held = false;
    *room = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = mm->live_cache;
        if (c && c->home[BEAM_FWD]) {
            for (uint32_t d = 0; d < BEAM_DIRS; ++d) home[d] = c->home[d];
            held = true;
        } else {
            const uint64_t used = c ? c->bytes : 0u;
            *room = bytes <= live_cache_cap() && used <= live_cache_cap() - bytes;
        }
    }
    return held;
}

bool beam_live_cache_homes_publish(const BeamModel *m,
                                   uint32_t *built[BEAM_DIRS], uint64_t bytes,
                                   const uint32_t *home[BEAM_DIRS],
                                   bool *took_ownership) {
    BeamModel *mm = (BeamModel *)m;
    bool held = false;
    *took_ownership = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        if (c) {
            if (!c->home[BEAM_FWD]
                && bytes <= live_cache_cap()
                && c->bytes <= live_cache_cap() - bytes) {
                for (uint32_t d = 0; d < BEAM_DIRS; ++d) c->home[d] = built[d];
                c->bytes += bytes;
                *took_ownership = true;
            }
            if (c->home[BEAM_FWD]) {       /* ours, or another thread's */
                for (uint32_t d = 0; d < BEAM_DIRS; ++d) home[d] = c->home[d];
                held = true;
            }
        }
    }
    return held;
}

bool beam_live_cache_least_cell(const BeamModel *m, double *least) {
    bool known = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = m->live_cache;
        if (c && c->least_known) { *least = c->least_cell; known = true; }
    }
    return known;
}

void beam_live_cache_least_cell_publish(const BeamModel *m, double least) {
    BeamModel *mm = (BeamModel *)m;      /* the cache is state a const model keeps */
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        /* Two readers that both scanned read the same tables and bring the
         * same number, so whichever arrives second changes nothing. */
        if (c && !c->least_known) { c->least_cell = least; c->least_known = true; }
    }
}

bool beam_live_cache_accumulator_max(const BeamModel *m, double *hi) {
    bool known = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = m->live_cache;
        if (c && c->accumulator_known) { *hi = c->accumulator_max; known = true; }
    }
    return known;
}

void beam_live_cache_accumulator_max_publish(const BeamModel *m, double hi) {
    BeamModel *mm = (BeamModel *)m;      /* the cache is state a const model keeps */
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        /* Two callers that both swept read the same tables and bring the
         * same number, so whichever arrives second changes nothing. */
        if (c && !c->accumulator_known) {
            c->accumulator_max = hi;
            c->accumulator_known = true;
            c->accumulator_supplied = false;
        }
    }
}

bool beam_live_cache_accumulator_max_held(const BeamModel *m, double *hi,
                                          bool *supplied) {
    bool known = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = m->live_cache;
        if (c && c->accumulator_known) {
            *hi = c->accumulator_max;
            *supplied = c->accumulator_supplied;
            known = true;
        }
    }
    return known;
}

bool beam_live_cache_accumulator_max_supply(const BeamModel *m, double hi) {
    BeamModel *mm = (BeamModel *)m;
    bool taken = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        if (c) {
            c->accumulator_max = hi;
            c->accumulator_known = true;
            c->accumulator_supplied = true;
            taken = true;
        }
    }
    return taken;
}

void beam_live_cache_accumulator_max_forget(const BeamModel *m) {
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = m->live_cache;
        if (c) { c->accumulator_known = false; c->accumulator_supplied = false; }
    }
}

bool beam_live_cache_surprisal_range(const BeamModel *m, double *least,
                                     double *greatest) {
    bool known = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        const BeamLiveCache *c = m->live_cache;
        if (c && c->range_known) {
            *least = c->surprisal_least;
            *greatest = c->surprisal_greatest;
            known = true;
        }
    }
    return known;
}

void beam_live_cache_surprisal_range_publish(const BeamModel *m, double least,
                                             double greatest) {
    BeamModel *mm = (BeamModel *)m;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        if (c && !c->range_known) {
            c->surprisal_least = least;
            c->surprisal_greatest = greatest;
            c->range_known = true;
        }
    }
}

bool beam_live_cache_holds_homes(const BeamModel *m) {
    return m && m->live_cache && m->live_cache->home[BEAM_FWD] != NULL;
}

/* Published lengths, for the test hooks that assert the cache is being used. */
uint32_t beam_live_cache_entries(const BeamModel *m) {
    if (!m || !m->live_cache) return 0u;
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->live_cache->n_slots; ++i)
        if (m->live_cache->slot[i]) n++;
    return n;
}

/* ── The jets a model remembers ──────────────────────────────── */

/** What one entry holds, for the bound. */
static uint64_t jet_memo_bytes(uint32_t n_slots, uint32_t order) {
    return (uint64_t)n_slots * ((order + 2u) * sizeof(double) + 1u);
}

/** The same tilt, bit for bit: -0.0 and 0.0 are different sweeps. */
static bool same_tilt(double a, double b) {
    return memcmp(&a, &b, sizeof a) == 0;
}

/** Empty an entry and give its bytes back. Call with the lock held. */
static void jet_memo_clear(BeamLiveCache *c, JetMemo *e) {
    if (e->used == 0u) return;
    c->bytes -= e->bytes;
    free(e->jets); free(e->lz); free(e->have);
    memset(e, 0, sizeof(*e));
}

/**
 * A place in `pool` for a new entry of `bytes`: an empty one, or the least
 * recently used one, emptied. NULL if the cache has no room for it even so.
 * Call with the lock held.
 */
static JetMemo *jet_memo_place(BeamLiveCache *c, JetMemo *pool, uint64_t bytes) {
    JetMemo *place = &pool[0];
    for (uint32_t k = 1; k < BEAM_JET_MEMO_ENTRIES; ++k)
        if (pool[k].used < place->used) place = &pool[k];
    const uint64_t freed = place->used ? place->bytes : 0u;
    if (bytes > live_cache_cap() || c->bytes - freed > live_cache_cap() - bytes)
        return NULL;
    jet_memo_clear(c, place);
    return place;
}

bool beam_live_cache_jets(const BeamModel *m, double q, uint32_t order,
                          double *jets, double *lz, uint8_t *have) {
    BeamModel *mm = (BeamModel *)m;      /* the cache is state a const model keeps */
    const uint32_t NM = order + 1u;
    bool any = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = mm->live_cache;
        for (uint32_t k = 0; c && k < BEAM_JET_MEMO_ENTRIES; ++k) {
            JetMemo *e = &c->jet[k];
            if (e->used == 0u || e->order < order || !same_tilt(e->q, q))
                continue;
            for (uint32_t L = 0; L < c->n_slots; ++L) {
                if (!e->have[L] || have[L]) continue;
                memcpy(jets + (size_t)L * NM,
                       e->jets + (size_t)L * (e->order + 1u),
                       (size_t)NM * sizeof(double));
                lz[L] = e->lz[L];
                have[L] = 1u;
                any = true;
            }
            e->used = ++c->jet_clock;
        }
    }
    return any;
}

void beam_live_cache_jets_publish(const BeamModel *m, double q, uint32_t order,
                                  const double *jets, const double *lz,
                                  const uint8_t *have) {
    BeamModel *mm = (BeamModel *)m;
    const uint32_t NM = order + 1u;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        JetMemo *e = NULL;
        for (uint32_t k = 0; c && k < BEAM_JET_MEMO_ENTRIES && !e; ++k)
            if (c->jet[k].used != 0u && c->jet[k].order == order
                && same_tilt(c->jet[k].q, q))
                e = &c->jet[k];
        if (c && !e) {
            const uint64_t bytes = jet_memo_bytes(c->n_slots, order);
            JetMemo *place = jet_memo_place(c, c->jet, bytes);
            if (place) {
                place->jets = (double *)malloc((size_t)c->n_slots * NM
                                               * sizeof(double));
                place->lz   = (double *)malloc((size_t)c->n_slots
                                               * sizeof(double));
                place->have = (uint8_t *)calloc(c->n_slots, 1u);
                if (place->jets && place->lz && place->have) {
                    place->q = q;
                    place->order = order;
                    place->bytes = bytes;
                    c->bytes += bytes;
                    e = place;
                } else {
                    free(place->jets); free(place->lz); free(place->have);
                    memset(place, 0, sizeof(*place));
                }
            }
        }
        if (e) {
            /* A length already held was swept by another reader and holds
             * the same bits, so only the missing ones are written. */
            for (uint32_t L = 0; L < c->n_slots; ++L) {
                if (!have[L] || e->have[L]) continue;
                memcpy(e->jets + (size_t)L * NM, jets + (size_t)L * NM,
                       (size_t)NM * sizeof(double));
                e->lz[L] = lz[L];
                e->have[L] = 1u;
            }
            e->used = ++c->jet_clock;
        }
    }
}

uint32_t beam_live_cache_jet_entries(const BeamModel *m) {
    if (!m || !m->live_cache) return 0u;
    uint32_t n = 0;
    for (uint32_t k = 0; k < BEAM_JET_MEMO_ENTRIES; ++k)
        if (m->live_cache->jet[k].used != 0u) n++;
    return n;
}

/* ── The length weights a model remembers ────────────────────── */

bool beam_live_cache_mellin(const BeamModel *m, double q, double *lz) {
    BeamModel *mm = (BeamModel *)m;      /* the cache is state a const model keeps */
    bool held = false;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = mm->live_cache;
        for (uint32_t k = 0; c && k < BEAM_JET_MEMO_ENTRIES && !held; ++k) {
            JetMemo *e = &c->mellin[k];
            if (e->used == 0u || !same_tilt(e->q, q)) continue;
            memcpy(lz, e->lz, (size_t)c->n_slots * sizeof(double));
            e->used = ++c->jet_clock;
            held = true;
        }
    }
    return held;
}

void beam_live_cache_mellin_publish(const BeamModel *m, double q,
                                    const double *lz) {
    BeamModel *mm = (BeamModel *)m;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = live_cache_ensure(mm);
        bool held = false;
        for (uint32_t k = 0; c && k < BEAM_JET_MEMO_ENTRIES && !held; ++k)
            held = c->mellin[k].used != 0u && same_tilt(c->mellin[k].q, q);
        /* Held already means another reader swept the same tilt and brought
         * the same bits, so whichever arrives second changes nothing. */
        if (c && !held) {
            const uint64_t bytes = (uint64_t)c->n_slots * sizeof(double);
            JetMemo *place = jet_memo_place(c, c->mellin, bytes);
            if (place) {
                place->lz = (double *)malloc((size_t)bytes);
                if (place->lz) {
                    memcpy(place->lz, lz, (size_t)bytes);
                    place->q = q;
                    place->bytes = bytes;
                    place->used = ++c->jet_clock;
                    c->bytes += bytes;
                }
            }
        }
    }
}

uint32_t beam_live_cache_mellin_entries(const BeamModel *m) {
    if (!m || !m->live_cache) return 0u;
    uint32_t n = 0;
    for (uint32_t k = 0; k < BEAM_JET_MEMO_ENTRIES; ++k)
        if (m->live_cache->mellin[k].used != 0u) n++;
    return n;
}

void beam_live_cache_forget_sweeps(BeamModel *m) {
    if (!m) return;
#ifdef _OPENMP
    #pragma omp critical(beam_live_cache)
#endif
    {
        BeamLiveCache *c = m->live_cache;
        for (uint32_t k = 0; c && k < BEAM_JET_MEMO_ENTRIES; ++k) {
            jet_memo_clear(c, &c->jet[k]);
            jet_memo_clear(c, &c->mellin[k]);
        }
        /* The extremes are sweeps' answers too. */
        if (c) {
            c->accumulator_known = false;
            c->accumulator_supplied = false;
            c->range_known = false;
        }
    }
}
