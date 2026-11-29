/**
 * @file liveness.c
 * @brief Forward/live frontiers, the per-length live cache, and its test hooks.
 */
#include "beam/internal.h"
#include "beam/memory.h"


/* ── Frontier trim ───────────────────────────────────────────── */

/**
 * Live states of one length, discovered by walking rather than by scanning.
 *
 * `trim` above answers the same question in `S * R` work per layer, which is
 * 3.9M at order 4 no matter how little of the trellis is reachable. Under the
 * hierarchical prior every reachable state is live, so the walk's value is in
 * the early layers, where few states are reachable at all.
 *
 * TWO SETS, NOT ONE, and the distinction is load-bearing:
 *
 *   `reached`  forward-reachable from the root. What the tilted and jet
 *              sweeps need: they carry a per-layer rescale computed from the
 *              states PRESENT at that layer, and a prefix that is reachable
 *              but cannot reach a sink still contributed to that scale.
 *              Restricting them to `live` would drop those contributions and
 *              move the last bits of D2 and the entropy.
 *
 *   `live`     reachable AND able to reach a sink. What path counting,
 *              topology, the spectra and top-k need, since those are
 *              properties of complete paths.
 *
 * Both index lists are ASCENDING, which keeps every accumulation in the order
 * the dense loops used and so keeps the arithmetic bit-identical.
 *
 * THE THIRD THING, and the reason nothing downstream reads a weight:
 *
 *   `edge_bits[i][k]` holds bit `x` iff the edge leaving `reached[i][k]` on
 *   residue `x` is finite. Pass 1 has to build those weights anyway to know
 *   where the walk can go; keeping the twenty bits it distilled from them
 *   costs four bytes per reached state and saves pass 1's work being redone
 *   by pass 2, by `path_count` and by `topology`, none of which ever look at
 *   a weight VALUE -- every one of them only ever asks `w[x] != -INFINITY`.
 *   Measured on the 927M foundation: the frontier falls from 70.3 s to 28.4 s
 *   and the path-count sweep from 36.1 s to 0.97 s, for 124 MB of masks
 *   against the 3.6 GB a materialised weight graph would have cost.
 *
 * `mask` is ONE BIT per state, not one byte. At order 4 a byte per state per
 * layer is 56 MB of cache for a fifteen-thousand-sequence donor and 136 MB
 * for the foundation, which would make liveness the largest term in the R3
 * cache by an order of magnitude and would make the donor's cache larger than
 * the foundation's index lists.
 */

/* ── One bit per state ───────────────────────────────────────── */

/*
 * The bitsets carry ONE SPARE WORD past `BITWORDS(S)`. `bit_window20` reads
 * the word after the one holding `base` whenever the twenty bits straddle a
 * word boundary, and paying for eight bytes is cheaper than branching on
 * whether `base` is near the end of the trellis.
 */
#define BEAM_LIVE_BITWORDS(S) ((((size_t)(S)) + 63u) / 64u)


/**
 * The twenty membership bits for states `base .. base + 19`, which is exactly
 * the residue fan-out of one source state: `target = base + x`.
 */
static inline uint32_t live_bit_window20(const uint64_t *b, uint32_t base) {
    const uint32_t w = base >> 6, s = base & 63u;
    uint64_t v = b[w] >> s;
    if (s > 44u) v |= b[w + 1u] << (64u - s);   /* s <= 63, so never a UB shift */
    return (uint32_t)(v & 0xFFFFFull);
}

/*
 * A LAYER'S LIST MAY BE THE LAYER BEFORE IT'S.
 *
 * `live_share_equal_layers` leaves `mask[i]`, `reached[i]`, `edge_bits[i]`
 * and an owned `live[i]` pointing at layer `i - 1`'s wherever the two hold
 * the same thing. It only ever points one layer back, so a run of equal
 * layers is a run of equal pointers, and "is this the pointer before it" is
 * the exact test for "not mine to free" and "not mine to count" -- the same
 * device `live[i] == reached[i]` already is, and for the same reason: no flag
 * to keep in step by hand.
 */
static inline bool live_owns(void *const *list, uint32_t i) {
    return i == 0u || list[i] != list[i - 1u];
}

void beam_live_free(BeamLive *L) {
    if (!L) return;
    if (L->borrowed) { memset(L, 0, sizeof *L); return; }
    if (L->mask) {
        for (uint32_t i = 0; i <= L->len; ++i)
            if (live_owns((void *const *)L->mask, i)) free(L->mask[i]);
        free(L->mask);
    }
    /* `live[i]` is its own allocation, or exactly `reached[i]`, or the layer
     * before it's -- see the build sites below. `reached` is still live here
     * because it is freed after this, not before. */
    if (L->live) {
        for (uint32_t i = 0; i <= L->len; ++i)
            if ((!L->reached || L->live[i] != L->reached[i])
                && live_owns((void *const *)L->live, i))
                free(L->live[i]);
        free(L->live);
    }
    if (L->reached) {
        for (uint32_t i = 0; i <= L->len; ++i)
            if (live_owns((void *const *)L->reached, i)) free(L->reached[i]);
        free(L->reached);
    }
    if (L->edge_bits) {
        for (uint32_t i = 0; i <= L->len; ++i)
            if (live_owns((void *const *)L->edge_bits, i)) free(L->edge_bits[i]);
        free(L->edge_bits);
    }
    free(L->n_live); free(L->n_reached);
    memset(L, 0, sizeof *L);
}

/** Heap bytes one live set holds, for the cache's budget accounting. */
static uint64_t live_bytes(const BeamLive *L) {
    if (L->borrowed) return sizeof(BeamLive);
    const uint64_t words = (uint64_t)BEAM_LIVE_BITWORDS(L->n_states) + 1u;
    uint64_t b = sizeof(BeamLive)
               + (uint64_t)(L->len + 1u) * (4u * sizeof(void *) + 2u * sizeof(uint32_t));
    for (uint32_t i = 0; i <= L->len; ++i) {
        /* Each list once: not where it is the layer before it's. */
        if (live_owns((void *const *)L->mask, i))
            b += words * sizeof(uint64_t);
        if ((!L->live || !L->reached || L->live[i] != L->reached[i])
            && (!L->live || live_owns((void *const *)L->live, i)))
            b += (uint64_t)L->n_live[i] * sizeof(uint32_t);
        if (!L->reached || live_owns((void *const *)L->reached, i))
            b += (uint64_t)L->n_reached[i] * sizeof(uint32_t);
        if (L->edge_bits && L->edge_bits[i]
            && live_owns((void *const *)L->edge_bits, i))
            b += (uint64_t)L->n_reached[i] * sizeof(uint32_t);
    }
    return b;
}

/**
 * Leave one copy of every list a layer has in common with the layer before.
 *
 * A state holds the last `order` residues, so from layer `order` on every
 * layer reaches the same states; where no edge is dead -- every model under
 * the hierarchical prior -- they also carry the same edge bits and the same
 * mask. A model with 160,000 such states was holding 1.3 MB of identical
 * lists for each layer of each length: 400 MB for the lengths of one model,
 * of which one layer's worth per length is information.
 *
 * Decided by the CONTENTS, after the frontier is complete, so nothing about
 * the model has to be true for this to be right: a layer that differs keeps
 * its own. The comparison is a pass over lists the build has just written.
 * Readers only read through these pointers and cannot tell.
 */
static void live_share_equal_layers(BeamLive *L) {
    const size_t mask_bytes = (BEAM_LIVE_BITWORDS(L->n_states) + 1u) * sizeof(uint64_t);
    for (uint32_t i = 1; i <= L->len; ++i) {
        const uint32_t nr = L->n_reached[i], nl = L->n_live[i];
        const bool live_was_reached = L->live[i] == L->reached[i];
        const bool same_reached = nr == L->n_reached[i - 1u] && L->reached[i]
            && L->reached[i - 1u] && L->reached[i] != L->reached[i - 1u]
            && memcmp(L->reached[i], L->reached[i - 1u],
                      (size_t)nr * sizeof(uint32_t)) == 0;
        if (!live_was_reached && L->live[i] && L->live[i - 1u]
            && nl == L->n_live[i - 1u]
            && memcmp(L->live[i], L->live[i - 1u],
                      (size_t)nl * sizeof(uint32_t)) == 0) {
            free(L->live[i]);
            L->live[i] = L->live[i - 1u];
        }
        /* The bits are parallel to `reached`, so they are compared while this
         * layer's `reached` is still its own count's worth either way. */
        if (L->edge_bits[i] && L->edge_bits[i - 1u] && nr == L->n_reached[i - 1u]
            && memcmp(L->edge_bits[i], L->edge_bits[i - 1u],
                      (size_t)nr * sizeof(uint32_t)) == 0) {
            free(L->edge_bits[i]);
            L->edge_bits[i] = L->edge_bits[i - 1u];
        }
        if (same_reached) {
            free(L->reached[i]);
            L->reached[i] = L->reached[i - 1u];
            if (live_was_reached) L->live[i] = L->reached[i];
        }
        if (L->mask[i] && L->mask[i - 1u]
            && memcmp(L->mask[i], L->mask[i - 1u], mask_bytes) == 0) {
            free(L->mask[i]);
            L->mask[i] = L->mask[i - 1u];
        }
    }
}

/**
 * Order the ENTRIES of an ascending index list so the low digits vary
 * slowest: `in[out[k]] % sk` non-decreasing in `k`.
 *
 * A counting sort over the `state_shift` buckets, which is 9,261 at order 4 --
 * cheaper than a comparison sort and stable, though stability does not matter
 * here: the order is used to fetch weights and to group the sources that
 * share their low digits, and neither cares how a group is arranged.
 *
 * It emits POSITIONS rather than states so the caller can write what it
 * learns about `in[j]` straight back into a list that is parallel to `in` and
 * therefore still ascending. `out` must hold `n` entries and `cnt` must hold
 * `sk + 1`; the input is left untouched, because the caller's index list has
 * to stay ascending for the accumulations that read it.
 */
static void sort_low_digit(const uint32_t *in, uint32_t n, uint32_t sk,
                           uint32_t *cnt, uint32_t *out) {
    if (!n) return;
    memset(cnt, 0, ((size_t)sk + 1u) * sizeof(uint32_t));
    for (uint32_t k = 0; k < n; ++k) cnt[in[k] % sk + 1u]++;
    for (uint32_t b = 0; b < sk; ++b) cnt[b + 1u] += cnt[b];
    for (uint32_t k = 0; k < n; ++k) out[cnt[in[k] % sk]++] = k;
}

/* Whether `v[0..n)` strictly ascends. */
static inline bool live_ascends(const uint32_t *v, uint32_t n) {
    for (uint32_t k = 1; k < n; ++k)
        if (v[k - 1u] >= v[k]) return false;
    return true;
}

/* Whether every index list of `L` strictly ascends: what every consumer
 * relies on to accumulate in the order the dense loops did. */
static inline bool live_lists_ascend(const BeamLive *L) {
    for (uint32_t i = 0; i <= L->len; ++i)
        if (!live_ascends(L->reached[i], L->n_reached[i])
            || !live_ascends(L->live[i], L->n_live[i]))
            return false;
    return true;
}

/*
 * Whether every edge that leaves any state, on any layer of any length, is
 * finite -- so that a frontier's edge bits are all set and none of them has
 * to be read out of a weight.
 *
 * An edge's weight is `weight_forward * f`, plus `weight_backward * b` once
 * there is a residue old enough to settle, where `f` and `b` are cells of the
 * finalized tables. Under the hierarchical prior no cell is dead: a prior
 * strength must be positive, the tables are formed in logs, and a model
 * built with the weakest strength a double can hold still has every cell
 * finite. That is every model the library builds. But it is a property of
 * the tables in hand, so it is established from them rather than assumed, by
 * finding their least cell once (`beam_rows_least_cell`) and keeping it
 * where everything else derived from the tables is kept and dropped.
 *
 * With weights that are not negative, a product or a sum rounds to no less
 * than the same product or sum of smaller operands. So if the least cell
 * gives a finite forward term and a finite sum, every cell does, and the
 * test below is the whole proof. It is false, and the weights are read as
 * before, for a table with a dead cell, for a weight large enough to
 * overflow, and for a weight that is negative or not a number.
 */
bool beam_live_edges_all_finite(const BeamModel *m) {
    double least;
    if (!beam_live_cache_least_cell(m, &least)) {
        least = beam_rows_least_cell(m);
        beam_live_cache_least_cell_publish(m, least);
    }
    const double wf = m->cfg.weight_forward;
    const double wb = m->cfg.weight_backward;
    if (!(wf >= 0.0 && wb >= 0.0)) return false;
    const double f = wf * least;
    return f > -INFINITY && f + wb * least > -INFINITY;
}

/*
 * Whether every state the last layer of any length reaches can finish there.
 *
 * A tail is at most `state_order` terms `weight_backward * b`, added to zero
 * one at a time (`tail_weights`, dp/edge_weights_kernels.h), each `b` a cell
 * of the finalized tables; a reached state of the last layer holds residues
 * in every slot a term reads, so no term is refused for a sentinel. By the
 * same rounding argument as above, the running sum is never less than the
 * same number of terms `weight_backward * least`. If that sum is finite at
 * its longest, every tail of every length is.
 */
static bool live_tails_all_finite(const BeamModel *m) {
    double least;
    if (!beam_live_cache_least_cell(m, &least)) {
        least = beam_rows_least_cell(m);
        beam_live_cache_least_cell_publish(m, least);
    }
    const double wb = m->cfg.weight_backward;
    if (!(wb >= 0.0)) return false;
    double total = 0.0;
    for (uint32_t r = 0; r < m->state_order; ++r) total += wb * least;
    return total > -INFINITY;
}

/*
 * WHETHER A LENGTH'S FRONTIER IS A PREFIX OF A LONGER ONE'S.
 *
 * With no dead edge, what layer `i` reaches is decided by `i` alone: the
 * states holding the last `min(i, order)` residues, each with every edge
 * bit set. With no dead tail, every state the last layer reaches is live;
 * and then so is every state of the layer before it, since it has an edge
 * (all of them) into a live state, and so on down to the root. So `live`
 * is `reached` on every layer, whatever the length -- and layer `i` of the
 * frontier of length `len` is, list for list, layer `i` of the frontier of
 * any length from `len` up that the model has a slot for.
 *
 * That is every model the library builds, and it kept those lists once per
 * length: 33 MB on an amino-acid model at order 4 whose longest length's
 * frontier is 1.4 MB, and a second of building them on one thread. Now the model
 * keeps the frontier of its longest length, and a shorter length's is the
 * same arrays read as far as its own last layer.
 *
 * Decided from the tables in hand, like the edge bits, and false for a
 * model with a dead cell, which keeps a frontier per length as before.
 */
static bool live_is_a_prefix(const BeamModel *m) {
    return beam_live_edges_all_finite(m) && live_tails_all_finite(m);
}

/* Whether every reached state of layer `i` has a finite weight on every
 * residue: what a checked build holds the shortcut above to, a layer at a
 * time. `row` is scratch for one state's weights. */
static inline bool layer_edges_all_finite(const BeamModel *m, uint32_t i,
                                          uint32_t len, const BeamLive *L,
                                          double *row) {
    for (uint32_t j = 0; j < L->n_reached[i]; ++j) {
        beam_state_weights(m, i, len, L->reached[i][j], row);
        for (uint32_t x = 0; x < m->n_residues; ++x)
            if (row[x] == -INFINITY) return false;
    }
    return true;
}

static BeamError trim_frontier(const BeamModel *m, uint32_t len, BeamLive *L) {
    const uint32_t A  = m->n_alphabet;
    const uint32_t R  = m->n_residues;
    const uint32_t S  = m->n_states;
    const uint32_t SK = m->state_shift;
    const size_t   BW = BEAM_LIVE_BITWORDS(S) + 1u;

    memset(L, 0, sizeof *L);
    L->len       = len;
    L->n_states  = S;
    L->mask      = (uint64_t **)calloc(len + 1u, sizeof(uint64_t *));
    L->live      = (uint32_t **)calloc(len + 1u, sizeof(uint32_t *));
    L->reached   = (uint32_t **)calloc(len + 1u, sizeof(uint32_t *));
    L->edge_bits = (uint32_t **)calloc(len + 1u, sizeof(uint32_t *));
    L->n_live    = (uint32_t *)calloc(len + 1u, sizeof(uint32_t));
    L->n_reached = (uint32_t *)calloc(len + 1u, sizeof(uint32_t));
    uint32_t *buf  = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    uint32_t *order_buf = (uint32_t *)malloc((size_t)S * sizeof(uint32_t));
    uint32_t *bucket = (uint32_t *)malloc(((size_t)SK + 1u) * sizeof(uint32_t));
    double   *row  = (double *)malloc((size_t)R * sizeof(double));
#define BEAM_FRONTIER_FAIL()                                                   \
    do { free(buf); free(row); free(order_buf); free(bucket);                 \
         beam_live_free(L);                                                        \
         return BEAM_EALLOC("the frontier-trim buffers"); } while (0)
    if (!L->mask || !L->live || !L->reached || !L->edge_bits || !L->n_live
        || !L->n_reached || !buf || !row || !order_buf || !bucket)
        BEAM_FRONTIER_FAIL();
    for (uint32_t i = 0; i <= len; ++i) {
        L->mask[i] = (uint64_t *)calloc(BW, sizeof(uint64_t));
        if (!L->mask[i]) BEAM_FRONTIER_FAIL();
    }

    /* All residues' bits when no edge of this model is dead, and 0 when the
     * bits have to come from the weights. A length the model has no slot for
     * is not one its tables were built for, and is left to the weights. */
    const uint32_t every_edge =
        (len < m->n_len_slots && beam_live_edges_all_finite(m))
            ? (uint32_t)((1ull << R) - 1u) : 0u;

    /* ── pass 1: forward reachability, and the edge bits it distils ── */
    L->reached[0] = (uint32_t *)malloc(sizeof(uint32_t));
    if (!L->reached[0]) BEAM_FRONTIER_FAIL();
    L->reached[0][0] = S - 1u;          /* the all-sentinel root */
    L->n_reached[0]  = 1u;

    for (uint32_t i = 0; i < len; ++i) {
        const uint32_t nr = L->n_reached[i];
        uint32_t n = 0;
        if (nr) {
            L->edge_bits[i] = (uint32_t *)malloc((size_t)nr * sizeof(uint32_t));
            if (!L->edge_bits[i]) BEAM_FRONTIER_FAIL();
        }
        uint32_t *eb = L->edge_bits[i];
        /*
         * VISIT ORDER, not sparsity, is what decides this loop's cost.
         *
         * `beam_layer_weights` iterates by the state's LOW digits, and its
         * comment explains why: the backward wide table is indexed `t*A + x`,
         * so low-digit-major turns a half-gigabyte table into one sequential
         * scan instead of millions of scattered lookups. Worth two to three
         * times.
         *
         * Walking `reached` in ascending state order threw that away. It did
         * not show at 0.12% liveness, where skipping 99.9% of the trellis
         * swamps everything; it showed at 40%, where the frontier LOST to the
         * dense build it replaced and `hill_number(0)` became the slowest
         * analytic on the 927M foundation -- 59.9s against 29.3s for an
         * unconverted one. Sorting the frontier into low-digit order restores
         * the access pattern and is worth 1.17x-2.01x on the same states.
         *
         * The index lists this function emits stay ASCENDING: consumers
         * accumulate in that order and changing it would move the arithmetic.
         * Only the order in which weights are FETCHED changes here. That is
         * why the sort hands back POSITIONS: the bits land in `eb[j]`, which
         * is parallel to the ascending `reached[i]`, whatever order they were
         * computed in.
         */
        sort_low_digit(L->reached[i], nr, SK, bucket, order_buf);
        if (every_edge) {
            /* Nothing to fetch: the weights were being built, a row per
             * state and a cell per edge, to learn that each was finite. */
            for (uint32_t j = 0; j < nr; ++j) eb[j] = every_edge;
            BEAM_INVARIANT(layer_edges_all_finite(m, i, len, L, row),
                           "a model whose least cell is finite has no dead "
                           "edge on any layer");
        } else {
            for (uint32_t k = 0; k < nr; ++k) {
                const uint32_t j = order_buf[k];
                beam_state_weights(m, i, len, L->reached[i][j], row);
                uint32_t b = 0;
                for (uint32_t x = 0; x < R; ++x)
                    if (row[x] != -INFINITY) b |= 1u << x;
                eb[j] = b;
            }
        }
        /*
         * Expansion reads the bits, so it costs no table lookups at all, and
         * it walks the sources in the low-digit order the fetch above just
         * used, because that order hands the targets over already sorted.
         *
         * A source `oldest * SK + t` leads to `t * A + x`: its targets depend
         * on its low digits alone. In low-digit order the sources that share
         * a `t` are neighbours, so their bits can be gathered into one word,
         * and `t` ascends from one group to the next, so `t * A + x` does
         * too -- every target once, in ascending order, as it is written.
         *
         * This loop used to run in ascending source order, mark each target
         * in a byte per state so as to list it once, and sort the list
         * afterwards. The set is the same one, and nothing is left to sort.
         */
        {
            const uint32_t *rd = L->reached[i];
            for (uint32_t k = 0; k < nr; ) {
                const uint32_t t = rd[order_buf[k]] % SK;
                uint32_t b = 0;
                do b |= eb[order_buf[k++]];
                while (k < nr && rd[order_buf[k]] % SK == t);
                const uint32_t base = t * A;
                while (b) {
                    const uint32_t x = (uint32_t)__builtin_ctz(b);
                    b &= b - 1u;
                    buf[n++] = base + x;
                }
            }
        }
        L->n_reached[i + 1] = n;
        if (n) {
            L->reached[i + 1] = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (!L->reached[i + 1]) BEAM_FRONTIER_FAIL();
            memcpy(L->reached[i + 1], buf, (size_t)n * sizeof(uint32_t));
        }
    }

    /* ── pass 2: backward liveness, over reached states only ── */
    double *tail = (double *)malloc((size_t)S * sizeof(double));
    if (!tail) BEAM_FRONTIER_FAIL();
    beam_tail_weights(m, len, tail);   /* O(S), once per length, not per layer */
    {
        uint32_t n = 0;
        for (uint32_t k = 0; k < L->n_reached[len]; ++k) {
            const uint32_t st = L->reached[len][k];
            if (tail[st] != -INFINITY) { live_bit_set(L->mask[len], st); buf[n++] = st; }
        }
        L->n_live[len] = n;
        if (n == L->n_reached[len]) {
            /* Every reached state survived. `live` is a subset of `reached`
             * and both are strictly ascending, so equal counts prove the two
             * lists are equal -- alias rather than copy. Consumers only ever
             * read through the pointer, so they cannot tell the difference;
             * 126 of the foundation's 400 layers land here, 5.42 MiB. */
            L->live[len] = L->reached[len];
        } else if (n) {
            L->live[len] = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (!L->live[len]) { free(tail); BEAM_FRONTIER_FAIL(); }
            memcpy(L->live[len], buf, (size_t)n * sizeof(uint32_t));
        }
    }
    free(tail);

    /*
     * No weights here, and no fetch order to get right: pass 1 already
     * reduced every edge to the one bit this test needs, and the twenty
     * targets of a source are twenty CONSECUTIVE states, so the whole
     * `for x: w[x] finite && next_layer_live[base + x]` loop collapses to one
     * masked window fetch and an AND. This is where the second half of R2's
     * saving comes from: pass 2 used to recompute everything pass 1 had
     * thrown away, in the slower of the two possible orders.
     */
    for (int32_t i = (int32_t)len - 1; i >= 0; --i) {
        const uint64_t *nb = L->mask[i + 1];
        const uint32_t *rd = L->reached[i];
        const uint32_t *eb = L->edge_bits[i];
        const uint32_t nr = L->n_reached[i];
        uint32_t n = 0;
        /* `reached[i]` IS ascending and `live` is assembled straight from it,
         * so the list stays in the order consumers accumulate in. */
        for (uint32_t j = 0; j < nr; ++j) {
            const uint32_t st = rd[j];
            if (eb[j] & live_bit_window20(nb, (st % SK) * A)) {
                live_bit_set(L->mask[i], st);
                buf[n++] = st;
            }
        }
        L->n_live[i] = n;
        if (n == nr) {
            L->live[i] = L->reached[i];        /* equal lists; see above */
        } else if (n) {
            L->live[i] = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (!L->live[i]) BEAM_FRONTIER_FAIL();
            memcpy(L->live[i], buf, (size_t)n * sizeof(uint32_t));
        }
    }
#undef BEAM_FRONTIER_FAIL

    free(buf); free(row); free(order_buf); free(bucket);
    live_share_equal_layers(L);
    BEAM_INVARIANT(live_lists_ascend(L),
                   "a frontier's reached and live states are listed in "
                   "strictly ascending order");
    return BEAM_OK;
}


/* ── Acquiring a live set ────────────────────────────────────── */

/**
 * A live set for `len`, from the cache when there is one and freshly built
 * when there is not.
 *
 * The caller MUST pair this with `beam_live_release`, and must not hold the
 * returned pointer across anything that could mutate the model.
 *
 * The cache's storage, bound and locking are in memory/live_cache.c. What
 * stays here is the decision to build and the ownership of what was built:
 * `beam_live_cache_publish` either adopts the set -- after which this handle
 * must not free it -- or hands back the entry another thread published, or
 * declines for want of budget and leaves the caller to use and free its own.
 */
/**
 * Lengthen `L` to `top` layers by repeating its last one, if its last layer
 * is already the layer before it -- every list the same pointer. Returns
 * false, changing nothing, if it is not or the arrays cannot be grown.
 *
 * The last layer of a frontier has no edge bits of its own (no edge leaves
 * it), so as an inner layer it takes those of the layer before, like the
 * rest.
 */
static bool live_repeat_last_layer(BeamLive *L, uint32_t top) {
    const uint32_t n = L->len;
    if (n < 2u || top <= n) return false;
    if (L->reached[n] != L->reached[n - 1u] || L->live[n] != L->live[n - 1u]
        || L->mask[n] != L->mask[n - 1u]
        || L->n_reached[n] != L->n_reached[n - 1u]
        || L->n_live[n] != L->n_live[n - 1u]
        || L->edge_bits[n - 1u] == NULL)
        return false;
    const size_t layers = (size_t)top + 1u;
    uint64_t **mask = (uint64_t **)calloc(layers, sizeof *mask);
    uint32_t **live = (uint32_t **)calloc(layers, sizeof *live);
    uint32_t **reached = (uint32_t **)calloc(layers, sizeof *reached);
    uint32_t **edge_bits = (uint32_t **)calloc(layers, sizeof *edge_bits);
    uint32_t *n_live = (uint32_t *)calloc(layers, sizeof *n_live);
    uint32_t *n_reached = (uint32_t *)calloc(layers, sizeof *n_reached);
    if (!mask || !live || !reached || !edge_bits || !n_live || !n_reached) {
        free(mask); free(live); free(reached); free(edge_bits);
        free(n_live); free(n_reached);
        return false;
    }
    for (uint32_t i = 0; i <= top; ++i) {
        const uint32_t from = i < n ? i : n;
        mask[i] = L->mask[from];
        live[i] = L->live[from];
        reached[i] = L->reached[from];
        n_live[i] = L->n_live[from];
        n_reached[i] = L->n_reached[from];
        /* Edge bits stop one layer short of the end, at both lengths. */
        if (i < top) edge_bits[i] = L->edge_bits[i < n ? i : n - 1u];
    }
    free(L->mask); free(L->live); free(L->reached); free(L->edge_bits);
    free(L->n_live); free(L->n_reached);
    L->mask = mask; L->live = live; L->reached = reached;
    L->edge_bits = edge_bits; L->n_live = n_live; L->n_reached = n_reached;
    L->len = top;
    return true;
}

/* Whether `got` is, list for list, the frontier `own`. */
static inline bool live_same(const BeamLive *got, const BeamLive *own) {
    const size_t mb = (BEAM_LIVE_BITWORDS(own->n_states) + 1u) * sizeof(uint64_t);
    bool same = got->len == own->len && got->n_states == own->n_states;
    for (uint32_t i = 0; same && i <= own->len; ++i) {
        const size_t nr = (size_t)own->n_reached[i] * sizeof(uint32_t);
        same = got->n_reached[i] == own->n_reached[i]
            && got->n_live[i] == own->n_live[i]
            && memcmp(got->reached[i], own->reached[i], nr) == 0
            && memcmp(got->live[i], own->live[i],
                      (size_t)own->n_live[i] * sizeof(uint32_t)) == 0
            && memcmp(got->mask[i], own->mask[i], mb) == 0
            && (i == own->len
                || memcmp(got->edge_bits[i], own->edge_bits[i], nr) == 0);
    }
    return same;
}

/* Whether `got` is, list for list, the frontier built for `len`. The
 * checked build's proof of `live_is_a_prefix`, at the cost of the build
 * the prefix saves. */
static inline bool live_is_the_frontier_of(const BeamModel *m, uint32_t len,
                                           const BeamLive *got) {
    BeamLive own;
    if (trim_frontier(m, len, &own) != BEAM_OK) return true;   /* no verdict */
    const bool same = live_same(got, &own);
    beam_live_free(&own);
    return same;
}

/**
 * The frontier of the model's longest length, from the cache, built and
 * offered to it if it is not there. `*out` is NULL, with no error, when the
 * cache has no room for it.
 */
static BeamError live_longest(const BeamModel *m, uint32_t len,
                              const BeamLive **out) {
    bool worth_building = false;
    *out = beam_live_cache_longest(m, &worth_building);
    if (*out || !worth_building) return BEAM_OK;
    /* A length that stops at or before the order is cheaper to build than
     * the lists it would share, which run one layer further; it is built
     * for itself, and shares once a longer length has asked. */
    if (len <= m->state_order) return BEAM_OK;
    /*
     * Built short and repeated, not built long. A layer's list is decided by
     * the layer before it and its edge bits, and here every bit is set; so
     * once a layer has the list of the layer before it, every later layer
     * has it too. That happens one layer past the order, where the state
     * holds no sentinel any more. The frontier of length `order + 1` shows
     * it -- its last layer pointing at the one before -- and the layers out
     * to the longest length are that pointer again, which is what building
     * them and finding them equal would have left. If it does not show it,
     * or the model is too short to have such a layer, the longest length is
     * built outright.
     *
     * The first reader of a model pays for this, and asked for one length
     * it used to pay for that length alone. Built outright, the lists cost
     * an amino-acid model at order 4 some 50 ms on one thread whatever was
     * asked; built short they cost what a frontier of length 5 does, which
     * is no more than the length asked for costs.
     */
    const uint32_t top = m->n_len_slots - 1u;
    const uint32_t seam = m->state_order + 1u;
#if BEAM_CHECKED
    /* The checked build builds the longest length outright first, and holds
     * the repeated lists to it below. First, because building it is what
     * reads every layer's weights against the least cell the model claims
     * (`trim_frontier`), and a claim that is false has to be refused there,
     * before anything is built on it. */
    BeamLive outright;
    const bool have_outright = trim_frontier(m, top, &outright) == BEAM_OK;
#endif
    BeamLive built;
    BeamError err = trim_frontier(m, seam < top ? seam : top, &built);
    if (err == BEAM_OK && built.len < top && !live_repeat_last_layer(&built, top)) {
        beam_live_free(&built);
        err = trim_frontier(m, top, &built);
    }
#if BEAM_CHECKED
    if (have_outright) {
        BEAM_INVARIANT(err != BEAM_OK || live_same(&built, &outright),
                       "the lists repeated out from a short frontier are "
                       "the frontier of the longest length");
        beam_live_free(&outright);
    }
#endif
    if (err != BEAM_OK) return err;
    bool adopted = false;
    *out = beam_live_cache_longest_publish(m, &built, live_bytes(&built),
                                           &adopted);
    if (!adopted) beam_live_free(&built);   /* another thread's, or no room */
    return BEAM_OK;
}

void beam_live_release(LiveHandle *h) {
    if (!h) return;
    if (!h->cached) beam_live_free(&h->scratch);
    h->L = NULL;
}

BeamError beam_live_acquire(const BeamModel *m, uint32_t len,
                             LiveHandle *h) {
    memset(h, 0, sizeof *h);

    if (len >= m->n_len_slots) {          /* callers check, but do not trust it */
        return trim_frontier(m, len, &h->scratch);
    }

    const BeamLive *hit = beam_live_cache_lookup(m, len);
    if (hit) { h->L = hit; h->cached = true; return BEAM_OK; }

    if (live_is_a_prefix(m)) {
        const BeamLive *longest = NULL;
        BeamError lerr = live_longest(m, len, &longest);
        if (lerr != BEAM_OK) return lerr;
        if (longest) {
            /* The longest length's arrays, read as far as layer `len`. */
            BeamLive view = *longest;
            view.len = len;
            view.borrowed = true;
            BEAM_INVARIANT(live_is_the_frontier_of(m, len, &view),
                           "a prefix of the longest frontier is the frontier "
                           "of the shorter length");
            bool adopted = false;
            const BeamLive *entry = beam_live_cache_publish(
                m, len, &view, live_bytes(&view), &adopted);
            if (entry) {
                h->L = entry;
                h->cached = true;
            } else {
                /* No room for even the entry: read the cache's arrays from
                 * the handle. Releasing a borrowed set frees nothing. */
                h->scratch = view;
                h->L = &h->scratch;
                h->cached = false;
            }
            return BEAM_OK;
        }
        /* The longest frontier does not fit the cache, or this length is
         * too short to be worth building it for: a frontier of its own, as
         * for a model that has a dead edge. */
    }

    BeamError err = trim_frontier(m, len, &h->scratch);
    if (err != BEAM_OK) return err;

    bool adopted = false;
    const BeamLive *entry = beam_live_cache_publish(
        m, len, &h->scratch, live_bytes(&h->scratch), &adopted);

    if (adopted) {
        /* The set now belongs to the cache; the handle must not free it. */
        memset(&h->scratch, 0, sizeof h->scratch);
        h->L = entry;
        h->cached = true;
    } else if (entry) {
        beam_live_free(&h->scratch);      /* another thread published first */
        h->L = entry;
        h->cached = true;
    } else {
        h->L = &h->scratch;               /* over budget: build and discard */
        h->cached = false;
    }
    return BEAM_OK;
}


/* ── Test hooks ──────────────────────────────────────────────── */

BeamError beam_live_build(const BeamModel *m, uint32_t len, BeamLive *out) {
    return trim_frontier(m, len, out);
}

/**
 * Re-derive everything `trim_frontier` claims and report the first claim that
 * does not hold. See `beam/live_frontier.h` for the verdicts.
 *
 * The expensive one is `BEAM_LIVE_SELFCHECK_BITS`: for EVERY reached state
 * of EVERY layer it rebuilds the weights the frontier distilled its mask
 * from and checks the twenty bits one at a time. That is the single new
 * invariant R2 introduces, and it is the one that cannot be inferred from a
 * matching answer -- a wrong bit on a state nothing else reaches would leave
 * every published number unchanged until the day a model reached it.
 */
BeamLiveCheck beam_live_selfcheck(const BeamModel *m, uint32_t len) {
    if (!m || !m->finalized) return BEAM_LIVE_SELFCHECK_BUILD;
    const uint32_t R  = m->n_residues;
    const uint32_t S  = m->n_states;
    const uint32_t SK = m->state_shift;

    BeamLive L;
    if (trim_frontier(m, len, &L) != BEAM_OK)
        return BEAM_LIVE_SELFCHECK_BUILD;

    BeamLiveCheck rc = BEAM_LIVE_OK;
    double *row = (double *)malloc((size_t)R * sizeof(double));
    uint8_t *led = (uint8_t *)malloc(S);
    if (!row || !led) {
        free(row); free(led);
        beam_live_free(&L);
        return BEAM_LIVE_SELFCHECK_BUILD;
    }

    if (L.n_reached[0] != 1u || L.reached[0][0] != S - 1u)
        rc = BEAM_LIVE_SELFCHECK_ROOT;

    for (uint32_t i = 0; !rc && i <= len; ++i) {
        /* Both index lists are STRICTLY ascending. Not a style rule: the
         * sweeps accumulate in this order and a permutation of it would move
         * the last bits of every floating-point total. */
        for (uint32_t k = 1; k < L.n_reached[i]; ++k)
            if (L.reached[i][k] <= L.reached[i][k - 1u])
                { rc = BEAM_LIVE_SELFCHECK_REACH_ORDER; break; }
        for (uint32_t k = 1; !rc && k < L.n_live[i]; ++k)
            if (L.live[i][k] <= L.live[i][k - 1u])
                { rc = BEAM_LIVE_SELFCHECK_LIVE_ORDER; break; }
        if (rc) break;

        /* `live` is exactly the set `mask` marks, and it is a subset of
         * `reached`: a state nothing reaches cannot be on a complete path. */
        uint32_t marked = 0;
        for (uint32_t s = 0; s < S; ++s) if (live_bit_get(L.mask[i], s)) marked++;
        if (marked != L.n_live[i]) { rc = BEAM_LIVE_SELFCHECK_MASK; break; }
        for (uint32_t k = 0; k < L.n_live[i]; ++k)
            if (!live_bit_get(L.mask[i], L.live[i][k]))
                { rc = BEAM_LIVE_SELFCHECK_MASK; break; }
        if (rc) break;
        {
            uint32_t a = 0;
            for (uint32_t k = 0; k < L.n_live[i]; ++k) {
                while (a < L.n_reached[i] && L.reached[i][a] < L.live[i][k]) a++;
                if (a >= L.n_reached[i] || L.reached[i][a] != L.live[i][k])
                    { rc = BEAM_LIVE_SELFCHECK_SUBSET; break; }
            }
        }
        if (rc || i == len) continue;

        /* THE new invariant: bit x of edge_bits[i][k] iff the edge leaving
         * reached[i][k] on residue x is finite. */
        memset(led, 0, S);
        for (uint32_t k = 0; k < L.n_reached[i]; ++k) {
            beam_state_weights(m, i, len, L.reached[i][k], row);
            uint32_t want = 0;
            for (uint32_t x = 0; x < R; ++x) {
                if (row[x] == -INFINITY) continue;
                want |= 1u << x;
                led[(L.reached[i][k] % SK) * m->n_alphabet + x] = 1u;
            }
            if (L.edge_bits[i][k] != want)
                { rc = BEAM_LIVE_SELFCHECK_BITS; break; }
        }
        if (rc) break;

        /* The next layer is exactly the states those finite edges lead to:
         * each of them listed, and nothing else. Taken from the weights
         * rather than from the bits, and marked a state at a time, so it
         * shares nothing with the way the frontier lists them. */
        uint32_t n_led = 0;
        for (uint32_t s = 0; s < S; ++s) n_led += led[s];
        if (n_led != L.n_reached[i + 1u])
            { rc = BEAM_LIVE_SELFCHECK_REACH_SET; break; }
        for (uint32_t k = 0; k < L.n_reached[i + 1u]; ++k)
            if (!led[L.reached[i + 1u][k]])
                { rc = BEAM_LIVE_SELFCHECK_REACH_SET; break; }
    }

    free(row); free(led);
    beam_live_free(&L);
    return rc;
}

