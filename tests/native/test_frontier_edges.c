/**
 * @file test_frontier_edges.c
 * @brief A frontier listed without reading a weight.
 *
 * A frontier records, for every state it reaches, which residues leave it on
 * a finite edge. It used to learn that by building the state's weights and
 * looking at them. Under the hierarchical prior every one of them is finite,
 * on every model the library builds, so the frontier now asks once whether
 * the tables hold a dead cell at all (`beam_live_edges_all_finite`) and, if
 * they do not, sets every bit without a lookup.
 *
 * Nothing here is about an answer: with the shortcut or without it a
 * frontier is the same bytes, and the suites that compare values would not
 * notice a shortcut that was never taken. What can go wrong is the PROOF --
 * a place a dead cell can be that the scan does not look, a weight the
 * argument does not cover, a verdict that outlives the tables it was about
 * -- so each test puts one such thing in front of it and asks two questions:
 * what did it decide, and is the frontier built on that decision still the
 * one the weights give (`beam_live_selfcheck`, which reads every weight).
 *
 * No finalized model has a dead cell, so the ones here are made by hand, the
 * way `test_live_alias.c` makes its dead states.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#define HAVE_FORK 1
#else
#define HAVE_FORK 0
#endif

#include "beam/common.h"
#include "beam/model.h"

#include "../../src/native/internal/beam/internal.h"
#include "../../src/native/internal/beam/memory.h"

#include "test_utils.h"

#ifdef _OPENMP
#include <omp.h>
#endif


#define MAX_LEN 9u
#define ORDER   3u

#define N_TRAIN 12
static const char *TRAIN[N_TRAIN] = {
    "CASSF",  "CASSY",  "CAGSF",  "CGSSF",  "CASSL",   "CTSSF",
    "CASSQE", "CASSYW", "CAGSFK", "CGSSFP", "CASSLNM", "CTSSFRQ",
};
static const double WEIGHT[N_TRAIN] = { 40,25,18,15,12,10,9,8,7,6,5,4 };

static BeamModel *build(bool sparse) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = ORDER;
    cfg.max_length = MAX_LEN;
    cfg.sparse = sparse;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, TRAIN, WEIGHT, N_TRAIN) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* The first verdict the self-check gives over every length, or OK. It reads
 * every weight of every reached state, so it is what says whether a frontier
 * built on the shortcut's decision is the frontier the weights give. */
static BeamLiveCheck frontiers_check(const BeamModel *m, uint32_t *at) {
    for (uint32_t len = 1; len <= MAX_LEN; ++len) {
        const BeamLiveCheck rc = beam_live_selfcheck(m, len);
        if (rc != BEAM_LIVE_OK) { if (at) *at = len; return rc; }
    }
    return BEAM_LIVE_OK;
}

/* Fails the calling test unless the frontiers of `m` are the weights'. */
#define ASSERT_FRONTIERS(m, what)                                             \
    do {                                                                      \
        uint32_t at_ = 0;                                                     \
        const BeamLiveCheck rc_ = frontiers_check((m), &at_);                 \
        if (rc_ != BEAM_LIVE_OK) {                                            \
            printf("FAIL: %s: len=%u selfcheck %d: %s\n", (what), at_,       \
                   (int)rc_, beam_live_check_name(rc_));                      \
            fail_count++;                                                     \
            return;                                                           \
        }                                                                     \
    } while (0)

/* How many rows a table's directory hands out: `lin_n_slots` of row_home.c,
 * which is file-static there. */
static uint64_t n_slots(const BeamSparseRows *t) {
    if (t->n_pool && !t->pool_id) return t->n_pool;
    return beam_sparse_n_rows(t);
}

/*
 * Make one stored cell of a sparse table dead, and make it a cell that is
 * NOT the first of any row: a scan that looked at one residue of each row
 * would otherwise pass for one that looks at all of them.
 *
 * A row held as plain doubles gives up its last residue. A packed row's
 * cells are positions in a dictionary other rows share, so the value killed
 * is one that no row of the same dictionary uses for residue 0. False when
 * the table has no such cell.
 */
static bool kill_a_stored_cell(const BeamSparseRows *t, uint32_t R) {
    const uint64_t n = n_slots(t);
    for (uint64_t a = 0; a < n; ++a) {
        const BeamLogRow ra = beam_sparse_log_slot(t, (uint32_t)a);
        if (!ra.present) continue;
        if (ra.dense) {
            ((double *)ra.dense)[(size_t)(R - 1u) * ra.step] = -INFINITY;
            return true;
        }
        for (uint32_t x = 1; x < R; ++x) {
            if (!((ra.mask >> x) & 1u)) continue;
            const uint16_t idx =
                ra.index[__builtin_popcount(ra.mask & ((1u << x) - 1u))];
            bool first_of_a_row = false;
            for (uint64_t b = 0; b < n && !first_of_a_row; ++b) {
                const BeamLogRow rb = beam_sparse_log_slot(t, (uint32_t)b);
                first_of_a_row = rb.present && !rb.dense && rb.dict == ra.dict
                              && (rb.mask & 1u) && rb.index[0] == idx;
            }
            if (first_of_a_row) continue;
            ((double *)ra.dict)[idx] = -INFINITY;
            return true;
        }
    }
    return false;
}


/**
 * A built model has no dead edge, and the frontier is told so.
 *
 * If the decision came back false here nothing would be wrong and nothing
 * would say so: every frontier would be found the slow way, as it was. So
 * this is the test that the shortcut is taken at all. The least cell it
 * rests on must be finite and no greater than anything a lookup returns,
 * and both layouts, being the same model, must be decided alike.
 */
static void test_a_built_model_has_no_dead_edge(void) {
    for (int sparse = 0; sparse <= 1; ++sparse) {
        BeamModel *m = build(sparse != 0);
        ASSERT_MSG(m != NULL, "model did not build");
        beam_live_cache_drop(m);
        double least = 0.0;
        ASSERT_MSG(!beam_live_cache_least_cell(m, &least),
                   "the cache knew a least cell before anything asked");

        ASSERT_MSG(beam_live_edges_all_finite(m),
                   "a built model was not found free of dead edges");
        ASSERT_MSG(beam_live_cache_least_cell(m, &least),
                   "the least cell was not kept");
        ASSERT_MSG(isfinite(least) && least < 0.0,
                   "the least cell of a built model is not a log probability");

        /* Against every cell a lookup can return, read the way the kernels
         * read them rather than the way the scan walks the storage. */
        const uint32_t R = m->n_residues;
        double seen = INFINITY;
        for (uint32_t d = 0; d < BEAM_DIRS; ++d)
            for (uint32_t depth = 0; depth < m->max_len; ++depth)
                for (uint32_t ctx = 0; ctx < m->n_ctx; ++ctx) {
                    const BeamLogRow r = beam_lp_row(m, (BeamDir)d, depth, ctx);
                    for (uint32_t x = 0; x < R; ++x) {
                        const double v = beam_log_cell(&r, x);
                        if (v < seen) seen = v;
                    }
                }
        ASSERT_MSG(least <= seen, "a lookup returned less than the least cell");
        /* A dense table IS the lookups, cell for cell. */
        if (!sparse)
            ASSERT_MSG(least == seen,
                       "the least cell of a dense table is not its least cell");

        ASSERT_FRONTIERS(m, sparse ? "sparse" : "dense");
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * A dead cell is found wherever the tables can hold one.
 *
 * A lookup resolves to a stored row of the top table, a stored row of one of
 * the lower levels, or the uniform row, in either direction; a dense model
 * has its two tables. One cell is killed in each of those places in turn, on
 * a fresh model, and each time the decision must be that the weights have to
 * be read -- and the frontier read from them must still pass its check.
 *
 * Some of these cells no frontier of this small model ever reads. That is
 * the point of scanning the storage rather than the reads: the decision must
 * not depend on which rows a given length happens to visit.
 */
static void test_a_dead_cell_anywhere_is_found(void) {
    /* place: 0 the top table, 1..ORDER the lower level place-1, ORDER+1 the
     * uniform row, ORDER+2 a dense table. */
    for (uint32_t place = 0; place <= ORDER + 2u; ++place) {
        for (uint32_t d = 0; d < BEAM_DIRS; ++d) {
            const bool dense = place == ORDER + 2u;
            if (place == ORDER + 1u && d == BEAM_BWD) continue;   /* one row */
            BeamModel *m = build(!dense);
            ASSERT_MSG(m != NULL, "model did not build");
            ASSERT_MSG(beam_live_edges_all_finite(m),
                       "the model had a dead edge before one was made");

            bool killed = true;
            if (dense) {
                m->lp[d][(size_t)beam_row(m, 2u, 7u) * m->n_residues + 3u]
                    = -INFINITY;
            } else if (place == 0u) {
                killed = kill_a_stored_cell(&m->sp_lp[d], m->n_residues);
            } else if (place <= ORDER) {
                killed = kill_a_stored_cell(&m->sp_lo[d][place - 1u],
                                            m->n_residues);
            } else {
                m->base_row[m->n_residues - 1u] = -INFINITY;
            }
            if (!killed) {
                printf("FAIL: place %u direction %u holds no row to kill\n",
                       place, d);
                fail_count++;
                beam_model_destroy(m);
                return;
            }
            beam_live_cache_drop(m);

            if (beam_live_edges_all_finite(m)) {
                printf("FAIL: a dead cell at place %u direction %u was not "
                       "found\n", place, d);
                fail_count++;
                beam_model_destroy(m);
                return;
            }
            ASSERT_FRONTIERS(m, "with a dead cell");
            beam_model_destroy(m);
        }
    }
    PASS();
}

/**
 * A finite least cell is not enough: the weights have to keep it finite.
 *
 * An edge is dead when its WEIGHT is -inf, and a weight is a cell times the
 * direction's expert weight. Nothing bounds those from above, so a finite
 * cell can still overflow, in the forward term alone or only once the
 * backward term is added to it. And the argument that the least cell speaks
 * for all of them needs weights that are not negative: with a negative one
 * it is the LARGEST cell that goes to -inf. The config rejects a negative
 * weight, so that one is set by hand.
 */
static void test_a_weight_that_overflows_is_not_trusted(void) {
    static const struct { double wf, wb; double big_cell; const char *what; }
    cases[] = {
        { 1e308, 1.0,   0.0,   "a forward weight that overflows"          },
        { 1e307, 1e307, 0.0,   "two weights that overflow only together"  },
        { 1.0,   1e308, 0.0,   "a backward weight that overflows"         },
        { -1e10, 1.0,   1e300, "a negative weight and a large cell"       },
        { NAN,   1.0,   0.0,   "a weight that is not a number"            },
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c) {
        BeamModel *m = build(false);
        ASSERT_MSG(m != NULL, "model did not build");
        ASSERT_MSG(beam_live_edges_all_finite(m), "dead edge before the change");
        m->cfg.weight_forward  = cases[c].wf;
        m->cfg.weight_backward = cases[c].wb;
        if (cases[c].big_cell != 0.0)
            m->lp[BEAM_FWD][(size_t)beam_row(m, 2u, 7u) * m->n_residues + 3u]
                = cases[c].big_cell;
        beam_live_cache_drop(m);

        if (beam_live_edges_all_finite(m)) {
            printf("FAIL: %s was trusted\n", cases[c].what);
            fail_count++;
            beam_model_destroy(m);
            return;
        }
        ASSERT_FRONTIERS(m, cases[c].what);
        beam_model_destroy(m);
    }
    PASS();
}

/**
 * What was decided about the tables does not outlive them.
 *
 * The least cell is the cache's, so it is forgotten by whatever drops the
 * cache, and everything that changes a table drops the cache first. Shown
 * three ways: the drop itself, the public `beam_model_drop_caches`, and a
 * model that is given more sequences and finalized again -- after which a
 * cell is killed, so that a verdict carried over from before would be wrong
 * and the frontier built on it would not pass.
 */
static void test_the_least_cell_goes_with_the_cache(void) {
    BeamModel *m = build(false);
    ASSERT_MSG(m != NULL, "model did not build");
    double least = 0.0;

    LiveHandle h;
    ASSERT_MSG(beam_live_acquire(m, 5u, &h) == BEAM_OK, "acquire");
    beam_live_release(&h);
    ASSERT_MSG(beam_live_cache_least_cell(m, &least),
               "building a frontier did not leave the least cell behind");

    beam_live_cache_drop(m);
    ASSERT_MSG(!beam_live_cache_least_cell(m, &least),
               "the least cell survived the cache it was kept in");

    ASSERT_MSG(beam_live_edges_all_finite(m), "dead edge on a built model");
    beam_model_drop_caches(m);
    ASSERT_MSG(!beam_live_cache_least_cell(m, &least),
               "the least cell survived drop_caches");

    ASSERT_MSG(beam_live_edges_all_finite(m), "dead edge on a built model");
    static const char *MORE[2] = { "CASSPGW", "CAWSVK" };
    ASSERT_MSG(beam_model_observe(m, MORE, NULL, 2) == BEAM_OK
               && beam_model_finalize(m) == BEAM_OK, "second finalize");
    ASSERT_MSG(!beam_live_cache_least_cell(m, &least),
               "the least cell survived a change to the tables");

    m->lp[BEAM_BWD][(size_t)beam_row(m, 1u, 5u) * m->n_residues + 2u] = -INFINITY;
    ASSERT_MSG(!beam_live_edges_all_finite(m),
               "a dead cell in the new tables was not found");
    ASSERT_FRONTIERS(m, "after a second finalize");
    beam_model_destroy(m);
    PASS();
}

/**
 * A frontier built on a wrong least cell does not get away with it.
 *
 * The cache is told, by hand, that a model with dead cells has none. An
 * unchecked build then lists edges that are not there, and the self-check
 * must say which claim that breaks. A checked build must refuse to go on
 * from the first layer whose weights contradict what it was told -- in a
 * child process, because refusing is aborting. The child is used only for
 * that: it stops before the frontier's first parallel region, which a forked
 * process would not come back from.
 */
static void test_a_wrong_least_cell_is_caught(void) {
    BeamModel *m = build(false);
    ASSERT_MSG(m != NULL, "model did not build");
    const uint32_t R = m->n_residues;
    for (uint32_t ctx = 0; ctx < m->n_ctx; ctx += 2u) {
        double *row = m->lp[BEAM_FWD] + (size_t)beam_row(m, 4u, ctx) * R;
        for (uint32_t x = 0; x < R; ++x) row[x] = -INFINITY;
    }
    beam_live_cache_drop(m);
    beam_live_cache_least_cell_publish(m, -1.0);
    ASSERT_MSG(beam_live_edges_all_finite(m),
               "the least cell the cache was told was not the one used");

    if (!BEAM_CHECKED) {
        const BeamLiveCheck rc = beam_live_selfcheck(m, 7u);
        beam_model_destroy(m);
        ASSERT_MSG(rc == BEAM_LIVE_SELFCHECK_BITS,
                   "the self-check did not say the edge bits were wrong");
        PASS();
        return;
    }
#if !HAVE_FORK
    beam_model_destroy(m);
    BEAM_SKIP("needs fork");
#else
    int fd[2];
    ASSERT_MSG(pipe(fd) == 0, "pipe");
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    ASSERT_MSG(pid >= 0, "fork");
    if (pid == 0) {
        close(fd[0]);
        dup2(fd[1], STDERR_FILENO);
        (void)beam_invariant_handler_set(NULL);
        LiveHandle h;
        (void)beam_live_acquire(m, 7u, &h);
        _exit(0);
    }
    close(fd[1]);
    char said[1024];
    size_t got = 0;
    for (;;) {
        const ssize_t n = read(fd[0], said + got, sizeof said - 1u - got);
        if (n <= 0) break;
        got += (size_t)n;
        if (got >= sizeof said - 1u) break;
    }
    said[got] = '\0';
    close(fd[0]);
    int status = 0;
    ASSERT_MSG(waitpid(pid, &status, 0) == pid, "waitpid");
    beam_model_destroy(m);

    ASSERT_MSG(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
               "a checked build went on from a wrong least cell");
    ASSERT_MSG(strstr(said, "least cell") != NULL
               && strstr(said, "liveness.c") != NULL,
               "the report does not say what was wrong, or where");
    PASS();
#endif
}

/**
 * Readers that ask together are all told the same thing.
 *
 * The first frontiers of a model are built by a team, one length each, and
 * every one of them asks before anything is known. Each scans, each offers
 * what it found, and the cache keeps one. Run under ThreadSanitizer with the
 * rest of the suite, which is what would see a publish that was not locked.
 */
static void test_readers_arriving_together_agree(void) {
    BeamModel *m = build(true);
    ASSERT_MSG(m != NULL, "model did not build");
    beam_live_cache_drop(m);
    int yes = 0, asked = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 1) reduction(+:yes, asked) \
            num_threads(8)
#endif
    for (int k = 0; k < 64; ++k) {
        yes += beam_live_edges_all_finite(m) ? 1 : 0;
        asked += 1;
    }
    ASSERT_MSG(asked == 64 && yes == 64, "readers were told different things");
    double least = 0.0;
    ASSERT_MSG(beam_live_cache_least_cell(m, &least) && isfinite(least),
               "no least cell was kept");
    ASSERT_MSG(least == beam_rows_least_cell(m),
               "the least cell kept is not the tables'");
    beam_model_destroy(m);
    PASS();
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\na frontier's edges (%s build)\n",
           BEAM_CHECKED ? "checked" : "unchecked");
    RUN_TEST(test_a_built_model_has_no_dead_edge);
    RUN_TEST(test_a_dead_cell_anywhere_is_found);
    RUN_TEST(test_a_weight_that_overflows_is_not_trusted);
    RUN_TEST(test_the_least_cell_goes_with_the_cache);
    RUN_TEST(test_a_wrong_least_cell_is_caught);
    RUN_TEST(test_readers_arriving_together_agree);

    return beam_test_finish();
}
