/**
 * @file test_check.c
 * @brief A broken invariant is reported in a checked build and costs nothing
 *        in any other.
 *
 * `BEAM_INVARIANT` (src/native/internal/beam/check.h) is how the library
 * states something about itself that must hold. This file is built both
 * ways -- `make test` unchecked, `make checked` checked -- and every test
 * has a verdict in both, because the two halves of the contract are equally
 * easy to lose:
 *
 *   - checked, a false condition must be REPORTED, with the place and the
 *     statement, from a header's inline function and from inside the
 *     library alike, and must abort when nobody is listening;
 *   - unchecked, the same call must do nothing at all: not report, and not
 *     evaluate the condition, which is what lets a check be expensive.
 *
 * The invariants broken here are real ones, broken on purpose from outside:
 * a row addressed past the table, a reader's view handed to something that
 * changes the model, a home entry naming a level the model does not have.
 */
#include <setjmp.h>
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

#define N_AA 7
static const char *AA[N_AA] = {
    "CASSF", "CASSY", "CAGSF", "CGSSF", "CASSL", "CTSSF", "CASSQ",
};

static BeamModel *build(void) {
    BeamModelConfig cfg;
    beam_model_config_default(&cfg);
    cfg.order = 2;
    cfg.max_length = 8;
    cfg.sparse = true;
    BeamModel *m = beam_model_new(&cfg);
    if (!m) return NULL;
    if (beam_model_observe(m, AA, NULL, N_AA) != BEAM_OK
        || beam_model_finalize(m) != BEAM_OK) {
        beam_model_destroy(m);
        return NULL;
    }
    return m;
}

/* ── A handler that records the report and leaves ────────────── */

static jmp_buf g_out;
static int g_reports;
static char g_what[256], g_condition[256], g_file[256], g_func[128];
static int g_line;

static void record_and_leave(const char *file, int line, const char *func,
                             const char *condition, const char *what) {
    /* There is no leaving a parallel region by longjmp. Returning hands the
     * report back to the library, which prints it and aborts. */
#ifdef _OPENMP
    if (omp_in_parallel()) return;
#endif
    g_reports++;
    g_line = line;
    snprintf(g_file, sizeof g_file, "%s", file);
    snprintf(g_func, sizeof g_func, "%s", func);
    snprintf(g_condition, sizeof g_condition, "%s", condition);
    snprintf(g_what, sizeof g_what, "%s", what);
    longjmp(g_out, 1);
}

static void listen(void) {
    g_reports = 0;
    g_line = 0;
    g_what[0] = g_condition[0] = g_file[0] = g_func[0] = '\0';
    (void)beam_invariant_handler_set(record_and_leave);
}

/**
 * The test and the library were compiled the same way.
 *
 * Every other test here reasons from `BEAM_CHECKED` as this file sees it. A
 * checked test against an unchecked library, or the reverse, would have half
 * the invariants in and half out, and would pass or fail for no reason that
 * shows.
 */
static void test_the_library_and_the_test_agree_on_the_build(void) {
    ASSERT_MSG(beam_checked_build() == (BEAM_CHECKED != 0),
               "the library and this test were compiled with different "
               "BEAM_CHECKED");
    PASS();
}

/**
 * An invariant that holds is silent, and is evaluated only when checked.
 *
 * The side effect is the probe: nothing should ever be written this way,
 * which is exactly why an unchecked build is free not to run it.
 */
static void test_a_condition_is_evaluated_only_when_checked(void) {
    listen();
    volatile int evaluated = 0;
    if (setjmp(g_out) == 0)
        BEAM_INVARIANT(++evaluated > 0, "a condition with a side effect");
    (void)beam_invariant_handler_set(NULL);
    ASSERT_MSG(g_reports == 0, "an invariant that holds was reported");
    ASSERT_MSG(evaluated == (BEAM_CHECKED ? 1 : 0),
               BEAM_CHECKED ? "a checked build did not evaluate the condition"
                            : "an unchecked build evaluated the condition");
    PASS();
}

/**
 * A row addressed past its table: reported from a header's inline function.
 *
 * `beam_row` is compiled into whatever includes it, so this is the check on
 * the half of the invariants that live in headers. Unchecked, the same call
 * returns the product it always returned and nothing is said.
 */
static void test_a_row_past_the_table_is_reported(void) {
    BeamModel *m = build();
    ASSERT_MSG(m != NULL, "model did not build");
    listen();
    volatile uint32_t row = 0u;
    volatile bool returned = false;
    if (setjmp(g_out) == 0) {
        row = beam_row(m, m->max_len, 0u);        /* one depth too many */
        returned = true;
    }
    (void)beam_invariant_handler_set(NULL);
    const uint32_t want = m->max_len * m->n_ctx;
    beam_model_destroy(m);

    if (BEAM_CHECKED) {
        ASSERT_MSG(g_reports == 1 && !returned, "the address was not reported");
        ASSERT_MSG(strstr(g_what, "max_length") != NULL,
                   "the report does not say what was violated");
        ASSERT_MSG(strstr(g_condition, "depth < m->max_len") != NULL,
                   "the report does not carry the condition as written");
        ASSERT_MSG(strcmp(g_func, "beam_row") == 0 && g_line > 0
                   && strstr(g_file, "indexing.h") != NULL,
                   "the report does not say where");
    } else {
        ASSERT_MSG(g_reports == 0 && returned && row == want,
                   "an unchecked build did something about it");
    }
    PASS();
}

/**
 * A reader's view handed to a mutator: reported from inside the library.
 *
 * The view borrows the homes the model's cache holds. Dropping the cache
 * through it would free them and leave the model pointing at the freed
 * cache. Nothing in the library does this; the check is what would say so
 * if something came to. Unchecked, the test must not make the call at all,
 * because there it really would free them.
 */
static void test_a_view_handed_to_a_mutator_is_reported(void) {
    BeamModel *m = build();
    ASSERT_MSG(m != NULL, "model did not build");
    static BeamModel view;
    const BeamModel *r = beam_rows_view(m, &view);
    ASSERT_MSG(r == &view && view.row_home_borrowed, "no view was made");

    listen();
    volatile bool returned = false;
    if (BEAM_CHECKED && setjmp(g_out) == 0) {
        beam_live_cache_drop(&view);
        returned = true;
    }
    (void)beam_invariant_handler_set(NULL);
    const bool still_held = beam_live_cache_holds_homes(m);
    beam_model_destroy(m);

    ASSERT_MSG(still_held, "the model's cache lost its homes");
    if (BEAM_CHECKED) {
        ASSERT_MSG(g_reports == 1 && !returned, "the drop was not reported");
        ASSERT_MSG(strstr(g_what, "view") != NULL
                   && strcmp(g_func, "beam_live_cache_drop") == 0,
                   "the report does not name the view or the function");
    } else {
        ASSERT_MSG(g_reports == 0, "an unchecked build reported something");
    }
    PASS();
}

/**
 * A home entry naming a level the model does not have.
 *
 * Level `order + 1` is neither a level of the hierarchy nor the uniform
 * row. Unchecked, the lookup would index past the model's tables, so the
 * call is made only where the check stops it.
 */
static void test_a_home_of_no_level_is_reported(void) {
    BeamModel *m = build();
    ASSERT_MSG(m != NULL, "model did not build");
    const uint32_t bad = (m->order + 1u) << BEAM_HOME_LEVEL_SHIFT;
    ASSERT_MSG(m->order + 1u < BEAM_HOME_UNIFORM, "the level is the uniform one");

    listen();
    volatile bool returned = false;
    if (BEAM_CHECKED && setjmp(g_out) == 0) {
        (void)beam_lp_row_at_home(m, BEAM_FWD, bad);
        returned = true;
    }
    (void)beam_invariant_handler_set(NULL);
    beam_model_destroy(m);

    if (BEAM_CHECKED)
        ASSERT_MSG(g_reports == 1 && !returned
                   && strstr(g_what, "level") != NULL,
                   "the home was not reported");
    else
        ASSERT_MSG(g_reports == 0, "an unchecked build reported something");
    PASS();
}

/**
 * Everything the library checks while it works holds.
 *
 * A build, the whole-model analytics and a second finalize pass through
 * every invariant there is -- row addresses, homes, the frontier's order,
 * the grouping a sweep keeps -- and none may be reported. In an unchecked
 * build this is only a smoke test; the checked run of the whole suite is
 * the real statement, and this one is here so that the claim is made by
 * name in one place.
 */
static void test_ordinary_work_breaks_no_invariant(void) {
    listen();
    volatile bool finished = false;
    if (setjmp(g_out) == 0) {
        BeamModel *m = build();
        if (m) {
            double h = 0.0, d2 = 0.0, lo = 0.0, hi = 0.0;
            (void)beam_model_entropy(m, &h);
            (void)beam_model_hill_number(m, 2.0, &d2);
            (void)beam_model_surprisal_range(m, &lo, &hi);
            (void)beam_model_path_count_total(m);
            (void)beam_model_observe(m, AA, NULL, 3u);
            (void)beam_model_finalize(m);
            (void)beam_model_entropy(m, &h);
            beam_model_destroy(m);
            finished = true;
        }
    }
    (void)beam_invariant_handler_set(NULL);
    if (g_reports != 0) {
        printf("FAIL: %s:%d in %s: %s [%s]\n", g_file, g_line, g_func, g_what,
               g_condition);
        fail_count++;
        return;
    }
    ASSERT_MSG(finished, "the work did not run to the end");
    PASS();
}

/**
 * With nobody listening, a broken invariant says so on stderr and aborts.
 *
 * In a child process, because that is what aborting means. The report is
 * read back through a pipe: the statement, the condition and the place must
 * all be in it, since it is all anyone will have. Unchecked, the child must
 * get through the same call and exit normally.
 */
static void test_unheard_a_broken_invariant_aborts(void) {
#if !HAVE_FORK
    BEAM_SKIP("needs fork");
#else
    BeamModel *m = build();
    ASSERT_MSG(m != NULL, "model did not build");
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
        volatile uint32_t row = beam_row(m, m->max_len, 0u);
        (void)row;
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

    if (BEAM_CHECKED) {
        ASSERT_MSG(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
                   "a broken invariant did not abort");
        ASSERT_MSG(strstr(said, "max_length") != NULL
                   && strstr(said, "depth < m->max_len") != NULL
                   && strstr(said, "indexing.h") != NULL
                   && strstr(said, "beam_row") != NULL,
                   "the report on stderr is missing the statement, the "
                   "condition or the place");
    } else {
        ASSERT_MSG(WIFEXITED(status) && WEXITSTATUS(status) == 0 && got == 0u,
                   "an unchecked build did something about it");
    }
    PASS();
#endif
}

int main(int argc, char **argv) {
    beam_test_init(argc, argv);
    printf("\ninvariants (%s build)\n", BEAM_CHECKED ? "checked" : "unchecked");
    RUN_TEST(test_the_library_and_the_test_agree_on_the_build);
    RUN_TEST(test_a_condition_is_evaluated_only_when_checked);
    RUN_TEST(test_a_row_past_the_table_is_reported);
    RUN_TEST(test_a_view_handed_to_a_mutator_is_reported);
    RUN_TEST(test_a_home_of_no_level_is_reported);
    RUN_TEST(test_ordinary_work_breaks_no_invariant);
    RUN_TEST(test_unheard_a_broken_invariant_aborts);

    return beam_test_finish();
}
