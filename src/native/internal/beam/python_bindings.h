/**
 * @file python_bindings.h
 * @brief Declarations shared between the binding translation units.
 *
 * The bindings are split by domain, but there is exactly one module
 * initialiser and one method table, both in module.c. Everything module.c
 * names is declared here.
 *
 * Signatures in this file were extracted from the definitions rather than
 * retyped. A binding whose declaration disagrees with its definition compiles
 * on many platforms and then corrupts the stack at call time.
 */
#ifndef BEAM_INTERNAL_PYTHON_BINDINGS_H
#define BEAM_INTERNAL_PYTHON_BINDINGS_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "beam/model.h"
#include "beam/publicness.h"

extern const char *BEAM_CAPSULE_NAME;

void capsule_destructor(PyObject *capsule);
double *edge_borrow_abundances(PyObject *abund, Py_ssize_t n, bool *out_ok);
/*
 * `const char **`, matching the definition's own local and all four callers.
 * The declaration said `char * *` -- note the spacing, which suggests a
 * mechanical rewrite dropped a `const`. Not undefined behaviour: the buffer
 * has no declared type and is only ever accessed through `const char **`
 * lvalues. But it is a constraint violation, and GCC 14 and Clang 16 promote
 * -Wincompatible-pointer-types to an error by default, so this would stop
 * compiling on a newer toolchain. It is also where all five of the
 * pointer-type warnings came from.
 */
const char **edge_borrow_strings(PyObject *seq, Py_ssize_t *out_n);
PyObject *edge_doubles_to_bytes(const double *v, size_t n);
BeamModel *edge_from_capsule(PyObject *capsule);
PyObject *edge_moment_list(const BeamModel *m, double q, unsigned int order, int cumulants);
int edge_parse_config(PyObject *args, BeamModelConfig *cfg, PyObject **seqs, PyObject **abund, PyObject **lengths);
/* Apply a parsed `lengths` (None, "observed" or a sequence) to a model
 * that has just been made. 0 with a Python error set on failure. */
int edge_apply_lengths(BeamModel *m, PyObject *lengths, bool alpha_length_given);
Py_ssize_t f64_buffer_count(const Py_buffer *view);
int get_f64_buffer(PyObject *obj, Py_buffer *view, int writable, const char *what);
int get_f64_buffers(PyObject **objs, Py_buffer *views, const int *writable, const char **names, int n);
int get_u32_buffer(PyObject *obj, Py_buffer *view, const char *what);
PyObject *py_accumulator_max(PyObject *self, PyObject *arg);
PyObject *py_fit(PyObject *self, PyObject *arg);
PyObject *py_set_fit(PyObject *self, PyObject *args);
PyObject *py_accumulator_max_held(PyObject *self, PyObject *arg);
PyObject *py_accumulator_max_supply(PyObject *self, PyObject *args);
PyObject *py_accumulator_max_forget(PyObject *self, PyObject *arg);
PyObject *py_add(PyObject *self, PyObject *args);
PyObject *py_build(PyObject *self, PyObject *args);
PyObject *py_build_fit(PyObject *self, PyObject *args);
PyObject *py_compact(PyObject *self, PyObject *arg);
PyObject *py_temper(PyObject *self, PyObject *args);
PyObject *py_config(PyObject *self, PyObject *arg);
PyObject *py_effective_threads(PyObject *self, PyObject *arg);
PyObject *py_parallel_plan(PyObject *self, PyObject *arg);
PyObject *py_available_cores(PyObject *self, PyObject *arg);
PyObject *py_entropy(PyObject *self, PyObject *arg);
PyObject *py_expected_counts(PyObject *self, PyObject *args);
PyObject *py_explain(PyObject *self, PyObject *args);
PyObject *py_finalize(PyObject *self, PyObject *arg);
PyObject *py_hill_number(PyObject *self, PyObject *args);
PyObject *py_is_finalized(PyObject *self, PyObject *arg);
PyObject *py_length_derivatives(PyObject *self, PyObject *args);
PyObject *py_length_marginals(PyObject *self, PyObject *arg);
PyObject *py_load(PyObject *self, PyObject *arg);
PyObject *py_log_length_prior(PyObject *self, PyObject *arg);
PyObject *py_log_mellin(PyObject *self, PyObject *args);
PyObject *py_log_mellin_many(PyObject *self, PyObject *args);
PyObject *py_log_gamma_ratio(PyObject *self, PyObject *args);
PyObject *py_beta_contour_sums(PyObject *self, PyObject *args);
PyObject *py_beta_contour_tail(PyObject *self, PyObject *args);
PyObject *py_log_gamma_ratio_shift(PyObject *self, PyObject *args);
PyObject *py_cohort_private_sums(PyObject *self, PyObject *args);
PyObject *py_ztp_bin_reduce(PyObject *self, PyObject *args);
PyObject *py_ztp_bin_expect(PyObject *self, PyObject *args);
PyObject *py_ztp_count_spectrum(PyObject *self, PyObject *args);
PyObject *py_log_mellin_complex(PyObject *self, PyObject *args);
PyObject *py_log_mellin_line(PyObject *self, PyObject *args);
PyObject *py_log_partition(PyObject *self, PyObject *arg);
PyObject *py_log_partition_by_layer(PyObject *self, PyObject *args);
PyObject *py_log_pseq(PyObject *self, PyObject *args);
PyObject *py_log_pseq_batch(PyObject *self, PyObject *args);
PyObject *py_log_pseq_matrix(PyObject *self, PyObject *args);
PyObject *py_log_pseq_substitutions(PyObject *self, PyObject *args);
PyObject *py_log_pseq_packed(PyObject *self, PyObject *args);
PyObject *py_memory_budget(PyObject *self, PyObject *arg);
PyObject *py_mixture_check_shape(PyObject *self, PyObject *arg);
PyObject *py_mixture_inner_product(PyObject *self, PyObject *args);
PyObject *py_mixture_power_product(PyObject *self, PyObject *args);
PyObject *py_mixture_power_position(PyObject *self, PyObject *args);
PyObject *py_mixture_gram(PyObject *self, PyObject *args);
PyObject *py_mixture_power_gram(PyObject *self, PyObject *args);
PyObject *py_mixture_power_pairs(PyObject *self, PyObject *args);
PyObject *py_mixture_support_union(PyObject *self, PyObject *args);
PyObject *py_memory_bytes(PyObject *self, PyObject *arg);
PyObject *py_live_cache_bytes(PyObject *self, PyObject *arg);
PyObject *py_drop_caches(PyObject *self, PyObject *arg);
PyObject *py_n_cells(PyObject *self, PyObject *arg);
PyObject *py_provenance(PyObject *self, PyObject *arg);
PyObject *py_file_provenance_span(PyObject *self, PyObject *args);
PyObject *py_depth_occupancy(PyObject *self, PyObject *arg);
PyObject *py_n_nonzero_cells(PyObject *self, PyObject *arg);
PyObject *py_n_observed(PyObject *self, PyObject *arg);
PyObject *py_n_skipped(PyObject *self, PyObject *arg);
PyObject *py_n_states(PyObject *self, PyObject *arg);
PyObject *py_alphabet_info(PyObject *self, PyObject *arg);
PyObject *py_alphabets(PyObject *self, PyObject *arg);
PyObject *py_new(PyObject *self, PyObject *args);
PyObject *py_observe(PyObject *self, PyObject *args);
PyObject *py_path_count(PyObject *self, PyObject *args);
PyObject *py_path_count_total(PyObject *self, PyObject *arg);
PyObject *py_positional_marginals(PyObject *self, PyObject *args);
PyObject *py_transition_rows(PyObject *self, PyObject *args);
PyObject *py_positional_banded(PyObject *self, PyObject *args);

/* insights_bindings.c */
PyObject *py_insights_logos(PyObject *self, PyObject *args);
PyObject *py_insights_logo_cost(PyObject *self, PyObject *args);
PyObject *py_posterior(PyObject *self, PyObject *args);
PyObject *py_set_prior(PyObject *self, PyObject *args);
PyObject *py_publicness_accumulate(PyObject *self, PyObject *args);
PyObject *py_publicness_accumulate_grouped(PyObject *self, PyObject *args);
PyObject *py_publicness_moments(PyObject *self, PyObject *args);
PyObject *py_publicness_pgf(PyObject *self, PyObject *args);
PyObject *py_sample(PyObject *self, PyObject *args);
PyObject *py_save(PyObject *self, PyObject *args);
PyObject *py_set_memory_budget(PyObject *self, PyObject *arg);
PyObject *py_set_threads(PyObject *self, PyObject *arg);
PyObject *py_spectra_by_length(PyObject *self, PyObject *args);
PyObject *py_spectrum(PyObject *self, PyObject *args);
PyObject *py_spectrum_pair(PyObject *self, PyObject *args);
PyObject *py_log_evidence(PyObject *self, PyObject *args);
PyObject *py_explain_batch(PyObject *self, PyObject *args);
PyObject *py_coarsen(PyObject *self, PyObject *args);
PyObject *py_cross_spectrum(PyObject *self, PyObject *args);
PyObject *py_cross_lower_tail(PyObject *self, PyObject *args);
PyObject *py_subtract(PyObject *self, PyObject *args);
PyObject *py_surprisal_by_depth(PyObject *self, PyObject *args);
PyObject *py_surprisal_cumulants(PyObject *self, PyObject *args);
PyObject *py_surprisal_moments(PyObject *self, PyObject *args);
PyObject *py_surprisal_range(PyObject *self, PyObject *arg);
PyObject *py_surprisal_tilt(PyObject *self, PyObject *args);
PyObject *py_threads(PyObject *self, PyObject *arg);
PyObject *py_top_k(PyObject *self, PyObject *args);
PyObject *py_topology(PyObject *self, PyObject *args);
PyObject *py_total_weight(PyObject *self, PyObject *arg);
PyObject *py_query_cost(PyObject *self, PyObject *args);
PyObject *py_query_entropy(PyObject *self, PyObject *args);
PyObject *py_query_expect(PyObject *self, PyObject *args);
PyObject *py_query_information_matrix(PyObject *self, PyObject *args);
PyObject *py_query_marginals(PyObject *self, PyObject *args);
PyObject *py_query_neighbours(PyObject *self, PyObject *args);
PyObject *py_query_pair_joint(PyObject *self, PyObject *args);
PyObject *py_query_position_entropy(PyObject *self, PyObject *args);
PyObject *py_query_probability(PyObject *self, PyObject *args);
void release_f64_buffers(Py_buffer *views, int n);
PyObject *set_beam_error(BeamError err);
PyObject *py_fingerprint_search(PyObject *self, PyObject *args);
PyObject *py_local_distance(PyObject *self, PyObject *args);


#include "beam/plan.h"

/* ── One analytics call, with a thread plan in force ─────────── */

/*
 * Wraps the GIL-release region that every analytics binding already has, and
 * resolves the thread plan for exactly that region.
 *
 * This is the seam because it is the only exception-safe one. The C entry
 * points have six to nine returns each, so bracketing them would mean a leave
 * on every path and a leak on the one that was missed -- and a leaked plan
 * silently applies one call's thread count to the next, unrelated call. The
 * block between these two macros calls no Python API, so it cannot raise, and
 * contains no return or goto, which is asserted by the gate rather than
 * assumed. There is no path out of it but falling through to the leave.
 *
 * It is also the right place for the read: the GIL is already released, so the
 * one /proc read per call does not hold it.
 *
 * C API callers are not covered and keep today's behaviour, which is a safe
 * default rather than an oversight. They opt in by calling
 * `beam_plan_enter_default` and `beam_plan_leave` around their own work.
 */
#define BEAM_PY_PLANNED_BEGIN                                               \
    Py_BEGIN_ALLOW_THREADS                                                  \
    const int beam_plan_token_ = beam_plan_enter_default();

#define BEAM_PY_PLANNED_END                                                 \
    beam_plan_leave(beam_plan_token_);                                      \
    Py_END_ALLOW_THREADS

#endif /* BEAM_INTERNAL_PYTHON_BINDINGS_H */
