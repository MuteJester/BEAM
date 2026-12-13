/**
 * @file model_bindings.c
 * @brief Lifecycle, training, persistence, algebra, introspection and runtime.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>

#include "beam/common.h"
#include "beam/model.h"
#include "beam/alphabet.h"
#include "beam/publicness.h"

/* Capsule tag. Carried over verbatim so a model pickled or passed between the
 * two packages during the transition is still recognised; it is renamed with
 * everything else in the rename step. */
#include "beam/plan.h"
#include "beam/avail.h"
#include "beam/python_bindings.h"
#include "beam/model_build.h"
#include "guards.h"

PyObject *py_new(PyObject *self, PyObject *args) {
    (void)self;
    BeamModelConfig cfg;
    PyObject *lengths = Py_None;
    if (!edge_parse_config(args, &cfg, NULL, NULL, &lengths)) return NULL;
    BeamModel *m = beam_model_new(&cfg);
    /* set_beam_error carries the message AND the right exception type: a
     * model too large for the budget is a MemoryError, not a ValueError, and
     * a caller retrying at a smaller order needs to be able to tell those
     * apart. Hard-coding ValueError here made every refusal look like a bad
     * argument and every refusal message unreachable. */
    if (!m) return set_beam_error(beam_last_error());
    if (!edge_apply_lengths(m, lengths, !cfg.alpha_length_auto)) {
        beam_model_destroy(m);
        return NULL;
    }
    return PyCapsule_New(m, BEAM_CAPSULE_NAME, capsule_destructor);
}
PyObject *py_observe(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *seqs, *abund;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &seqs, &abund)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;

    Py_ssize_t n = 0;
    const char **v = edge_borrow_strings(seqs, &n);
    if (!v) return NULL;
    bool ok = true;
    double *w = edge_borrow_abundances(abund, n, &ok);
    if (!ok) { PyMem_Free(v); return NULL; }

    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_observe(m, v, w, (uint32_t)n);
    BEAM_PY_PLANNED_END
    PyMem_Free(v); PyMem_Free(w);
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_drop_caches(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    beam_model_drop_caches(m);
    Py_RETURN_NONE;
}
PyObject *py_finalize(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_finalize(m);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_is_finalized(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    return PyBool_FromLong(beam_model_is_finalized(m) ? 1 : 0);
}
/*
 * A model built and finalized in one call. `fit` is how it searches for its
 * strengths (`BeamFit`) and is set before the first fit, which is the reason
 * it is an argument here: a model built standard and switched afterwards has
 * already been fitted once by the standard search.
 */
static PyObject *build_fitted(PyObject *args, BeamFit fit) {
    PyObject *seqs, *abund, *lengths = Py_None;
    BeamModelConfig cfg;
    if (!edge_parse_config(args, &cfg, &seqs, &abund, &lengths)) return NULL;

    Py_ssize_t n = 0;
    const char **v = edge_borrow_strings(seqs, &n);
    if (!v) return NULL;
    bool abund_ok = true;
    double *w = edge_borrow_abundances(abund, n, &abund_ok);
    if (!abund_ok) { PyMem_Free(v); return NULL; }

    BeamModel *m = beam_model_new(&cfg);
    if (!m) {
        PyMem_Free(v); PyMem_Free(w);
        return set_beam_error(beam_last_error());
    }

    if (!edge_apply_lengths(m, lengths, !cfg.alpha_length_auto)) {
        PyMem_Free(v); PyMem_Free(w);
        beam_model_destroy(m);
        return NULL;
    }

    BeamError err = beam_model_set_fit(m, fit);
    if (err != BEAM_OK) {
        PyMem_Free(v); PyMem_Free(w);
        beam_model_destroy(m);
        return set_beam_error(err);
    }
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_observe(m, v, w, (uint32_t)n);
    if (err == BEAM_OK) err = beam_model_finalize(m);
    BEAM_PY_PLANNED_END
    PyMem_Free(v); PyMem_Free(w);
    if (err != BEAM_OK) { beam_model_destroy(m); return set_beam_error(err); }
    return PyCapsule_New(m, BEAM_CAPSULE_NAME, capsule_destructor);
}
PyObject *py_build(PyObject *self, PyObject *args) {
    (void)self;
    return build_fitted(args, BEAM_FIT_STANDARD);
}
/* `build` with the search first: (fit, sequences, abundances, config...). */
PyObject *py_build_fit(PyObject *self, PyObject *args) {
    (void)self;
    const Py_ssize_t n = PyTuple_GET_SIZE(args);
    if (n < 1) {
        PyErr_SetString(PyExc_TypeError, "build_fit() takes the fit first");
        return NULL;
    }
    const long fit = PyLong_AsLong(PyTuple_GET_ITEM(args, 0));
    if (fit == -1 && PyErr_Occurred()) return NULL;
    PyObject *rest = PyTuple_GetSlice(args, 1, n);
    if (!rest) return NULL;
    PyObject *out = build_fitted(rest, (BeamFit)fit);
    Py_DECREF(rest);
    return out;
}
PyObject *py_load(PyObject *self, PyObject *arg) {
    (void)self;
    const char *path = PyUnicode_AsUTF8(arg);
    if (!path) return NULL;
    BeamModel *m;
    BEAM_PY_PLANNED_BEGIN
    m = beam_model_load(path);
    BEAM_PY_PLANNED_END
    if (!m) {
        if (beam_last_error() != BEAM_OK) {
            /*
             * `beam_model_load` now names its own failure, and so do
             * `beam_model_new` and `beam_model_finalize` when the file is
             * fine but the model cannot be built -- a memory-budget refusal
             * being the case that matters. This branch used to overwrite all
             * of them with one sentence about corruption, which told the
             * reader to rebuild a file that was never damaged.
             */
            return set_beam_error(beam_last_error());
        } else {
            PyErr_Format(PyExc_OSError,
                "could not load a BEAM model from %s (not a model file, "
                "truncated, or corrupt)", path);
        }
        return NULL;
    }
    return PyCapsule_New(m, BEAM_CAPSULE_NAME, capsule_destructor);
}
PyObject *py_save(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; const char *path;
    if (!PyArg_ParseTuple(args, "Os", &cap, &path)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_save(m, path);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_config(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    const BeamModelConfig *c = beam_model_config(m);
    /* The order the model has as a model: 0 for one whose top level is
     * pinned, which has one strength and not two. */
    const uint32_t order = beam_model_effective_order(m);
    PyObject *alpha = PyTuple_New((Py_ssize_t)order + 1);
    if (!alpha) return NULL;
    for (uint32_t k = 0; k <= order; ++k) {
        PyObject *v = PyFloat_FromDouble(c->alpha[k]);
        if (!v) { Py_DECREF(alpha); return NULL; }
        PyTuple_SET_ITEM(alpha, (Py_ssize_t)k, v);
    }
    /* `lengths`: None, "observed", or the listed lengths ascending. An
     * observed model's prior is the empirical one, which has no strength:
     * it reports zero, given, whatever the unused config field holds. */
    const BeamLengths mode = beam_model_lengths_mode(m);
    const bool observed = mode == BEAM_LENGTHS_OBSERVED;
    PyObject *lengths;
    if (observed) {
        lengths = PyUnicode_FromString("observed");
    } else if (mode == BEAM_LENGTHS_LISTED) {
        PyObject *list = PyList_New(0);
        for (uint32_t L = 1; list && L <= c->max_length; ++L) {
            if (!beam_model_lists_length(m, L)) continue;
            PyObject *v = PyLong_FromLong((long)L);
            if (!v || PyList_Append(list, v) < 0) { Py_XDECREF(v); Py_CLEAR(list); break; }
            Py_DECREF(v);
        }
        lengths = list ? PyList_AsTuple(list) : NULL;
        Py_XDECREF(list);
    } else {
        lengths = Py_NewRef(Py_None);
    }
    if (!lengths) { Py_DECREF(alpha); return NULL; }
    PyObject *out = Py_BuildValue(
        "{s:s,s:i,s:i,s:(dd),s:O,s:d,s:O,s:O,s:O,s:O}",
        "alphabet", beam_alphabet_info(c->alphabet)->name,
        "order", (int)order,
        "max_length", (int)c->max_length,
        "weights", c->weight_forward, c->weight_backward,
        "alpha", alpha,
        "alpha_length", observed ? 0.0 : c->alpha_length,
        "alpha_auto", c->alpha_auto ? Py_True : Py_False,
        "alpha_length_auto",
        (c->alpha_length_auto && !observed) ? Py_True : Py_False,
        "sparse", c->sparse ? Py_True : Py_False,
        "lengths", lengths);
    Py_DECREF(alpha);
    Py_DECREF(lengths);
    return out;
}
/*
 * The alphabet descriptor, verbatim.
 *
 * Python needs the per-alphabet defaults to resolve `order=None` and friends,
 * and config.c records a real bug from the last time the two layers each kept
 * their own copy of a default: they disagreed, silently, and both produced a
 * model. Serving them from the descriptor means there is one place to change
 * and nothing to keep in step.
 */
PyObject *py_alphabet_info(PyObject *self, PyObject *arg) {
    (void)self;
    const char *name = PyUnicode_AsUTF8(arg);
    if (!name) return NULL;
    const BeamAlphabetInfo *a = beam_alphabet_by_name(name);
    if (!a) {
        PyErr_Format(PyExc_ValueError, "unknown alphabet %R", arg);
        return NULL;
    }
    return Py_BuildValue(
        "{s:s,s:i,s:i,s:i,s:i,s:i,s:i,s:I,s:I,s:s#}",
        "name", a->name,
        "id", (int)a->id,
        "residues", (int)a->residues,
        "radix", (int)a->radix,
        "default_order", (int)a->default_order,
        "max_order", (int)a->max_order,
        /* The lowest order a caller may ask for: where the tables go down
         * to order 1, order 0 is available as its pinned form. */
        "min_order", (int)(a->min_order == 1u ? 0 : a->min_order),
        "default_max_length", (unsigned int)a->default_max_length,
        "max_max_length", (unsigned int)a->max_max_length,
        "symbols", a->idx_to_char, (Py_ssize_t)a->residues);
}

PyObject *py_alphabets(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    PyObject *t = PyTuple_New(BEAM_ALPHABET_COUNT);
    if (!t) return NULL;
    for (unsigned i = 0; i < BEAM_ALPHABET_COUNT; ++i) {
        PyObject *n = PyUnicode_FromString(
            beam_alphabet_info((BeamAlphabet)i)->name);
        if (!n) { Py_DECREF(t); return NULL; }
        PyTuple_SET_ITEM(t, (Py_ssize_t)i, n);
    }
    return t;
}

PyObject *py_compact(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    BeamError err = beam_model_compact(m);
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_temper(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; double t;
    if (!PyArg_ParseTuple(args, "Od", &cap, &t)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_temper(m, t);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_posterior(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *prior_cap; double kappa;
    if (!PyArg_ParseTuple(args, "OOd", &cap, &prior_cap, &kappa)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    BeamModel *p = edge_from_capsule(prior_cap);
    if (!m || !p) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_posterior(m, p, kappa);
    if (err == BEAM_OK) err = beam_model_finalize(m);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_set_prior(PyObject *self, PyObject *args) {
    (void)self;
    /* None for either strength hands it to the data. */
    PyObject *cap, *alpha_obj, *alpha_length_obj;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &alpha_obj, &alpha_length_obj))
        return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    double alpha_length = NAN;
    if (alpha_length_obj != Py_None) {
        alpha_length = PyFloat_AsDouble(alpha_length_obj);
        if (PyErr_Occurred()) return NULL;
    }
    double alpha[BEAM_MAX_ORDER + 1];
    Py_ssize_t n = 0;
    if (alpha_obj != Py_None) {
        PyObject *fast = PySequence_Fast(alpha_obj, "alpha must be a sequence");
        if (!fast) return NULL;
        n = PySequence_Fast_GET_SIZE(fast);
        if (n < 1 || n > (Py_ssize_t)(BEAM_MAX_ORDER + 1)) {
            Py_DECREF(fast);
            PyErr_Format(PyExc_ValueError, "alpha has %zd entries", n);
            return NULL;
        }
        for (Py_ssize_t k = 0; k < n; ++k) {
            alpha[k] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, k));
            if (PyErr_Occurred()) { Py_DECREF(fast); return NULL; }
        }
        Py_DECREF(fast);
    }
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_set_prior(m, alpha_obj == Py_None ? NULL : alpha,
                               (uint32_t)n, alpha_length);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_subtract(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *other_cap;
    /* The third argument, true unless given: finalize afterwards. False
     * leaves the counts changed and the model owing a finalize. */
    int finalize = 1;
    if (!PyArg_ParseTuple(args, "OO|p", &cap, &other_cap, &finalize)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    BeamModel *o = edge_from_capsule(other_cap);
    if (!m || !o) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_subtract(m, o);
    if (err == BEAM_OK && finalize) err = beam_model_finalize(m);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
/* (model, alpha: tuple of order + 1 floats or None, alpha_length: float or
 * None) -> (tuple of order + 1 floats, float). */
PyObject *py_log_evidence(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *alpha_obj, *len_obj;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &alpha_obj, &len_obj)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    /* One strength per level the model has; a pinned level has none, and
     * its slot is passed over by the C side. */
    const uint32_t n = beam_model_effective_order(m) + 1u;
    double alpha[BEAM_MAX_ORDER + 1] = {0}, levels[BEAM_MAX_ORDER + 1];
    double alpha_length = 0.0, length = 0.0;
    if (alpha_obj != Py_None) {
        if (!PyTuple_Check(alpha_obj) || (uint32_t)PyTuple_GET_SIZE(alpha_obj) != n) {
            PyErr_Format(PyExc_ValueError, "alpha must be a tuple of %u floats",
                         (unsigned)n);
            return NULL;
        }
        for (uint32_t k = 0; k < n; ++k) {
            alpha[k] = PyFloat_AsDouble(PyTuple_GET_ITEM(alpha_obj, k));
            if (alpha[k] == -1.0 && PyErr_Occurred()) return NULL;
        }
    }
    if (len_obj != Py_None) {
        alpha_length = PyFloat_AsDouble(len_obj);
        if (alpha_length == -1.0 && PyErr_Occurred()) return NULL;
    }
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_log_evidence(m, alpha_obj != Py_None ? alpha : NULL,
                                  len_obj != Py_None ? &alpha_length : NULL,
                                  levels, &length);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    PyObject *out = PyTuple_New(n);
    if (!out) return NULL;
    for (uint32_t k = 0; k < n; ++k) {
        PyObject *v = PyFloat_FromDouble(levels[k]);
        if (!v) { Py_DECREF(out); return NULL; }
        PyTuple_SET_ITEM(out, k, v);
    }
    return Py_BuildValue("(Nd)", out, length);
}

/* coarsen(capsule, order): a new, finalized model of a lower order. */
PyObject *py_coarsen(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; unsigned int order;
    if (!PyArg_ParseTuple(args, "OI", &cap, &order)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    BeamModel *lo = NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_coarsen(m, order, &lo);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    PyObject *out = PyCapsule_New(lo, BEAM_CAPSULE_NAME, capsule_destructor);
    if (!out) beam_model_destroy(lo);
    return out;
}
PyObject *py_add(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *other_cap;
    int finalize = 1;                      /* as in py_subtract */
    if (!PyArg_ParseTuple(args, "OO|p", &cap, &other_cap, &finalize)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    BeamModel *o = edge_from_capsule(other_cap);
    if (!m || !o) return NULL;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    /* One step, so that adding into an empty model -- which is how `copy()`
     * is built -- finalizes as its source was finalized. */
    err = finalize ? beam_model_add_finalized(m, o) : beam_model_add(m, o);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_set_threads(PyObject *self, PyObject *arg) {
    (void)self;
    long n = PyLong_AsLong(arg);
    if (n == -1 && PyErr_Occurred()) return NULL;
    if (n > INT_MAX) n = INT_MAX;
    beam_model_set_threads((int)n);
    Py_RETURN_NONE;
}
PyObject *py_threads(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    return PyLong_FromLong(beam_model_threads());
}
PyObject *py_effective_threads(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    return PyLong_FromLong(beam_model_effective_threads());
}
/*
 * The plan and every input it used.
 *
 * The inputs are the point, not the answer: every surprise in this subsystem
 * was about WHICH source decided the count, never about the number itself. It
 * calls the same gathering function the real path calls, because a probe that
 * recomputed the inputs would drift away from what actually happens.
 */
PyObject *py_parallel_plan(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    BeamPlanIn in;
    beam_plan_inputs(&in);
    return Py_BuildValue(
        "{s:i,s:i,s:O,s:i,s:i,s:O,s:i}",
        "plan", beam_plan_threads(&in),
        "user_cap", in.user_cap,
        "omp_num_threads", in.omp_env ? Py_True : Py_False,
        "cores", in.cores,
        "available", in.available,
        "available_measured", in.available_measured ? Py_True : Py_False,
        "max_width", beam_plan_max_width());
}

PyObject *py_available_cores(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    return PyLong_FromLong(beam_available_cores());
}

PyObject *py_set_memory_budget(PyObject *self, PyObject *arg) {
    (void)self;
    unsigned long long n = PyLong_AsUnsignedLongLong(arg);
    if (n == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    beam_model_set_memory_budget((uint64_t)n);
    Py_RETURN_NONE;
}
PyObject *py_memory_budget(PyObject *self, PyObject *arg) {
    (void)self; (void)arg;
    return PyLong_FromUnsignedLongLong(
        (unsigned long long)beam_model_memory_budget());
}
#define BEAM_SCALAR(name, expr, build)                                   \
    PyObject *py_##name(PyObject *self, PyObject *arg) {     \
        (void)self;                                                      \
        BeamModel *m = edge_from_capsule(arg);                        \
        if (!m) return NULL;                                             \
        return build(expr);                                              \
    }

BEAM_SCALAR(n_observed,      beam_model_n_observed(m),      PyLong_FromUnsignedLongLong)
BEAM_SCALAR(n_skipped,       beam_model_n_skipped(m),       PyLong_FromUnsignedLongLong)
BEAM_SCALAR(total_weight,    beam_model_total_weight(m),    PyFloat_FromDouble)
BEAM_SCALAR(n_states,        beam_model_n_states(m),        PyLong_FromUnsignedLong)
BEAM_SCALAR(n_cells,         beam_model_n_cells(m),         PyLong_FromUnsignedLongLong)
BEAM_SCALAR(n_nonzero_cells, beam_model_n_nonzero_cells(m), PyLong_FromUnsignedLongLong)
BEAM_SCALAR(memory_bytes,    beam_model_memory_bytes(m),    PyLong_FromUnsignedLongLong)
BEAM_SCALAR(live_cache_bytes, beam_model_live_cache_bytes(m), PyLong_FromUnsignedLongLong)

/*
 * Provenance, as one tuple rather than three accessors, because the three are
 * always wanted together and three round trips through a capsule to answer
 * one question is three chances to answer it inconsistently.
 */
PyObject *py_provenance(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    int64_t created = 0, obs = 0, fin = 0;
    const BeamError e = beam_model_provenance(m, &created, &obs, &fin);
    if (e != BEAM_OK) return set_beam_error(e);
    return Py_BuildValue("(LLL)", (long long)created, (long long)obs,
                         (long long)fin);
}

/* Where a saved model keeps its build timestamps, as (offset, bytes).
 * A property of the FORMAT, not of any model, so it takes no argument: the
 * byte-level baseline needs it before it has a model to ask. */
PyObject *py_file_provenance_span(PyObject *self, PyObject *args) {
    (void)self; (void)args;
    size_t off = 0, len = 0;
    beam_model_file_provenance_span(&off, &len);
    return Py_BuildValue("(KK)", (unsigned long long)off,
                         (unsigned long long)len);
}

/* Occupied rows and cells per (direction, depth), as two flat lists. */
PyObject *py_depth_occupancy(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    const uint32_t W = beam_model_config(m)->max_length;
    const size_t n = (size_t)2u * W;
    uint64_t *rows = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *cells = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!rows || !cells) {
        free(rows); free(cells);
        return beam_py_nomem("the depth occupancy buffers",
                             (uint64_t)2u * n * sizeof(uint64_t));
    }
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_depth_occupancy(m, rows, cells);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) { free(rows); free(cells); return set_beam_error(err); }
    PyObject *lr = PyList_New((Py_ssize_t)n), *lc = PyList_New((Py_ssize_t)n);
    if (!lr || !lc) { Py_XDECREF(lr); Py_XDECREF(lc); free(rows); free(cells);
                      return NULL; }
    for (size_t i = 0; i < n; ++i) {
        PyList_SET_ITEM(lr, (Py_ssize_t)i,
                        PyLong_FromUnsignedLongLong(rows[i]));
        PyList_SET_ITEM(lc, (Py_ssize_t)i,
                        PyLong_FromUnsignedLongLong(cells[i]));
    }
    free(rows); free(cells);
    return Py_BuildValue("(NN)", lr, lc);
}
/*
 * Not BEAM_SCALAR, which is for accessors that cannot fail. This one reports
 * failure as 0.0 with the error set, and 0.0 is also a legitimate total, so
 * without the check a memory-budget refusal reached Python as "this model
 * generates nothing". `beam_model_path_count_total` clears the error on entry
 * by way of the per-length calls it makes, so a stale one cannot trip it.
 */
PyObject *py_path_count_total(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    double v;
    BEAM_PY_PLANNED_BEGIN
    v = beam_model_path_count_total(m);
    BEAM_PY_PLANNED_END
    if (beam_last_error() != BEAM_OK) return set_beam_error(beam_last_error());
    return PyFloat_FromDouble(v);
}
/*
 * Not BEAM_SCALAR, for the same reason path_count_total is not: this one can
 * fail, and it reports failure as 0.0 with the error set. Zero is also what a
 * model that generates nothing returns, so without the check a refused sweep
 * reached Python as a believable answer -- the reader goes to look at their
 * corpus for a problem that is in their memory budget.
 *
 * `beam_model_accumulator_max` clears the error on entry, so a stale one from
 * an earlier call cannot trip this.
 */
PyObject *py_accumulator_max(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    double v;
    BEAM_PY_PLANNED_BEGIN
    v = beam_model_accumulator_max(m);
    BEAM_PY_PLANNED_END
    if (beam_last_error() != BEAM_OK) return set_beam_error(beam_last_error());
    return PyFloat_FromDouble(v);
}
/*
 * How a model searches for its strengths (`BeamFit`): 0 the standard search,
 * 1 the fast one. Set and read for `BEAM.advanced`; neither fits anything.
 */
PyObject *py_fit(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    return PyLong_FromLong((long)beam_model_fit(m));
}
PyObject *py_set_fit(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule;
    int fit;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &fit)) return NULL;
    BeamModel *m = edge_from_capsule(capsule);
    if (!m) return NULL;
    const BeamError err = beam_model_set_fit(m, (BeamFit)fit);
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
/*
 * The three calls `BEAM.advanced` is made of. None of them sweeps, so none
 * releases the GIL: each is a few loads under the cache's lock.
 */
PyObject *py_accumulator_max_held(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    double hi = 0.0;
    const BeamHeld held = beam_model_held_accumulator_max(m, &hi);
    if (held == BEAM_HELD_NOTHING) Py_RETURN_NONE;
    return Py_BuildValue("(dO)", hi,
                         held == BEAM_HELD_SUPPLIED ? Py_True : Py_False);
}
PyObject *py_accumulator_max_supply(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule;
    double hi;
    if (!PyArg_ParseTuple(args, "Od", &capsule, &hi)) return NULL;
    BeamModel *m = edge_from_capsule(capsule);
    if (!m) return NULL;
    const BeamError err = beam_model_supply_accumulator_max(m, hi);
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}
PyObject *py_accumulator_max_forget(PyObject *self, PyObject *arg) {
    (void)self;
    BeamModel *m = edge_from_capsule(arg);
    if (!m) return NULL;
    beam_model_forget_accumulator_max(m);
    Py_RETURN_NONE;
}
/*
 * Checks the error, which the plain PyFloat_FromDouble form did not. Both
 * wrapped functions return -INFINITY for a real answer -- the worth of a
 * length the model does not generate -- AND for three error conditions, so
 * the value alone cannot say which happened. The facade bounds `length`
 * before calling, so this guard is reached only through raw `_cbeam`, which
 * is exactly where it was missing.
 */
#define BEAM_LEN_FN(name, call)                                          \
    PyObject *py_##name(PyObject *self, PyObject *args) {    \
        (void)self;                                                      \
        PyObject *cap; unsigned int L;                                   \
        if (!PyArg_ParseTuple(args, "OI", &cap, &L)) return NULL;        \
        BeamModel *m = edge_from_capsule(cap);                        \
        if (!m) return NULL;                                             \
        const double v_ = (call);                                        \
        if (beam_last_error() != BEAM_OK)                                \
            return set_beam_error(beam_last_error());                    \
        return PyFloat_FromDouble(v_);                                   \
    }

BEAM_LEN_FN(log_partition,    beam_model_log_partition(m, L))

/* `log Z(L)` split across its layers, as a list of `length` running masses.
 * The caller differences them; the last entry is `log_partition(L)` exactly. */
PyObject *py_log_partition_by_layer(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; unsigned int L;
    if (!PyArg_ParseTuple(args, "OI", &cap, &L)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    if (L == 0u) {
        PyErr_SetString(PyExc_ValueError, "length must be at least 1");
        return NULL;
    }
    double *buf = (double *)PyMem_Malloc((size_t)L * sizeof(double));
    if (!buf) return beam_py_nomem("the per-layer partition buffer",
                                   (uint64_t)L * sizeof(double));
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_log_partition_by_layer(m, L, buf);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) { PyMem_Free(buf); return set_beam_error(err); }
    PyObject *out = PyList_New((Py_ssize_t)L);
    if (!out) { PyMem_Free(buf); return NULL; }
    for (unsigned int i = 0; i < L; ++i)
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyFloat_FromDouble(buf[i]));
    PyMem_Free(buf);
    return out;
}
BEAM_LEN_FN(log_length_prior, beam_model_log_length_prior(m, L))
