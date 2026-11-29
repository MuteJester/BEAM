/**
 * @file common.c
 * @brief Error mapping, capsule ownership, and argument conversion.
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
#include "beam/python_bindings.h"
#include "guards.h"

/*
 * Map a C error code onto a Python exception CLASS.
 *
 * A table, not a switch, and the classes come from `BEAM.errors` so a caller
 * can write `except BudgetExceeded` instead of matching on the text of a
 * message. Every class keeps the built-in it replaces as a second base, so
 * this is additive: `except ValueError` catches everything it caught before.
 *
 * THE ENTRY POINT STILL WINS. This table is the default for a code, not a
 * decree. Several bindings deliberately raise something more specific before
 * ever reaching here -- `positional_marginals` turns BEAM_ERR_NO_LIVE_PATHS
 * into a ValueError about the clamp, and the query facade narrows built-ins to
 * its own classes -- because one code does not imply one class. Assuming it
 * did is how BEAM_ERR_IO_CORRUPT silently converted three `beam_model_load`
 * failures from OSError to ValueError: its arm had never run, so nobody had
 * ever seen what it said. `tests/suites/test_error_contract.py` pins the
 * observed class per entry point, which is the thing that must not move.
 *
 * The import is LAZY and cached, not done at module init: `BEAM/__init__.py`
 * imports `_cbeam`, so reaching back into `BEAM.errors` from this module's
 * initialisation would be circular. By the time any error is raised the
 * package is fully imported. If the import fails for any reason the built-in
 * is used instead, so a broken install degrades to the old behaviour rather
 * than to a confusing secondary failure.
 */
static PyObject *beam_error_class(BeamError err, PyObject *fallback) {
    static PyObject *mod = NULL;      /* borrowed-forever, module-lifetime */
    const char *name = NULL;

    switch (err) {
        case BEAM_ERR_BUDGET:            name = "BudgetExceeded";  break;
        case BEAM_ERR_ALLOC:             name = "OutOfMemory";     break;

        case BEAM_ERR_INVALID_SEQUENCE:  name = "InvalidSequence"; break;
        case BEAM_ERR_NULL_ARG:          /* == BEAM_ERR_INVALID_ARG */
        case BEAM_ERR_EMPTY_INPUT:
        case BEAM_ERR_PARAM_OUT_OF_RANGE: name = "BeamValueError"; break;

        case BEAM_ERR_NOT_BUILT:         name = "NotFinalized";    break;
        case BEAM_ERR_NO_LIVE_PATHS:     name = "NoLivePaths";     break;
        case BEAM_ERR_VARIANT_MISMATCH:  name = "ModelMismatch";   break;

        case BEAM_ERR_IO_OPEN:
        case BEAM_ERR_IO_READ:
        case BEAM_ERR_IO_WRITE:
        case BEAM_ERR_IO_CORRUPT:
        case BEAM_ERR_IO_VERSION:        name = "ModelFileError";  break;

        /* A library bug, not a user error: something the caller cannot have
         * caused and cannot act on. The seven codes that used to share this
         * arm were retired instead, none of them being reachable; see the
         * retired-number note in include/beam/errors.h. */
        case BEAM_ERR_INTERNAL:          name = "InternalError";   break;

        default:                         return fallback;
    }

    if (!mod) {
        mod = PyImport_ImportModule("BEAM.errors");
        if (!mod) { PyErr_Clear(); return fallback; }
    }
    PyObject *cls = PyObject_GetAttrString(mod, name);
    if (!cls) { PyErr_Clear(); return fallback; }
    return cls;                      /* new reference; caller decrefs */
}

PyObject *set_beam_error(BeamError err) {
    const char *msg = beam_error_message();
    const int has_msg = msg && msg[0];

    /*
     * The built-in each code produced before this table existed. Keeping it as
     * the fallback means a failed import cannot change what a caller catches,
     * and it documents the mapping the exception classes are built to
     * preserve.
     */
    PyObject *builtin;
    const char *generic;
    switch (err) {
        case BEAM_ERR_BUDGET:
        case BEAM_ERR_ALLOC:
            /*
             * A refusal that has something to say -- "this configuration needs
             * 41 GB and the budget is 4" -- carries its message. One that has
             * nothing falls through to the generic below rather than to
             * `PyErr_NoMemory()`, which sets a bare MemoryError.
             *
             * The bare form was defensible while allocation failure had no
             * class of its own. It has one: `OutOfMemory` is a MemoryError AND
             * a BeamError, so `except BeamError` now catches an exhausted
             * allocation as it catches everything else. Short-circuiting here
             * was the last place that still escaped the hierarchy the rest of
             * this table exists to provide.
             */
            builtin = PyExc_MemoryError; generic = "out of memory";      break;

        case BEAM_ERR_NULL_ARG:
        case BEAM_ERR_EMPTY_INPUT:
        case BEAM_ERR_INVALID_SEQUENCE:
        case BEAM_ERR_PARAM_OUT_OF_RANGE:
            builtin = PyExc_ValueError;  generic = "invalid argument";   break;

        case BEAM_ERR_NOT_BUILT:
        case BEAM_ERR_NO_LIVE_PATHS:
            builtin = PyExc_RuntimeError; generic = "model state error"; break;

        case BEAM_ERR_IO_OPEN:
        case BEAM_ERR_IO_READ:
        case BEAM_ERR_IO_WRITE:
        case BEAM_ERR_IO_CORRUPT:
        case BEAM_ERR_IO_VERSION:
            /* OSError for the whole family: that is the contract
             * `beam_model_load` has always had, and three tests depend on it. */
            builtin = PyExc_OSError;      generic = "I/O error";         break;

        default:
            builtin = PyExc_RuntimeError; generic = "unknown error";     break;
    }

    PyObject *cls = beam_error_class(err, builtin);
    PyErr_SetString(cls, has_msg ? msg : generic);
    if (cls != builtin) Py_DECREF(cls);
    return NULL;
}
void capsule_destructor(PyObject *capsule) {
    BeamModel *m = (BeamModel *)PyCapsule_GetPointer(capsule, BEAM_CAPSULE_NAME);
    if (m) beam_model_destroy(m);
}
BeamModel *edge_from_capsule(PyObject *capsule) {
    return (BeamModel *)PyCapsule_GetPointer(capsule, BEAM_CAPSULE_NAME);
}
const char **edge_borrow_strings(PyObject *seq, Py_ssize_t *out_n) {
    if (!PyList_Check(seq)) {
        PyErr_SetString(PyExc_TypeError, "expected a list of strings");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(seq);
    const char **v = (const char **)PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof(char *));
    if (!v) return beam_py_nomem("the sequence pointers",
                                 (uint64_t)n * sizeof(char *));
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PyList_GET_ITEM(seq, i);
        if (!PyUnicode_Check(item)) {
            PyMem_Free(v);
            PyErr_Format(PyExc_TypeError, "sequence %zd is not a string", i);
            return NULL;
        }
        v[i] = PyUnicode_AsUTF8(item);
        if (!v[i]) { PyMem_Free(v); return NULL; }
    }
    *out_n = n;
    return v;
}
double *edge_borrow_abundances(PyObject *abund, Py_ssize_t n, bool *out_ok) {
    *out_ok = true;
    if (abund == Py_None) return NULL;

    /*
     * A contiguous float64 buffer is copied wholesale rather than element by
     * element through the Python object protocol.
     *
     * The abundance column of a parquet corpus is already a contiguous
     * integer buffer, and reached this function as 926,909,993 Python floats:
     * `to_pylist` built them, `_iter_parquet` rebuilt them with `float(x)`,
     * `Builder.observe` rebuilt them a third time, and this loop then called
     * `PyFloat_AsDouble` on each. Four passes over the same column to recover
     * numbers that were contiguous doubles to begin with.
     *
     * The sequence path below stays for lists, tuples and generators, which
     * is what most callers pass and what every existing test uses.
     */
    if (PyObject_CheckBuffer(abund)) {
        Py_buffer view;
        if (PyObject_GetBuffer(abund, &view,
                               PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0) {
            const bool usable = view.itemsize == (Py_ssize_t)sizeof(double)
                             && view.format && strcmp(view.format, "d") == 0;
            if (usable && view.len / (Py_ssize_t)sizeof(double) != n) {
                const Py_ssize_t an = view.len / (Py_ssize_t)sizeof(double);
                PyBuffer_Release(&view);
                PyErr_Format(PyExc_ValueError,
                             "abundances has %zd entries but sequences has %zd",
                             an, n);
                *out_ok = false;
                return NULL;
            }
            if (usable) {
                double *w = (double *)PyMem_Malloc(
                    (size_t)(n > 0 ? n : 1) * sizeof(double));
                if (!w) { PyBuffer_Release(&view); *out_ok = false;
                          return beam_py_nomem("the abundance copy",
                                               (uint64_t)n * sizeof(double)); }
                if (n > 0) memcpy(w, view.buf, (size_t)n * sizeof(double));
                PyBuffer_Release(&view);
                return w;
            }
            PyBuffer_Release(&view);      /* wrong dtype: take the slow path */
        } else {
            PyErr_Clear();                /* not a buffer after all */
        }
    }

    PyObject *fast = PySequence_Fast(abund, "abundances must be a sequence");
    if (!fast) { *out_ok = false; return NULL; }
    Py_ssize_t an = PySequence_Fast_GET_SIZE(fast);
    if (an != n) {
        Py_DECREF(fast);
        PyErr_Format(PyExc_ValueError,
                     "abundances has %zd entries but sequences has %zd", an, n);
        *out_ok = false;
        return NULL;
    }
    double *w = (double *)PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!w) { Py_DECREF(fast); *out_ok = false;
              return beam_py_nomem("the abundance buffer",
                                   (uint64_t)n * sizeof(double)); }
    for (Py_ssize_t i = 0; i < n; i++) {
        w[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, i));
        if (PyErr_Occurred()) {
            PyMem_Free(w); Py_DECREF(fast); *out_ok = false; return NULL;
        }
    }
    Py_DECREF(fast);
    return w;
}
int edge_apply_lengths(BeamModel *m, PyObject *lengths,
                       bool alpha_length_given) {
    if (!lengths || lengths == Py_None) return 1;
    BeamError err;
    if (PyUnicode_Check(lengths)) {
        if (PyUnicode_CompareWithASCIIString(lengths, "observed") != 0) {
            PyErr_SetString(PyExc_ValueError,
                            "lengths must be None, 'observed' or a sequence "
                            "of lengths");
            return 0;
        }
        if (alpha_length_given) {
            PyErr_SetString(PyExc_ValueError,
                            "lengths='observed' uses the empirical length "
                            "prior, which has no strength: alpha_length "
                            "cannot be given with it");
            return 0;
        }
        err = beam_model_set_lengths(m, BEAM_LENGTHS_OBSERVED, NULL, 0u);
    } else {
        PyObject *fast = PySequence_Fast(lengths, "lengths must be None, "
                                         "'observed' or a sequence of lengths");
        if (!fast) return 0;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        uint32_t *v = (uint32_t *)PyMem_Malloc((size_t)(n ? n : 1) * sizeof *v);
        if (!v) {
            Py_DECREF(fast);
            (void)beam_py_nomem("the listed lengths",
                                (uint64_t)(n ? n : 1) * sizeof *v);
            return 0;
        }
        for (Py_ssize_t i = 0; i < n; ++i) {
            /* `long long`, not `long`: on Windows a long is 32 bits, where
             * `(long)UINT32_MAX` is -1 and every length compared above it. */
            const long long L = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
            if (L == -1 && PyErr_Occurred()) {
                PyMem_Free(v); Py_DECREF(fast); return 0;
            }
            /* Out of range either way; the C layer says which range. */
            v[i] = (L < 0 || L > (long long)UINT32_MAX) ? UINT32_MAX : (uint32_t)L;
        }
        Py_DECREF(fast);
        err = beam_model_set_lengths(m, BEAM_LENGTHS_LISTED, v, (uint32_t)n);
        PyMem_Free(v);
    }
    if (err != BEAM_OK) { set_beam_error(err); return 0; }
    return 1;
}

int edge_parse_config(PyObject *args, BeamModelConfig *cfg,
                             PyObject **seqs, PyObject **abund,
                             PyObject **lengths) {
    int order, max_length, sparse;
    double wf, wb;
    PyObject *alpha_obj = NULL, *alpha_length_obj = NULL;
    /* The alphabet is appended rather than placed first, where it belongs,
     * so every existing position in the tuple keeps its meaning. The prior's
     * strengths took the place of the old `strict` flag. */
    const char *alphabet = NULL;
    /* `lengths` is last and optional for the same reason: None (every
     * length), the string "observed", or a sequence of lengths. It is not
     * part of the config; the caller applies it to the model it makes. */
    PyObject *lengths_obj = Py_None;
    const char *fmt = seqs ? "OOii(dd)OOps|O" : "ii(dd)OOps|O";
    int ok;
    if (seqs)
        ok = PyArg_ParseTuple(args, fmt, seqs, abund, &order,
                              &max_length, &wf, &wb, &alpha_obj,
                              &alpha_length_obj, &sparse, &alphabet,
                              &lengths_obj);
    else
        ok = PyArg_ParseTuple(args, fmt, &order, &max_length, &wf, &wb,
                              &alpha_obj, &alpha_length_obj, &sparse, &alphabet,
                              &lengths_obj);
    if (!ok) return 0;
    if (lengths) *lengths = lengths_obj;
    const BeamAlphabetInfo *a = beam_alphabet_by_name(alphabet);
    if (!a) {
        PyErr_Format(PyExc_ValueError, "unknown alphabet '%s'", alphabet);
        return 0;
    }
    beam_model_config_default_for(a->id, cfg);
    /*
     * Range-checked BEFORE the cast. These were cast straight to
     * uint8_t, so `order = 258` wrapped to 2 -- a LEGAL order, which then
     * passed `beam_config_valid` and produced a fully working model at an
     * order the caller never asked for, scoring wrongly and saying nothing.
     * `max_length = 300` wrapped to 44 the same way. The Python facade
     * validates these properly, but `_cbeam` is an importable boundary and
     * must not be the one place where a nonsense argument silently becomes a
     * plausible one.
     *
     * One range each, and for two DIFFERENT reasons, which is why they are no
     * longer one test.
     *
     * `order` is still cast to a uint8_t, so the story above is still its
     * story: 258 would wrap to 2 and build a working model at an order nobody
     * asked for.
     *
     * `max_length` is a uint32_t now, and nothing that reaches its test can
     * wrap -- `(uint32_t)` of a non-negative `int` is lossless, and the `"i"`
     * parser raises OverflowError past INT_MAX before this sees a value. Its
     * bound is a different fact: BEAM_LENGTH_BUFFER is what the fixed arrays
     * hold, so a longer length cannot be served by any alphabet whatever the
     * config says. It is refused here because refusing early is cheap, not
     * because a wrap is possible. Whether a length is legal FOR ITS ALPHABET
     * at its order is the config validator's question, and it answers with a
     * better sentence.
     */
    if (order < 0 || order > 255) {
        PyErr_Format(PyExc_ValueError,
                     "order must be in 0..255 (got %d); a larger value "
                     "would wrap to an unrelated but legal setting", order);
        return 0;
    }
    if (max_length < 0 || max_length > (int)BEAM_LENGTH_BUFFER) {
        PyErr_Format(PyExc_ValueError,
                     "max_length must be in 0..%u (got %d); that is what the "
                     "model's fixed length-indexed arrays hold, so no "
                     "alphabet can serve a longer one",
                     (unsigned)BEAM_LENGTH_BUFFER, max_length);
        return 0;
    }
    /* Order 0, where the alphabet has it, is order 1 with the top level
     * pinned to its parent: the tables are kept at one residue of context
     * and read none (see `beam_model_effective_order`). */
    const bool no_context = order == 0 && a->min_order == 1u;
    cfg->order = (uint8_t)(no_context ? 1 : order);
    cfg->max_length = (uint32_t)max_length;
    cfg->weight_forward = wf; cfg->weight_backward = wb;
    cfg->sparse = (bool)sparse;
    /* None leaves a strength to the data: finalize estimates it from the
     * counts by their evidence. */
    cfg->alpha_length_auto = (alpha_length_obj == Py_None);
    if (!cfg->alpha_length_auto) {
        cfg->alpha_length = PyFloat_AsDouble(alpha_length_obj);
        if (PyErr_Occurred()) return 0;
    }
    cfg->alpha_auto = (alpha_obj == Py_None);
    if (no_context) cfg->alpha[1] = INFINITY;
    if (cfg->alpha_auto) return 1;
    /* One strength per level, 0..order. A wrong count is refused rather than
     * padded: a missing level would silently take the default and a spare one
     * would be ignored, and neither is what the caller wrote. */
    PyObject *fast = PySequence_Fast(alpha_obj, "alpha must be a sequence");
    if (!fast) return 0;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (n != (Py_ssize_t)order + 1) {
        Py_DECREF(fast);
        PyErr_Format(PyExc_ValueError,
                     "alpha has %zd entries, but an order-%d model has %d "
                     "levels (0..order)", n, order, order + 1);
        return 0;
    }
    for (Py_ssize_t k = 0; k < n; ++k) {
        const double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, k));
        if (PyErr_Occurred()) { Py_DECREF(fast); return 0; }
        cfg->alpha[k] = v;
    }
    Py_DECREF(fast);
    return 1;
}
PyObject *edge_doubles_to_bytes(const double *v, size_t n) {
    return PyBytes_FromStringAndSize((const char *)v,
                                     (Py_ssize_t)(n * sizeof(double)));
}
PyObject *edge_moment_list(const BeamModel *m, double q,
                                  unsigned int order, int cumulants) {
    const unsigned int n = cumulants ? order : order + 1u;
    double *buf = (double *)PyMem_Calloc(n ? n : 1u, sizeof(double));
    if (!buf) return beam_py_nomem("the moment buffer",
                                   (uint64_t)n * sizeof(double));
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = cumulants ? beam_model_surprisal_cumulants(m, q, order, buf)
                    : beam_model_surprisal_moments(m, q, order, buf);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) { PyMem_Free(buf); return set_beam_error(err); }
    PyObject *list = PyList_New(n);
    if (!list) { PyMem_Free(buf); return NULL; }
    for (unsigned int i = 0; i < n; i++)
        PyList_SET_ITEM(list, i, PyFloat_FromDouble(buf[i]));
    PyMem_Free(buf);
    return list;
}
