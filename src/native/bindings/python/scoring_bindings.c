/**
 * @file scoring_bindings.c
 * @brief Scalar and batch scoring, and the per-residue decomposition.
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

PyObject *py_log_pseq(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; const char *seq;
    if (!PyArg_ParseTuple(args, "Os", &cap, &seq)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    return PyFloat_FromDouble(beam_model_log_pseq(m, seq));
}
PyObject *py_log_pseq_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *seqs;
    if (!PyArg_ParseTuple(args, "OO", &cap, &seqs)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;

    Py_ssize_t n = 0;
    const char **v = edge_borrow_strings(seqs, &n);
    if (!v) return NULL;
    double *out = (double *)PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!out) { PyMem_Free(v);
                return beam_py_nomem("the score buffer",
                                     (uint64_t)n * sizeof(double)); }

    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_log_pseq_batch(m, v, (uint32_t)n, out);
    BEAM_PY_PLANNED_END
    PyMem_Free(v);
    if (err != BEAM_OK) { PyMem_Free(out); return set_beam_error(err); }

    PyObject *list = PyList_New(n);
    if (!list) { PyMem_Free(out); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *f = PyFloat_FromDouble(out[i]);
        if (!f) { Py_DECREF(list); PyMem_Free(out); return NULL; }
        PyList_SET_ITEM(list, i, f);
    }
    PyMem_Free(out);
    return list;
}
/* log_pseq_matrix(capsules, sequences): the raw bytes of a C-order
 * (n_models x n_sequences) float64 array. */
PyObject *py_log_pseq_matrix(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *caps, *seqs;
    if (!PyArg_ParseTuple(args, "OO", &caps, &seqs)) return NULL;
    PyObject *fast = PySequence_Fast(caps, "models must be a sequence");
    if (!fast) return NULL;
    const Py_ssize_t nm = PySequence_Fast_GET_SIZE(fast);
    const BeamModel **ms = (const BeamModel **)PyMem_Malloc(
        (size_t)(nm > 0 ? nm : 1) * sizeof *ms);
    if (!ms) { Py_DECREF(fast);
               return beam_py_nomem("the model pointers",
                                    (uint64_t)nm * sizeof *ms); }
    for (Py_ssize_t i = 0; i < nm; ++i) {
        ms[i] = edge_from_capsule(PySequence_Fast_GET_ITEM(fast, i));
        if (!ms[i]) { PyMem_Free(ms); Py_DECREF(fast); return NULL; }
    }
    Py_ssize_t n = 0;
    const char **v = edge_borrow_strings(seqs, &n);
    if (!v) { PyMem_Free(ms); Py_DECREF(fast); return NULL; }
    PyObject *bytes = PyBytes_FromStringAndSize(
        NULL, (Py_ssize_t)((size_t)nm * (size_t)n * sizeof(double)));
    if (!bytes) { PyMem_Free(v); PyMem_Free(ms); Py_DECREF(fast); return NULL; }
    double *out = (double *)PyBytes_AS_STRING(bytes);

    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_models_log_pseq_batch(ms, (uint32_t)nm, v, (uint32_t)n, out);
    BEAM_PY_PLANNED_END
    PyMem_Free(v); PyMem_Free(ms); Py_DECREF(fast);
    if (err != BEAM_OK) { Py_DECREF(bytes); return set_beam_error(err); }
    return bytes;
}
/* explain_batch(capsule, sequences): (forward bytes, backward bytes, width,
 * lengths bytes) -- two C-order (n x width) float64 arrays, NaN past each
 * sequence's end, and n uint32 lengths. */
PyObject *py_explain_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *seqs;
    if (!PyArg_ParseTuple(args, "OO", &cap, &seqs)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    Py_ssize_t n = 0;
    const char **v = edge_borrow_strings(seqs, &n);
    if (!v) return NULL;
    size_t width = 1;
    const size_t cap_len = (size_t)beam_model_config(m)->max_length;
    for (Py_ssize_t i = 0; i < n; ++i) {
        const size_t len = strlen(v[i]);
        if (len > width) width = len < cap_len ? len : cap_len;
    }
    const size_t cells = (size_t)n * width;
    PyObject *fb = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(cells * sizeof(double)));
    PyObject *bb = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(cells * sizeof(double)));
    PyObject *lb = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n * sizeof(uint32_t)));
    if (!fb || !bb || !lb) {
        Py_XDECREF(fb); Py_XDECREF(bb); Py_XDECREF(lb); PyMem_Free(v);
        return NULL;
    }
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_explain_batch(m, v, (uint32_t)n, (uint32_t)width,
                                   (double *)PyBytes_AS_STRING(fb),
                                   (double *)PyBytes_AS_STRING(bb),
                                   (uint32_t *)PyBytes_AS_STRING(lb));
    BEAM_PY_PLANNED_END
    PyMem_Free(v);
    if (err != BEAM_OK) {
        Py_DECREF(fb); Py_DECREF(bb); Py_DECREF(lb);
        return set_beam_error(err);
    }
    return Py_BuildValue("(NNnN)", fb, bb, (Py_ssize_t)width, lb);
}
/* log_pseq_substitutions(capsule, sequence): (bytes, length), the bytes
 * being a C-order (length x residues) float64 array. */
PyObject *py_log_pseq_substitutions(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap;
    const char *seq;
    if (!PyArg_ParseTuple(args, "Os", &cap, &seq)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;
    const size_t len = strlen(seq);
    const size_t R = (size_t)beam_alphabet_info(beam_model_config(m)->alphabet)->residues;
    PyObject *bytes = PyBytes_FromStringAndSize(
        NULL, (Py_ssize_t)((len ? len : 1) * R * sizeof(double)));
    if (!bytes) return NULL;
    uint32_t got = 0;
    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_log_pseq_substitutions(
        m, seq, (double *)PyBytes_AS_STRING(bytes), &got);
    BEAM_PY_PLANNED_END
    if (err != BEAM_OK) { Py_DECREF(bytes); return set_beam_error(err); }
    return Py_BuildValue("(NI)", bytes, (unsigned int)got);
}
/* log_pseq_packed(capsule, data, offsets, out): data any bytes-like buffer
 * (or None when every sequence is empty), offsets C-contiguous int64 with
 * n + 1 entries, out a writable float64 array of n. Scores in place, without
 * the GIL. */
PyObject *py_log_pseq_packed(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap, *data_obj, *off_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &data_obj, &off_obj, &out_obj))
        return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;

    Py_buffer data = {0}, off, out;
    int have_data = 0;
    if (data_obj != Py_None) {
        if (PyObject_GetBuffer(data_obj, &data, PyBUF_SIMPLE) != 0) {
            PyErr_Clear();
            PyErr_SetString(PyExc_TypeError, "data must be a bytes-like buffer");
            return NULL;
        }
        have_data = 1;
    }
    if (PyObject_GetBuffer(off_obj, &off, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Clear();
        if (have_data) PyBuffer_Release(&data);
        PyErr_SetString(PyExc_TypeError, "offsets must be a C-contiguous int64 array");
        return NULL;
    }
    if (off.itemsize != 8 || !off.format ||
        (strcmp(off.format, "q") != 0 && strcmp(off.format, "l") != 0) ||
        off.len < 8) {
        PyBuffer_Release(&off);
        if (have_data) PyBuffer_Release(&data);
        PyErr_SetString(PyExc_TypeError,
                        "offsets must be int64 with at least one entry");
        return NULL;
    }
    if (!get_f64_buffer(out_obj, &out, 1, "out")) {
        PyBuffer_Release(&off);
        if (have_data) PyBuffer_Release(&data);
        return NULL;
    }
    const uint64_t n = (uint64_t)(off.len / 8) - 1u;
    if ((uint64_t)f64_buffer_count(&out) != n) {
        PyBuffer_Release(&out); PyBuffer_Release(&off);
        if (have_data) PyBuffer_Release(&data);
        PyErr_Format(PyExc_ValueError, "out holds %zd scores, offsets describe %llu",
                     f64_buffer_count(&out), (unsigned long long)n);
        return NULL;
    }

    BeamError err;
    BEAM_PY_PLANNED_BEGIN
    err = beam_model_log_pseq_packed(m, have_data ? (const char *)data.buf : NULL,
                                     have_data ? (uint64_t)data.len : 0u,
                                     (const int64_t *)off.buf, n, (double *)out.buf);
    BEAM_PY_PLANNED_END
    PyBuffer_Release(&out); PyBuffer_Release(&off);
    if (have_data) PyBuffer_Release(&data);
    if (err != BEAM_OK) return set_beam_error(err);
    Py_RETURN_NONE;
}

PyObject *py_explain(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap; const char *seq;
    if (!PyArg_ParseTuple(args, "Os", &cap, &seq)) return NULL;
    BeamModel *m = edge_from_capsule(cap);
    if (!m) return NULL;

    double fwd[BEAM_LENGTH_BUFFER], bwd[BEAM_LENGTH_BUFFER];
    uint32_t len = 0;
    BeamError err = beam_model_explain(m, seq, fwd, bwd, &len);
    if (err != BEAM_OK) return set_beam_error(err);

    PyObject *lf = PyList_New(len), *lb = PyList_New(len);
    if (!lf || !lb) { Py_XDECREF(lf); Py_XDECREF(lb); return NULL; }
    for (uint32_t i = 0; i < len; i++) {
        PyList_SET_ITEM(lf, i, PyFloat_FromDouble(fwd[i]));
        PyList_SET_ITEM(lb, i, PyFloat_FromDouble(bwd[i]));
    }
    return Py_BuildValue("(NN)", lf, lb);
}
