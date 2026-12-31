// Assemble batches of up to four double-layer matrices in Fortran column order.
#define PY_SSIZE_T_CLEAN
#define NOMINMAX
#include <Python.h>

#include <climits>
#include <cstring>
#include <initializer_list>

#include "band.hpp"

namespace {

constexpr char cache_name[] = "stl2bem._native_band.Cache";

struct AllowThreads {
    PyThreadState* state = PyEval_SaveThread();
    ~AllowThreads() { PyEval_RestoreThread(state); }
};

struct Buffer {
    Py_buffer view{};
    ~Buffer() {
        if (view.obj) PyBuffer_Release(&view);
    }

    double* data() const { return static_cast<double*>(view.buf); }

    bool get(PyObject* obj, int ndim, bool output = false) {
        int flags = output ? PyBUF_F_CONTIGUOUS | PyBUF_WRITABLE : PyBUF_C_CONTIGUOUS;
        if (PyObject_GetBuffer(obj, &view, flags | PyBUF_FORMAT) < 0) return false;
        if (view.ndim != ndim || !view.format || !view.shape || !view.buf ||
            !PyBuffer_IsContiguous(&view, output ? 'F' : 'C') ||
            std::strcmp(view.format, output ? "Zd" : "d") ||
            view.itemsize != (output ? 16 : 8) ||
            reinterpret_cast<std::uintptr_t>(view.buf) % alignof(double)) {
            PyErr_SetString(PyExc_ValueError, "Incorrect buffer format, dimensions or alignment.");
            return false;
        }
        Py_ssize_t size = view.itemsize;
        for (int i = 0; i < ndim; ++i) {
            if (view.shape[i] <= 0 || view.shape[i] > PY_SSIZE_T_MAX / size) {
                PyErr_SetString(PyExc_ValueError, "Invalid buffer dimensions.");
                return false;
            }
            size *= view.shape[i];
        }
        if (view.len != size) {
            PyErr_SetString(PyExc_ValueError, "Buffer length does not match its shape.");
            return false;
        }
        return true;
    }

    bool input(PyObject* obj, std::initializer_list<int> shape) {
        if (!get(obj, static_cast<int>(shape.size()))) return false;
        if (!std::equal(shape.begin(), shape.end(), view.shape)) {
            PyErr_SetString(PyExc_ValueError, "Inconsistent geometry array shapes.");
            return false;
        }
        for (Py_ssize_t i = 0; i < view.len / 8; ++i) {
            if (!std::isfinite(data()[i])) {
                PyErr_SetString(PyExc_ValueError, "Geometry arrays must be finite.");
                return false;
            }
        }
        return true;
    }
};

std::size_t cache_size(int n, int q) {
    if (n < 1 || n > 1000000 || (q != 1 && q != 3)) return 0;
    return q == 1 ? wave::Sweep<1>::bytes(n) : wave::Sweep<3>::bytes(n);
}

PyObject* required(PyObject*, PyObject* args) {
    int n, q;
    if (!PyArg_ParseTuple(args, "ii:required", &n, &q)) return nullptr;
    return PyLong_FromSize_t(cache_size(n, q));
}

void destroy(PyObject* capsule) {
    delete static_cast<wave::Cache*>(PyCapsule_GetPointer(capsule, cache_name));
}

PyObject* prepare(PyObject*, PyObject* args) {
    int n, q, threads;
    Py_ssize_t budget;
    PyObject *tri, *quad, *center, *normal, *area;
    if (!PyArg_ParseTuple(args, "iiinOOOOO:prepare", &n, &q, &threads, &budget,
                          &tri, &quad, &center, &normal, &area)) return nullptr;
    const auto size = cache_size(n, q);
    if (!size || threads < 1 || threads > wave::max_threads) {
        PyErr_SetString(PyExc_ValueError, "Invalid panel count, quadrature or thread count.");
        return nullptr;
    }
    if (budget < 0 || size > static_cast<std::size_t>(budget)) {
        PyErr_SetString(PyExc_MemoryError, "The band geometry exceeds the supplied budget.");
        return nullptr;
    }
    Buffer a, b, c, d, e;
    if (!a.input(tri, {n, 3, 3}) || !b.input(quad, {n, 3, 3}) ||
        !c.input(center, {n, 3}) || !d.input(normal, {n, 3}) || !e.input(area, {n})) {
        return nullptr;
    }
    std::unique_ptr<wave::Cache> state;
    try {
        AllowThreads release;
        auto make = q == 1 ? wave::make<1> : wave::make<3>;
        state.reset(make(n, a.data(), b.data(), c.data(), d.data(), e.data(), threads));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
    if (!state) {
        PyErr_SetString(PyExc_ValueError, "The geometry produced a nonfinite integral.");
        return nullptr;
    }
    auto* result = PyCapsule_New(state.get(), cache_name, destroy);
    if (result) state.release();
    return result;
}

PyObject* fill(PyObject*, PyObject* args) {
    PyObject *capsule, *ks, *out;
    int near, threads;
    if (!PyArg_ParseTuple(args, "OOiOi:fill", &capsule, &ks, &near, &out, &threads)) {
        return nullptr;
    }
    auto* state = static_cast<wave::Cache*>(PyCapsule_GetPointer(capsule, cache_name));
    if (!state) return nullptr;
    Buffer k, dest;
    if (!k.get(ks, 1) || !dest.get(out, 3, true)) return nullptr;
    const auto* shape = dest.view.shape;
    if (k.view.shape[0] > 4 || shape[0] < state->n || shape[0] > INT_MAX ||
        shape[1] != state->n || shape[2] != k.view.shape[0] ||
        (near != 0 && near != 1) || threads < 1 || threads > wave::max_threads) {
        PyErr_SetString(PyExc_ValueError, "Invalid band shape, rule or thread count.");
        return nullptr;
    }
    int count = static_cast<int>(shape[2]), ld = static_cast<int>(shape[0]);
    wave::Grid grid{};
    for (int i = 0; i < count; ++i) {
        double value = k.data()[i];
        grid.k[i] = value;
        grid.near_k2[i] = near ? value * value : 0.;
        if (!std::isfinite(value) || value < 0. || !std::isfinite(grid.near_k2[i])) {
            PyErr_SetString(PyExc_ValueError, "Invalid wavenumber.");
            return nullptr;
        }
    }
    int code = 0;
    try {
        AllowThreads release;
        if (auto* src = dynamic_cast<wave::Sweep<1>*>(state)) {
            code = wave::band(*src, grid, count, near != 0, dest.data(), ld, threads);
        } else if (auto* src = dynamic_cast<wave::Sweep<3>*>(state)) {
            code = wave::band(*src, grid, count, near != 0, dest.data(), ld, threads);
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
    if (!code) {
        PyErr_SetString(PyExc_ValueError, "Nonfinite phase in the band matrix.");
        return nullptr;
    }
    return PyLong_FromLong(code);
}

PyMethodDef methods[] = {
    {"required", required, METH_VARARGS, "Return geometry storage in bytes or zero."},
    {"prepare", prepare, METH_VARARGS, "Cache panel geometry for a sweep."},
    {"fill", fill, METH_VARARGS, "Fill complex matrices and return the assembly mode."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef_Slot slots[] = {{0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native_band", nullptr, 0, methods, slots};

}  // namespace

PyMODINIT_FUNC PyInit__native_band() { return PyModuleDef_Init(&module); }
