#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static constexpr double NAN_D = std::numeric_limits<double>::quiet_NaN();

static PyArrayObject* as_grid(PyObject* obj) {
    auto* a = reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY));
    if (!a) return nullptr;
    if (PyArray_NDIM(a) != 2) {
        Py_DECREF(a);
        PyErr_SetString(PyExc_ValueError, "expected a 2D height grid");
        return nullptr;
    }
    return a;
}

static PyObject* robust_gradient(PyObject*, PyObject* args) {
    PyObject* obj;
    double res;
    int k, q;
    if (!PyArg_ParseTuple(args, "Odii:robust_gradient", &obj, &res, &k, &q)) return nullptr;
    if (!(res > 0.0) || k < 1 || q < 1) {
        PyErr_SetString(PyExc_ValueError, "res must be positive and k,q must be >= 1"); return nullptr;
    }
    PyArrayObject* h = as_grid(obj); if (!h) return nullptr;
    const npy_intp ny = PyArray_DIM(h, 0), nx = PyArray_DIM(h, 1);
    const double* H = static_cast<const double*>(PyArray_DATA(h));
    npy_intp dims[2] = {ny, nx};
    auto* gx_o = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE));
    auto* gy_o = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE));
    if (!gx_o || !gy_o) { Py_XDECREF(gx_o); Py_XDECREF(gy_o); Py_DECREF(h); return nullptr; }
    double* GX = static_cast<double*>(PyArray_DATA(gx_o));
    double* GY = static_cast<double*>(PyArray_DATA(gy_o));
    const size_t n = static_cast<size_t>(ny * nx);
    std::fill(GX, GX + n, NAN_D); std::fill(GY, GY + n, NAN_D);
    for (npy_intp y = 0; y < ny; ++y) for (npy_intp x = 0; x < nx; ++x) {
        const size_t i = static_cast<size_t>(y * nx + x);
        if (!std::isfinite(H[i])) continue;
        if (x + 1 < nx && std::isfinite(H[i + 1])) GX[i] = (H[i + 1] - H[i]) / res;
        if (y + 1 < ny && std::isfinite(H[i + nx])) GY[i] = (H[i + nx] - H[i]) / res;
    }
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>((2 * k + 1) * (2 * k + 1)));
    for (int axis = 0; axis < 2; ++axis) {
        double* G = axis == 0 ? GX : GY;
        std::vector<double> coarse(static_cast<size_t>(((ny + q - 1) / q) * ((nx + q - 1) / q)), NAN_D);
        const npy_intp cy_n = (ny + q - 1) / q, cx_n = (nx + q - 1) / q;
        for (npy_intp cy = 0; cy < cy_n; ++cy) for (npy_intp cx = 0; cx < cx_n; ++cx) {
            const npy_intp y0 = cy * q, x0 = cx * q;
            bool any = false;
            for (npy_intp y = y0; y < std::min(ny, y0 + q) && !any; ++y)
                for (npy_intp x = x0; x < std::min(nx, x0 + q); ++x)
                    if (std::isfinite(H[y * nx + x])) { any = true; break; }
            if (!any) continue;
            vals.clear();
            for (npy_intp dy = -k; dy <= k; ++dy) for (npy_intp dx = -k; dx <= k; ++dx) {
                npy_intp y = y0 + dy, x = x0 + dx;
                if (y >= 0 && y < ny && x >= 0 && x < nx) {
                    double v = G[y * nx + x]; if (std::isfinite(v)) vals.push_back(v);
                }
            }
            if (!vals.empty()) {
                std::sort(vals.begin(), vals.end());
                size_t m = vals.size();
                coarse[static_cast<size_t>(cy * cx_n + cx)] = (vals[(m - 1) / 2] + vals[m / 2]) * 0.5;
            }
        }
        for (npy_intp y = 0; y < ny; ++y) for (npy_intp x = 0; x < nx; ++x) {
            const size_t i = static_cast<size_t>(y * nx + x);
            if (!std::isfinite(H[i])) { G[i] = NAN_D; continue; }
            G[i] = coarse[static_cast<size_t>((y / q) * cx_n + x / q)];
        }
    }
    Py_DECREF(h);
    return Py_BuildValue("NN", gx_o, gy_o);
}

static PyObject* step_heights(PyObject*, PyObject* args) {
    PyObject *h_obj, *gx_obj, *gy_obj;
    double res;
    int k, trim;
    if (!PyArg_ParseTuple(args, "OdiOOi:step_heights", &h_obj, &res, &k, &gx_obj, &gy_obj, &trim)) return nullptr;
    if (!(res > 0.0) || k < 1 || (trim != 0 && trim != 1)) {
        PyErr_SetString(PyExc_ValueError, "res must be positive, k >= 1, and trim must be 0 or 1"); return nullptr;
    }
    PyArrayObject* h = as_grid(h_obj); if (!h) return nullptr;
    PyArrayObject* gx = as_grid(gx_obj); if (!gx) { Py_DECREF(h); return nullptr; }
    PyArrayObject* gy = as_grid(gy_obj); if (!gy) { Py_DECREF(h); Py_DECREF(gx); return nullptr; }
    npy_intp ny = PyArray_DIM(h, 0), nx = PyArray_DIM(h, 1);
    if (PyArray_DIM(gx, 0) != ny || PyArray_DIM(gx, 1) != nx || PyArray_DIM(gy, 0) != ny || PyArray_DIM(gy, 1) != nx) {
        Py_DECREF(h); Py_DECREF(gx); Py_DECREF(gy);
        PyErr_SetString(PyExc_ValueError, "h, gx, and gy must have matching shapes"); return nullptr;
    }
    const double *H = static_cast<const double*>(PyArray_DATA(h));
    const double *GX = static_cast<const double*>(PyArray_DATA(gx));
    const double *GY = static_cast<const double*>(PyArray_DATA(gy));
    npy_intp dims[2] = {ny, nx};
    auto* out = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE));
    if (!out) { Py_DECREF(h); Py_DECREF(gx); Py_DECREF(gy); return nullptr; }
    double* O = static_cast<double*>(PyArray_DATA(out));
    for (npy_intp y = 0; y < ny; ++y) for (npy_intp x = 0; x < nx; ++x) {
        size_t i = static_cast<size_t>(y * nx + x);
        if (!std::isfinite(H[i])) { O[i] = NAN_D; continue; }
        const double gxv = std::isnan(GX[i]) ? 0.0 : GX[i];
        const double gyv = std::isnan(GY[i]) ? 0.0 : GY[i];
        double lo1 = INFINITY, lo2 = INFINITY, hi1 = -INFINITY, hi2 = -INFINITY;
        int count = 0;
        for (int dy = -k; dy <= k; ++dy) for (int dx = -k; dx <= k; ++dx) {
            npy_intp yy = y + dy, xx = x + dx;
            if (yy < 0 || yy >= ny || xx < 0 || xx >= nx) continue;
            double z = H[yy * nx + xx];
            if (!std::isfinite(z)) continue;
            const double v = z - res * (gxv * dx + gyv * dy);
            if (!std::isfinite(v)) continue;
            ++count;
            lo2 = std::min(lo2, std::max(lo1, v));
            lo1 = std::min(lo1, v);
            hi2 = std::max(hi2, std::min(hi1, v));
            hi1 = std::max(hi1, v);
        }
        if (count < 2) O[i] = NAN_D;
        else if (trim == 1 && count >= 5) O[i] = hi2 - lo2;
        else O[i] = hi1 - lo1;
    }
    Py_DECREF(h); Py_DECREF(gx); Py_DECREF(gy);
    return reinterpret_cast<PyObject*>(out);
}

static PyMethodDef methods[] = {
    {"robust_gradient", robust_gradient, METH_VARARGS, "Median finite-difference gradients in a decimated window."},
    {"step_heights", step_heights, METH_VARARGS, "Slope-corrected height spread in a window (trim 0 or 1)."},
    {nullptr, nullptr, 0, nullptr}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_terrain_native", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__terrain_native() { import_array(); return PyModule_Create(&module); }
