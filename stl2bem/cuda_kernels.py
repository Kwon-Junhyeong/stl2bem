"""Double-layer matrix on the GPU in one CUDA kernel, one thread per (target, element) pair.

Same quantities as kernels._fill_rows (exact static part by the solid angle, dynamic part G - G0 with the triangle
rule, or the one-point centroid rule), computed in registers instead of (tile x N x 3) temporaries. The result is
written straight into the output with its own strides, so the rows of a column-major system matrix are filled in
place.
"""
from __future__ import annotations

import functools

import numpy as np

_SRC = r"""
#include <cupy/complex.cuh>
typedef REAL rt;
typedef complex<rt> cplx;

extern "C" __global__ void double_layer(
    const rt* __restrict__ x, const rt* __restrict__ v0, const rt* __restrict__ v1,
    const rt* __restrict__ v2, const rt* __restrict__ n2, const rt* __restrict__ nrm,
    const rt* __restrict__ cen, const rt* __restrict__ area, const rt* __restrict__ qp,
    const rt* __restrict__ qw, const int nq, const rt k, const long long T, const long long N,
    cplx* out, const long long st, const long long sj, const int centroid_rule, const int exclude_self)
{
    const long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= T * N) return;
    long long t, j;
    if (st == 1) { t = p % T; j = p / T; }             // consecutive threads write consecutive memory
    else         { j = p % N; t = p / N; }
    cplx* o = out + t * st + j * sj;
    if (exclude_self && t == j) { *o = cplx(0, 0); return; }

    const rt four_pi = (rt)12.566370614359172, two_pi = (rt)6.283185307179586;
    const rt xx = x[3 * t], xy = x[3 * t + 1], xz = x[3 * t + 2];
    const rt nx = nrm[3 * j], ny = nrm[3 * j + 1], nz = nrm[3 * j + 2];

    if (centroid_rule) {
        const rt Rx = xx - cen[3 * j], Ry = xy - cen[3 * j + 1], Rz = xz - cen[3 * j + 2];
        const rt r = SQRT(Rx * Rx + Ry * Ry + Rz * Rz);
        if (r > 0) {
            rt s, c;
            SINCOS(k * r, &s, &c);                      // e^{-jkr} = cos kr - j sin kr
            const cplx G = cplx(c, -s) / (four_pi * r);
            const rt Rn = Rx * nx + Ry * ny + Rz * nz;
            *o = G * cplx(-1 / r, -k) * (Rn / r * area[j]);
        } else {
            *o = cplx(0, 0);
        }
        return;
    }

    // static part: Omega / (4 pi) = atan2(a . (b x c), den) / (2 pi), a, b, c the vertices seen from x
    const rt ax = v0[3 * j] - xx, ay = v0[3 * j + 1] - xy, az = v0[3 * j + 2] - xz;
    const rt bx = v1[3 * j] - xx, by = v1[3 * j + 1] - xy, bz = v1[3 * j + 2] - xz;
    const rt cx = v2[3 * j] - xx, cy = v2[3 * j + 1] - xy, cz = v2[3 * j + 2] - xz;
    const rt la = SQRT(ax * ax + ay * ay + az * az);
    const rt lb = SQRT(bx * bx + by * by + bz * bz);
    const rt lc = SQRT(cx * cx + cy * cy + cz * cz);
    const rt trip = ax * n2[3 * j] + ay * n2[3 * j + 1] + az * n2[3 * j + 2];
    const rt den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (ax * cx + ay * cy + az * cz) * lb
                     + (bx * cx + by * cy + bz * cz) * la;
    const rt stat = ATAN2(trip, den) / two_pi;

    // dynamic part: sum_q w_q D(r_q) (R_q . n / r_q), D(r) = ((z - 1) e^z + 1) / (4 pi r^2), z = -jkr
    const rt c2 = (rt)0.5, c3 = (rt)(1.0 / 3.0), c4 = (rt)0.125, c5 = (rt)(1.0 / 30.0),
               c6 = (rt)(1.0 / 144.0);
    cplx dyn(0, 0);
    for (int q = 0; q < nq; ++q) {
        const rt* y = qp + 3 * ((long long)q * N + j);
        const rt Rx = xx - y[0], Ry = xy - y[1], Rz = xz - y[2];
        const rt r = SQRT(Rx * Rx + Ry * Ry + Rz * Rz);
        const rt Rn = Rx * nx + Ry * ny + Rz * nz;
        const rt kr = k * r;
        const cplx z(0, -kr);
        cplx num;
        if (kr < (rt)0.1) {
            num = z * z * (c2 + z * (c3 + z * (c4 + z * (c5 + z * c6))));
        } else {
            rt s, c;
            SINCOS(kr, &s, &c);
            num = (z - (rt)1) * cplx(c, -s) + (rt)1;
        }
        const rt rs = r > 0 ? r : (rt)1;
        dyn += qw[q] * num / (four_pi * rs * rs) * (Rn / rs);
    }
    *o = stat + dyn * area[j];
}
"""


@functools.lru_cache(maxsize=None)
def _kernel(real: str):
    import cupy as cp
    names = {"float": ("sqrtf", "sincosf", "atan2f"), "double": ("sqrt", "sincos", "atan2")}[real]
    src = (_SRC.replace("REAL", real).replace("SQRT", names[0]).replace("SINCOS", names[1])
           .replace("ATAN2", names[2]))
    return cp.RawKernel(src, "double_layer")


def supported(el, out) -> bool:
    """The kernel handles the pairs float32 / complex64 and float64 / complex128."""
    return (np.dtype(el.real_dtype), out.dtype) in ((np.dtype(np.float32), np.dtype(np.complex64)),
                                                     (np.dtype(np.float64), np.dtype(np.complex128)))


def double_layer_gpu(k: float, x, el, out, integration: str, exclude_self: bool):
    """Fill out (T, N), any strides, with M[t, j] for targets x (T, 3) and the elements el (kernels.Elements)."""
    import cupy as cp
    rdt = np.dtype(el.real_dtype)
    T, N = out.shape
    if T * N == 0:
        return out
    x = cp.ascontiguousarray(x, dtype=rdt)
    qw = cp.asarray(el.qw, dtype=rdt)
    st, sj = (s // out.itemsize for s in out.strides)
    threads = 256
    blocks = (T * N + threads - 1) // threads
    _kernel("float" if rdt == np.float32 else "double")(
        (blocks,), (threads,),
        (x, el.v0, el.v1, el.v2, el.n2, el.normals, el.centroids, el.areas, el.qp, qw, np.int32(len(el.qw)),
         rdt.type(k), np.int64(T), np.int64(N), out, np.int64(st), np.int64(sj),
         np.int32(integration == "centroid"), np.int32(bool(exclude_self))))
    return out
