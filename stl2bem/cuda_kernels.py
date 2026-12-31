"""CUDA kernels for boundary matrices, matrix-free products and point sources."""
from __future__ import annotations

import functools

import numpy as np

_HEADER = r"""
#include <cupy/complex.cuh>
typedef REAL rt;
typedef complex<rt> cplx;
typedef complex<STORAGE> stored;

__device__ __forceinline__ rt static_angle(rt trip, rt den, rt la, rt lb, rt lc)
{
    const rt eps = sizeof(rt) == sizeof(float) ? 1.1920928955078125e-7 : 2.220446049250313e-16;
    if (trip == 0 && den >= -(32 * eps) * la * lb * lc) return 0;
    return ATAN2(trip, den);
}

__device__ __forceinline__ rt quadrature_distance(rt x, rt y, rt z)
{
    const rt r2 = x * x + y * y + z * z;
    // A subnormal squared distance can flush to zero even for a normal displacement.
    if (sizeof(rt) == sizeof(float) && r2 < 1.17549435e-38f) {
        const rt scale = 18446744073709551616.0f;  // 2^64
        x *= scale; y *= scale; z *= scale;
        return SQRT(x * x + y * y + z * z) / scale;
    }
    return SQRT(r2);
}
"""

_EDGE_ANGLE = r"""
struct Ray {
    double3 d, err;
    double length;
};

__device__ __forceinline__ double ray_dot(double3 a, double3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__device__ __forceinline__ double diff_error(double a, double b, double d)
{
    const double t = d - a;
    return (a - (d - t)) - (b + t);
}

__device__ __forceinline__ Ray ray(double3 v, double3 x, double length)
{
    const double3 d = {v.x - x.x, v.y - x.y, v.z - x.z};
    const double3 e = {diff_error(v.x, x.x, d.x), diff_error(v.y, x.y, d.y),
                       diff_error(v.z, x.z, d.z)};
    return {d, e, length};
}

__device__ __forceinline__ double minor2(double a, double b, double c, double d)
{
    const double t = __dmul_rn(c, d);
    return __fma_rn(a, b, -t) - __fma_rn(c, d, -t);
}

__device__ __forceinline__ double3 ray_cross(double3 a, double3 b)
{
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}

__device__ __forceinline__ double3 ray_sine(Ray a, Ray b, double& factor)
{
    const double3 u = a.d, v = b.d;
    const double3 p = ray_cross(a.err, v), q = ray_cross(u, b.err);
    const double inv = 1. / (a.length*b.length);
    const double3 s = {(minor2(u.y, v.z, u.z, v.y) + (p.x + q.x))*inv,
                       (minor2(u.z, v.x, u.x, v.z) + (p.y + q.y))*inv,
                       (minor2(u.x, v.y, u.y, v.x) + (p.z + q.z))*inv};
    const double cosine = ray_dot(u, v)*inv;
    // Recover 1 + cos(theta) from sin(theta)^2 for nearly opposite rays.
    factor = cosine < 0. ? ray_dot(s, s)/(1. - cosine) : 1. + cosine;
    return s;
}

__device__ __forceinline__ double edge_angle(Ray a, Ray b, Ray c)
{
    double g, h;
    const double3 s = ray_sine(a, b, g), t = ray_sine(a, c, h);
    return atan2(ray_dot(a.d, ray_cross(s, t))/a.length + 0., ray_dot(s, t) + g*h);
}

__device__ __forceinline__ rt slender_angle(rt trip, rt den, rt la, rt lb, rt lc,
                                            double3 x, double3 va, double3 vb, double3 vc)
{
    if (trip == 0 || la == 0 || lb == 0 || lc == 0 ||
        fabs(den) + fabs(trip) >= ((rt)1.e-4*la)*(la + lb)*(la + lc))
        return static_angle(trip + (rt)0, den, la, lb, lc);
    const Ray a = ray(va, x, la), b = ray(vb, x, lb), c = ray(vc, x, lc);
    const double bc = ray_dot(b.d, c.d)*a.length, ca = ray_dot(c.d, a.d)*b.length;
    const double ab = ray_dot(a.d, b.d)*c.length;
    // Keep the closest two rays together and preserve the orientation.
    if (bc >= ca && bc >= ab) return edge_angle(a, b, c);
    if (ca >= ab) return edge_angle(b, c, a);
    return edge_angle(c, a, b);
}
"""

_ANGLE = "static_angle(trip, den, la, lb, lc)"


def _slender_source(source, vertices):
    """Use the original coordinates for compensated vertex differences."""
    angle = "slender_angle(trip, den, la, lb, lc, {xx, xy, xz}, " + vertices + ")"
    return source.replace(_HEADER, _HEADER + _EDGE_ANGLE).replace(_ANGLE, angle)


_SRC = _HEADER + r"""
extern "C" __global__ void double_layer(
    const rt* __restrict__ x, const rt* __restrict__ v0, const rt* __restrict__ v1,
    const rt* __restrict__ v2, const rt* __restrict__ n2, const rt* __restrict__ nrm,
    const rt* __restrict__ cen, const rt* __restrict__ area, const rt* __restrict__ qp,
    const rt* __restrict__ qw, const int nq, const rt k, const long long T, const long long N,
    stored* out, const long long st, const long long sj,
    const int centroid_rule, const int exclude_self)
{
    const long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= T * N) return;
    long long t, j;
    if (st == 1) { t = p % T; j = p / T; }  // adjacent threads write adjacent entries
    else         { j = p % N; t = p / N; }
    stored* o = out + t * st + j * sj;
    if (exclude_self && t == j) { *o = stored(0, 0); return; }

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
            *o = stored(G * cplx(-1 / r, -k) * (Rn / r * area[j]));
        } else {
            *o = stored(0, 0);
        }
        return;
    }

    // a, b and c run from x to the vertices.
    // Static part: Omega / (4 pi) = atan2(a . (b x c), den) / (2 pi).
    const rt ax = v0[3 * j] - xx, ay = v0[3 * j + 1] - xy, az = v0[3 * j + 2] - xz;
    const rt bx = v1[3 * j] - xx, by = v1[3 * j + 1] - xy, bz = v1[3 * j + 2] - xz;
    const rt cx = v2[3 * j] - xx, cy = v2[3 * j + 1] - xy, cz = v2[3 * j + 2] - xz;
    const rt la = SQRT(ax * ax + ay * ay + az * az);
    const rt lb = SQRT(bx * bx + by * by + bz * bz);
    const rt lc = SQRT(cx * cx + cy * cy + cz * cz);
    const rt trip = ax * n2[3 * j] + ay * n2[3 * j + 1] + az * n2[3 * j + 2];
    const rt den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc
                     + (ax * cx + ay * cy + az * cz) * lb
                     + (bx * cx + by * cy + bz * cz) * la;
    const rt stat = """ + _ANGLE + r""" / two_pi;

    // Dynamic part: sum_q w_q D(r_q) (R_q . n / r_q).
    // D(r) = ((z - 1) e^z + 1) / (4 pi r^2), z = -jkr.
    const rt c2 = (rt)0.5, c3 = (rt)(1.0 / 3.0), c4 = (rt)0.125, c5 = (rt)(1.0 / 30.0),
               c6 = (rt)(1.0 / 144.0);
    cplx dyn(0, 0);
    for (int q = 0; q < nq; ++q) {
        const rt* y = qp + 3 * ((long long)q * N + j);
        const rt Rx = xx - y[0], Ry = xy - y[1], Rz = xz - y[2];
        const rt r = quadrature_distance(Rx, Ry, Rz);
        const rt Rn = Rx * nx + Ry * ny + Rz * nz;
        const rt kr = k * r;
        const cplx z(0, -kr);
        cplx num;
        rt divisor;
        if (kr < (rt)0.1) {
            num = -(k * k) * (c2 + z * (c3 + z * (c4 + z * (c5 + z * c6))));
            divisor = four_pi;
        } else {
            rt s, c;
            SINCOS(kr, &s, &c);
            num = (z - (rt)1) * cplx(c, -s) + (rt)1;
            divisor = four_pi * r * r;
        }
        const rt rs = r > 0 ? r : (rt)1;
        dyn += qw[q] * num / divisor * (Rn / rs);
    }
    *o = stored(stat + dyn * area[j]);
}
"""


@functools.lru_cache(maxsize=None)
def _kernel(real: str, storage: str, slender=False):
    """Compiled kernel of the double-layer matrix for the real type "float" or "double"."""
    import cupy as cp
    names = {"float": ("sqrtf", "sincosf", "atan2f"), "double": ("sqrt", "sincos", "atan2")}[real]
    src = _SRC
    if slender:
        src = _slender_source(src, "{v0[3*j], v0[3*j+1], v0[3*j+2]}, "
                              "{v1[3*j], v1[3*j+1], v1[3*j+2]}, "
                              "{v2[3*j], v2[3*j+1], v2[3*j+2]}")
    src = (src.replace("REAL", real).replace("SQRT", names[0]).replace("SINCOS", names[1])
           .replace("ATAN2", names[2]).replace("STORAGE", storage))
    return cp.RawKernel(src, "double_layer")


_POINT_SOURCES = r"""
#include <cupy/complex.cuh>
typedef complex<STORAGE> stored;
extern "C" __global__ void point_sources(
    const double* x, const double* src, const double* normals, const double* radius,
    const long long n, const long long width, const double k, const int derivative, stored* out)
{
    const long long entry = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (entry >= n * width) return;
    const long long i = 3 * (entry / width), j = entry % width;
    const double x0 = x[i], x1 = x[i+1], x2 = x[i+2];
    const double s0 = src[3*j], s1 = src[3*j+1], s2 = src[3*j+2];
    const double u = x0 - s0, v = x1 - s1, w = x2 - s2;
    const double r = sqrt(u*u + v*v + w*w), r0 = radius[j];
    // Rationalize r - r0 to retain phase for distant sources.
    const double xx = x0*x0 + x1*x1 + x2*x2, xs = x0*s0 + x1*s1 + x2*s2;
    const double dr = (xx - 2*xs) / (r + r0);
    double sn, cs;
    sincos(-k * dr, &sn, &cs);
    double re = cs, im = sn;
    if (derivative) {
        const double proj = (u*normals[i] + v*normals[i+1] + w*normals[i+2]) / r;
        const double a = 1 - proj, b = (proj/r) / k;
        re = a*cs - b*sn;
        im = a*sn + b*cs;
    }
    out[entry] = stored((r0/r)*re, (r0/r)*im);
}
"""


@functools.lru_cache(maxsize=None)
def _source_kernel(storage):
    import cupy as cp
    return cp.RawKernel(_POINT_SOURCES.replace("STORAGE", storage), "point_sources")


def point_sources_gpu(k, sources, points, cdtype, normals):
    """Evaluate one source and target pair per thread, with double precision phases."""
    import cupy as cp

    if np.dtype(cdtype) not in (np.complex64, np.complex128):
        raise ValueError("point-source output requires complex64 or complex128")

    def vectors(a):
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError("expected three coordinates per vector")
        return cp.ascontiguousarray(a, dtype=cp.float64)

    x, s = vectors(points), vectors(sources)
    n, width = len(x), len(s)
    derivative = normals is not None and k != 0
    normal = vectors(normals) if derivative else x
    if len(normal) != n:
        raise ValueError("expected one normal per point")
    result = cp.empty((n, width), dtype=cdtype)
    if not result.size:
        return result
    radius = cp.sqrt((s * s).sum(axis=1))
    storage = "double" if result.dtype == np.complex128 else "float"
    threads = 128
    blocks = (result.size + threads - 1) // threads
    _source_kernel(storage)((blocks,), (threads,),
                            (x, s, normal, radius, np.int64(n), np.int64(width),
                             np.float64(k), np.int32(derivative), result))
    return result


def supported(el, out) -> bool:
    """Coordinates can have higher precision than matrix entries and products."""
    return (np.dtype(el.real_dtype), out.dtype) in (
        (np.dtype(np.float32), np.dtype(np.complex64)),
        (np.dtype(np.float64), np.dtype(np.complex64)),
        (np.dtype(np.float64), np.dtype(np.complex128)))


def double_layer_gpu(k: float, x, el, out, integration: str, exclude_self: bool):
    """Fill `out` with the double-layer matrix on the GPU.

    `out` (T, N), of any strides, receives M[t, j] for the targets `x` (T, 3) and the elements
    `el` (``kernels.Elements``). The arguments are those of ``kernels.double_layer``.
    """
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
    if not supported(el, out):
        raise ValueError("unsupported coordinate and matrix types for the GPU")
    storage = "float" if out.dtype == np.complex64 else "double"
    slender = el._guard_angles and integration != "centroid"
    _kernel("float" if rdt == np.float32 else "double", storage, slender)(
        (blocks,), (threads,),
        (x, el.v0, el.v1, el.v2, el.n2, el.normals, el.centroids, el.areas, el.qp, qw,
         np.int32(len(el.qw)), rdt.type(k), np.int64(T), np.int64(N), out, np.int64(st),
         np.int64(sj),
         np.int32(integration == "centroid"), np.int32(bool(exclude_self))))
    return out


_HYPERSINGULAR = _HEADER + r"""
struct vec3 {
    rt x, y, z;
};

__device__ __forceinline__ vec3 load3(const rt* a, long long i)
{
    return {a[3*i], a[3*i+1], a[3*i+2]};
}

__device__ __forceinline__ vec3 diff(vec3 a, vec3 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ __forceinline__ rt dot3(vec3 a, vec3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__device__ __forceinline__ rt edge_flux(vec3 a, vec3 b, rt la, rt lb, vec3 n)
{
    const vec3 cross = {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
    const rt ll = la * lb, ab = dot3(a, b);
    // Avoid cancellation when the target is close to the line of the edge.
    const rt den = ab < 0 ? dot3(cross, cross) / (ll - ab) : ll + ab;
    return dot3(cross, n) * (la + lb) / (ll * den);
}

extern "C" __global__ void hypersingular(
    const rt* __restrict__ x, const rt* __restrict__ normal, const rt* __restrict__ area,
    const rt* __restrict__ v0, const rt* __restrict__ v1, const rt* __restrict__ v2,
    const rt* __restrict__ qp, const rt* __restrict__ qw, const stored* __restrict__ diagonal,
    const rt k, const long long n, stored* out, const long long si, const long long sj,
    const int add, const stored* alpha)
{
    const long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n * n) return;
    const long long i = si == 1 ? p % n : p / n;
    const long long j = si == 1 ? p / n : p % n;
    stored* entry = out + i * si + j * sj;
    stored value;
    if (i == j) {
        value = diagonal[i];
    } else {
        const vec3 pos = load3(x, i), nx = load3(normal, i), ny = load3(normal, j);
        const vec3 a = diff(load3(v0, j), pos), b = diff(load3(v1, j), pos);
        const vec3 c = diff(load3(v2, j), pos);
        const rt la = SQRT(dot3(a, a)), lb = SQRT(dot3(b, b)), lc = SQRT(dot3(c, c));
        const rt stat = edge_flux(a, b, la, lb, nx) + edge_flux(b, c, lb, lc, nx)
                      + edge_flux(c, a, lc, la, nx);
        const rt proj = dot3(nx, ny);
        rt re = 0, im = 0;
        #pragma unroll 1
        for (int q = 0; q < 7; ++q) {
            const vec3 d = diff(pos, load3(qp, q*n + j));
            const rt r = quadrature_distance(d.x, d.y, d.z);
            if (r == 0) continue;
            const rt inv = (rt)1 / r;
            const rt orient = (dot3(d, nx) * inv) * (dot3(d, ny) * inv);
            const rt t = k*r, u = t*t;
            if (t < (rt)0.1) {
                // Factor k^2/r out of both kernels before evaluating the series.
                const rt br = -((rt).5 - u*((rt).125 - u/(rt)144));
                const rt bi = t*((rt)(1./3.) - u/(rt)30);
                const rt ar = -((rt).5 + u*((rt).125 - u/(rt)48));
                const rt ai = u*t/(rt)15;
                const rt scale = qw[q]*k*k*inv;
                re += scale * (br*proj - ar*orient);
                im += scale * (bi*proj - ai*orient);
            } else {
                rt s, co;
                SINCOS(t, &s, &co);
                const rt f = proj - 3*orient;
                const rt scale = qw[q]*inv*inv*inv;
                re += scale * (((rt)1 - co - t*s)*f - u*co*orient);
                im += scale * ((s - t*co)*f + u*s*orient);
            }
        }
        const rt inv4pi = (rt)0.07957747154594767;
        value = stored(inv4pi * (stat + area[j]*re), inv4pi * area[j]*im);
    }
    if (add) *entry += alpha[i] * value;
    else *entry = value;
}
"""


@functools.lru_cache(maxsize=None)
def _hyper_kernel(real, storage):
    import cupy as cp

    suffix = "f" if real == "float" else ""
    src = (_HYPERSINGULAR.replace("REAL", real).replace("STORAGE", storage)
           .replace("SQRT", "sqrt" + suffix).replace("SINCOS", "sincos" + suffix)
           .replace("ATAN2", "atan2" + suffix))
    return cp.RawKernel(src, "hypersingular")


def hypersingular_gpu(out, k, el, alpha, qp, weights, diagonal):
    """Write the normal derivative or accumulate its contribution to the system."""
    import cupy as cp

    real = np.dtype(el.real_dtype)
    storage = "float" if out.dtype == np.complex64 else "double"
    si, sj = (s // out.itemsize for s in out.strides)
    factor = diagonal
    if alpha is not None:
        values = cp.asarray(alpha, dtype=out.dtype)
        factor = cp.ascontiguousarray(cp.broadcast_to(values, (el.n,)))
    threads = 128
    blocks = (el.n * el.n + threads - 1) // threads
    _hyper_kernel("float" if real == np.float32 else "double", storage)(
        (blocks,), (threads,),
        (el.centroids, el.normals, el.areas, el.v0, el.v1, el.v2, qp,
         cp.asarray(weights, dtype=real), diagonal, real.type(k), np.int64(el.n),
         out, np.int64(si), np.int64(sj), np.int32(alpha is not None), factor))


# Matrix-free products (iterative solver). The entries of the kernel above are evaluated again on
# the fly and accumulated into the product, so the matrix is never stored:
#   forward  Y[t, c] = sum_j A[t, j] X[j, c]          one thread per target t, looping over the
#                                                     elements j;
#   adjoint  Z[j, c] = sum_t conj(A[t, j]) Y[t, c]    one thread per element j, looping over the
#                                                     targets t,
# with A[t, j] = M[t, j], except A[t, t] = diag for the first n_self targets (the element centroids
# of the CBIE rows: the self term of a flat element is zero, plus the 1/2 of the jump). Each thread
# sums its loop in chunks of INNER terms for up to KC columns at once. With this two-level summation
# the rounding error of single precision grows with the chunk length and the number of chunks, not
# with N. The loop range is split over gridDim.y blocks, whose partial sums (S, rows, KC) are added
# afterwards. Memory: O((rows + N) * columns), never O(N^2).
_MF_SRC = _HEADER + r"""
struct Elem {
    rt v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z;   // vertices
    rt mx, my, mz;                                    // 2 * area * normal
    rt nx, ny, nz;                                    // unit normal
    rt cx, cy, cz;                                    // centroid
    rt area;
    rt q[3 * NQ];                                     // quadrature points
};

__device__ __forceinline__ void load_elem(
    Elem& e, const rt* __restrict__ v0, const rt* __restrict__ v1,
    const rt* __restrict__ v2, const rt* __restrict__ n2,
    const rt* __restrict__ nrm, const rt* __restrict__ cen,
    const rt* __restrict__ area, const rt* __restrict__ qp, const long long j, const long long N)
{
    e.v0x = v0[3 * j]; e.v0y = v0[3 * j + 1]; e.v0z = v0[3 * j + 2];
    e.v1x = v1[3 * j]; e.v1y = v1[3 * j + 1]; e.v1z = v1[3 * j + 2];
    e.v2x = v2[3 * j]; e.v2y = v2[3 * j + 1]; e.v2z = v2[3 * j + 2];
    e.mx = n2[3 * j]; e.my = n2[3 * j + 1]; e.mz = n2[3 * j + 2];
    e.nx = nrm[3 * j]; e.ny = nrm[3 * j + 1]; e.nz = nrm[3 * j + 2];
    e.cx = cen[3 * j]; e.cy = cen[3 * j + 1]; e.cz = cen[3 * j + 2];
    e.area = area[j];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const rt* y = qp + 3 * ((long long)q * N + j);
        e.q[3 * q] = y[0]; e.q[3 * q + 1] = y[1]; e.q[3 * q + 2] = y[2];
    }
}

// M[t, j] for the point (xx, xy, xz) and element e: the formula of the assembly kernel double_layer
__device__ __forceinline__ cplx entry(const rt xx, const rt xy, const rt xz, const Elem& e,
                                      const rt* __restrict__ qw, const rt k)
{
    const rt four_pi = (rt)12.566370614359172;
#if CENTROID
    const rt Rx = xx - e.cx, Ry = xy - e.cy, Rz = xz - e.cz;
    const rt r = SQRT(Rx * Rx + Ry * Ry + Rz * Rz);
    if (r > 0) {
        rt s, c;
        SINCOS(k * r, &s, &c);
        const cplx G = cplx(c, -s) / (four_pi * r);
        const rt Rn = Rx * e.nx + Ry * e.ny + Rz * e.nz;
        return G * cplx(-1 / r, -k) * (Rn / r * e.area);
    }
    return cplx(0, 0);
#else
    const rt two_pi = (rt)6.283185307179586;
    const rt ax = e.v0x - xx, ay = e.v0y - xy, az = e.v0z - xz;
    const rt bx = e.v1x - xx, by = e.v1y - xy, bz = e.v1z - xz;
    const rt cx = e.v2x - xx, cy = e.v2y - xy, cz = e.v2z - xz;
    const rt la = SQRT(ax * ax + ay * ay + az * az);
    const rt lb = SQRT(bx * bx + by * by + bz * bz);
    const rt lc = SQRT(cx * cx + cy * cy + cz * cz);
    const rt trip = ax * e.mx + ay * e.my + az * e.mz;
    const rt den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc
                     + (ax * cx + ay * cy + az * cz) * lb
                     + (bx * cx + by * cy + bz * cz) * la;
    const rt stat = """ + _ANGLE + r""" / two_pi;
    const rt c2 = (rt)0.5, c3 = (rt)(1.0 / 3.0), c4 = (rt)0.125, c5 = (rt)(1.0 / 30.0),
               c6 = (rt)(1.0 / 144.0);
    cplx dyn(0, 0);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const rt Rx = xx - e.q[3 * q], Ry = xy - e.q[3 * q + 1], Rz = xz - e.q[3 * q + 2];
        const rt r = quadrature_distance(Rx, Ry, Rz);
        const rt Rn = Rx * e.nx + Ry * e.ny + Rz * e.nz;
        const rt kr = k * r;
        const cplx z(0, -kr);
        cplx num;
        rt divisor;
        if (kr < (rt)0.1) {
            num = -(k * k) * (c2 + z * (c3 + z * (c4 + z * (c5 + z * c6))));
            divisor = four_pi;
        } else {
            rt s, c;
            SINCOS(kr, &s, &c);
            num = (z - (rt)1) * cplx(c, -s) + (rt)1;
            divisor = four_pi * r * r;
        }
        const rt rs = r > 0 ? r : (rt)1;
        dyn += qw[q] * num / divisor * (Rn / rs);
    }
    return stat + dyn * e.area;
#endif
}

#if IMPEDANCE
// Edge contribution to the integral of 1/r. The signed distance is measured
// in the triangle plane along the outward conormal of the oriented edge.
__device__ __forceinline__ rt edge_term(rt ax, rt ay, rt az, rt bx, rt by, rt bz,
                                         const Elem& e, rt height)
{
    rt u = bx - ax, v = by - ay, w = bz - az;
    const rt len = SQRT(u*u + v*v + w*w);
    u /= len; v /= len; w /= len;
    const rt s = ax*(v*e.nz - w*e.ny) + ay*(w*e.nx - u*e.nz) + az*(u*e.ny - v*e.nx);
    const rt radius = hypot(s, height);
    if (radius == 0) return 0;
    return s * (asinh((bx*u + by*v + bz*w)/radius) - asinh((ax*u + ay*v + az*w)/radius));
}

__device__ __forceinline__ rt triangle_static(const Elem& e, rt x, rt y, rt z)
{
    const rt ax = e.v0x-x, ay = e.v0y-y, az = e.v0z-z;
    const rt bx = e.v1x-x, by = e.v1y-y, bz = e.v1z-z;
    const rt cx = e.v2x-x, cy = e.v2y-y, cz = e.v2z-z;
    const rt la = SQRT(ax*ax + ay*ay + az*az);
    const rt lb = SQRT(bx*bx + by*by + bz*bz);
    const rt lc = SQRT(cx*cx + cy*cy + cz*cz);
    const rt den = la*lb*lc + (ax*bx + ay*by + az*bz)*lc
                   + (ax*cx + ay*cy + az*cz)*lb + (bx*cx + by*cy + bz*cz)*la;
    const rt h = fabs(ax*e.nx + ay*e.ny + az*e.nz);
    const rt trip = fabs(ax*e.mx + ay*e.my + az*e.mz);
    return edge_term(ax,ay,az,bx,by,bz,e,h) + edge_term(bx,by,bz,cx,cy,cz,e,h)
           + edge_term(cx,cy,cz,ax,ay,az,e,h) - 2*h*ATAN2(trip, den);
}

__device__ __forceinline__ cplx single_layer(rt x, rt y, rt z, const Elem& e,
                                              const rt* qw, rt k, rt cutoff2)
{
    const rt dx = x-e.cx, dy = y-e.cy, dz = z-e.cz;
    const bool close = dx*dx + dy*dy + dz*dz <= cutoff2;
    cplx val(0, 0);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const rt a = x-e.q[3*q], b = y-e.q[3*q+1], c = z-e.q[3*q+2];
        const rt r = SQRT(a*a + b*b + c*c);
        rt sn, cs;
        SINCOS(k*r, &sn, &cs);
        // cos(kr)-1 loses its significant digits at a nearly coincident point.
        if (close) cs = cs > 0 ? -sn*sn / ((rt)1 + cs) : cs - (rt)1;
        val += qw[q] * (r == 0 ? cplx(0, -k) : cplx(cs, -sn)/r);
    }
    val *= e.area;
    if (close) val += triangle_static(e, x, y, z);
    return val / (rt)12.566370614359172;
}

// Add V diag(d) to a strided matrix, or return selected entries of V for the ILU.
extern "C" __global__ void sl_entries(
    const rt* x, const rt* v0, const rt* v1, const rt* v2, const rt* n2, const rt* nrm,
    const rt* cen, const rt* area, const rt* qp, const rt* qw, const rt k, const long long N,
    const rt* cutoff2, const cplx* d, const long long* rows, const long long* cols,
    const long long count, const long long T, const long long st, const long long sj, stored* out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    const long long j = cols ? cols[i] : (st == 1 ? i / T : i % N);
    if (d && d[j] == cplx(0, 0)) return;
    const long long t = rows ? rows[i] : (st == 1 ? i % T : i / N);
    Elem e;
    load_elem(e, v0, v1, v2, n2, nrm, cen, area, qp, j, N);
    const cplx v = single_layer(x[3*t], x[3*t+1], x[3*t+2], e, qw, k, cutoff2[j]);
    if (d) out[t*st + j*sj] += stored(d[j]*v);
    else out[i] = stored(v);
}
#define MATERIAL_ARGS , const rt* cutoff2, const cplx* d
#else
#define MATERIAL_ARGS
#endif

extern "C" __global__ void dl_matvec(
    const rt* __restrict__ x, const long long T, const long long n_self, const rt diag,
    const rt* __restrict__ v0, const rt* __restrict__ v1, const rt* __restrict__ v2,
    const rt* __restrict__ n2, const rt* __restrict__ nrm, const rt* __restrict__ cen,
    const rt* __restrict__ area, const rt* __restrict__ qp, const rt* __restrict__ qw, const rt k,
    const long long N, const stored* __restrict__ X, const int columns, const long long per,
    const long long stride, stored* __restrict__ part MATERIAL_ARGS)
{
    const int kc = FIXED_COLUMNS ? KC : columns;
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= T) return;
    const long long j0 = per * blockIdx.y, j1 = min(N, j0 + per);
    const rt xx = x[3 * t], xy = x[3 * t + 1], xz = x[3 * t + 2];
    stored acc[KC];
#pragma unroll
    for (int c = 0; c < KC; ++c) acc[c] = stored(0, 0);
    Elem e;
    for (long long jb = j0; jb < j1; jb += INNER) {
        const long long je = min(j1, jb + INNER);
        stored sub[KC];
#pragma unroll
        for (int c = 0; c < KC; ++c) sub[c] = stored(0, 0);
        for (long long j = jb; j < je; ++j) {
            cplx a;
            if (t < n_self && t == j) {
                a = cplx(diag, 0);
            } else {
                load_elem(e, v0, v1, v2, n2, nrm, cen, area, qp, j, N);
                a = entry(xx, xy, xz, e, qw, k);
            }
#if IMPEDANCE
            if (d[j] != cplx(0, 0)) {
                if (t < n_self && t == j)
                    load_elem(e, v0, v1, v2, n2, nrm, cen, area, qp, j, N);
                a += d[j] * single_layer(xx, xy, xz, e, qw, k, cutoff2[j]);
            }
#endif
            const stored* xj = X + j * kc;
#pragma unroll
            for (int c = 0; c < KC; ++c)
                if (c < kc) sub[c] += stored(a) * xj[c];
        }
#pragma unroll
        for (int c = 0; c < KC; ++c) acc[c] += sub[c];
    }
    stored* o = part + ((long long)blockIdx.y * T + t) * stride;
#pragma unroll
    for (int c = 0; c < KC; ++c)
        if (c < kc) o[c] = acc[c];
}

extern "C" __global__ void dl_rmatvec(
    const rt* __restrict__ x, const long long T, const long long n_self, const rt diag,
    const rt* __restrict__ v0, const rt* __restrict__ v1, const rt* __restrict__ v2,
    const rt* __restrict__ n2, const rt* __restrict__ nrm, const rt* __restrict__ cen,
    const rt* __restrict__ area, const rt* __restrict__ qp, const rt* __restrict__ qw, const rt k,
    const long long N, const stored* __restrict__ Y, const int columns, const long long per,
    const long long stride, stored* __restrict__ part MATERIAL_ARGS)
{
    const int kc = FIXED_COLUMNS ? KC : columns;
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= N) return;
    const long long t0 = per * blockIdx.y, t1 = min(T, t0 + per);
    Elem e;
    load_elem(e, v0, v1, v2, n2, nrm, cen, area, qp, j, N);
    stored acc[KC];
#pragma unroll
    for (int c = 0; c < KC; ++c) acc[c] = stored(0, 0);
    for (long long tb = t0; tb < t1; tb += INNER) {
        const long long te = min(t1, tb + INNER);
        stored sub[KC];
#pragma unroll
        for (int c = 0; c < KC; ++c) sub[c] = stored(0, 0);
        for (long long t = tb; t < te; ++t) {
            cplx a = (t < n_self && t == j) ? cplx(diag, 0)
                     : entry(x[3 * t], x[3 * t + 1], x[3 * t + 2], e, qw, k);
#if IMPEDANCE
            if (d[j] != cplx(0, 0))
                a += d[j] * single_layer(x[3*t], x[3*t+1], x[3*t+2], e, qw, k, cutoff2[j]);
#endif
            a = conj(a);
            const stored* yt = Y + t * kc;
#pragma unroll
            for (int c = 0; c < KC; ++c)
                if (c < kc) sub[c] += stored(a) * yt[c];
        }
#pragma unroll
        for (int c = 0; c < KC; ++c) acc[c] += sub[c];
    }
    stored* o = part + ((long long)blockIdx.y * N + j) * stride;
#pragma unroll
    for (int c = 0; c < KC; ++c)
        if (c < kc) o[c] = acc[c];
}
"""

_NEAR_PRODUCT = r"""
extern "C" __global__ void near_product(
        const INDEX* __restrict__ offsets, const INDEX* __restrict__ indices,
        const VALUE* __restrict__ weights, const PAIR* __restrict__ x, PAIR* __restrict__ y,
        long long rows, int columns, long long sx, long long sy, int width) {
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int column = blockIdx.y * width + lane % width;
    REAL re = 0, im = 0;
    if (column < columns) {
        const long long end = offsets[row + 1];
        for (long long j = (long long)offsets[row] + lane / width; j < end; j += 32 / width) {
            const REAL w = weights[j];
            const PAIR v = x[indices[j] * sx + column * sy];
            re += w * v.x;
            im += w * v.y;
        }
    }
    for (int d = 16; d >= width; d /= 2) {
        re += __shfl_down_sync(0xffffffff, re, d);
        im += __shfl_down_sync(0xffffffff, im, d);
    }
    if (lane < width && column < columns) {
        const PAIR value = {re, im};
        y[row * columns + column] = value;
    }
}
"""


@functools.lru_cache(maxsize=None)
def _near_product_kernel(index, value, real):
    import cupy as cp
    source = _NEAR_PRODUCT.replace("INDEX", index).replace("VALUE", value)
    source = source.replace("PAIR", real + "2").replace("REAL", real)
    return cp.RawKernel(source, "near_product")


def near_product(matrix, x):
    """Apply a real CSR correction to complex columns in a fixed order per row."""
    import cupy as cp
    offsets, indices, weights = matrix
    if (x.ndim != 2 or x.dtype not in (np.complex64, np.complex128)
            or any(s % x.itemsize for s in x.strides)
            or offsets.dtype not in (np.int32, np.int64) or indices.dtype != offsets.dtype
            or weights.dtype not in (np.float32, np.float64) or weights.shape != indices.shape
            or any(a.ndim != 1 or not a.flags.c_contiguous for a in matrix)):
        raise ValueError("invalid CSR arrays or complex columns for the near correction")
    rows, columns = len(offsets) - 1, x.shape[1]
    out = cp.empty((rows, columns), dtype=x.dtype)
    if not out.size:
        return out
    index = "int" if offsets.dtype == np.int32 else "long long"
    value = "float" if weights.dtype == np.float32 else "double"
    real = "float" if x.dtype == np.complex64 else "double"
    kernel = _near_product_kernel(index, value, real)
    width = min(32, 1 << (columns - 1).bit_length())
    blocks = ((rows + 3) // 4, (columns + width - 1) // width)
    strides = tuple(np.int64(s // x.itemsize) for s in x.strides)
    kernel(blocks, (128,), (*matrix, x, out, np.int64(rows), np.int32(columns),
                            *strides, np.int32(width)))
    return out


def lsqr_layout(n, columns, budget_mb):
    """Return the row count and workspace in bytes for paired LSQR products."""
    # Reserve a partial product and space for the recurrence and conjugated inputs.
    fixed, per_row = n * columns + columns, n + 2 * columns + 2
    rows = min(1024, (int(budget_mb * 2**20 // 16) - fixed) // per_row)
    if n < 1280 or rows < (512 if n < 4096 else 256):
        return 0, 0
    rows = rows // 128 * 128
    return rows, 16 * (fixed + rows * per_row)


def lsqr_products(k, targets, el, x, previous, scale, weight, corrections, tile):
    """Apply each block to x and use it again for the adjoint product."""
    import cupy as cp
    n, m = el.n, len(targets)
    if (x.ndim != 2 or x.shape[0] != n or targets.shape != (m, 3) or m < n
            or tile <= 0 or el.real_dtype != np.float64 or x.dtype != np.complex128):
        raise ValueError("invalid dimensions or precision for GPU LSQR products")
    columns = x.shape[1]
    if previous is not None and (previous.shape != (m, columns) or np.shape(scale) != (columns,)):
        raise ValueError("invalid LSQR recurrence dimensions")
    u = cp.empty((m, columns), dtype=x.dtype)
    h = cp.zeros_like(x, order="C")
    if corrections:
        u.fill(0)
        for part, correction in corrections:
            if not correction.host.nnz:
                continue
            u[part] = correction.apply(x, False)
            u[part] *= k**2
    if previous is not None:
        scale = cp.asarray(scale)
    data = cp.empty((tile, n), dtype=x.dtype)
    for i in range(0, m, tile):
        j = min(m, i + tile)
        block = data[:j - i]
        double_layer_gpu(k, targets[i:j], el, block, "analytic", False)
        if i < n:
            idx = cp.arange(min(j, n) - i)
            block[idx, i + idx] = .5
        y = u[i:j]
        if corrections:
            y += block @ x
        else:
            cp.matmul(block, x, out=y)
        if weight != 1. and j > n:
            y[max(0, n - i):] *= weight
        if previous is not None:
            y -= previous[i:j] * scale
        z = y.conj()
        if weight != 1. and j > n:
            z[max(0, n - i):] *= weight
        h += block.T @ z
        del z, block
    del data
    cp.conjugate(h, out=h)
    if corrections:
        for part, correction in corrections:
            if not correction.host.nnz:
                continue
            y = u[part]
            if weight != 1. and part.start == n:
                y = weight * y
            change = correction.apply(y, True)
            change *= k**2
            h += change
            del change
    return u, h


# columns per pass of the generic product kernels (registers: two accumulators per column)
MF_COLUMNS = 16
# terms per chunk of the two-level summation
_MF_INNER = 64
_MF_THREADS = 128


def fixed_product_width(columns, itemsize, integration, dyn_quad):
    """Return the fixed width of a single pass, or None for generic passes."""
    if itemsize == 8 and integration == "analytic" and dyn_quad == 1:
        if columns in (8, 9, 16, 17):
            return columns
    return None


def product_passes(columns, itemsize, integration, dyn_quad):
    """Number of passes needed to cover the active columns."""
    width = fixed_product_width(17, itemsize, integration, dyn_quad) or MF_COLUMNS
    return (columns + width - 1) // width


def _product_blocks(columns, itemsize, integration, dyn_quad):
    """Yield the width and specialization of each consecutive block."""
    passes = product_passes(columns, itemsize, integration, dyn_quad)
    wide = max(0, columns - passes * MF_COLUMNS)
    tail = columns - (passes - 1) * MF_COLUMNS
    if 9 < tail < MF_COLUMNS and tail - 9 < passes:
        # Moving one column to each of several earlier blocks can leave a fixed tail.
        if fixed_product_width(17, itemsize, integration, dyn_quad):
            wide = tail - 9
    for i in range(passes):
        width = min(columns, MF_COLUMNS + (i < wide))
        fixed = fixed_product_width(width, itemsize, integration, dyn_quad)
        yield width, fixed is not None
        columns -= width


@functools.lru_cache(maxsize=None)
def _mf_kernels(real: str, storage: str, nq: int, centroid: bool, kc: int, fixed: bool,
                impedance=False, slender=False):
    """Compiled forward and adjoint product kernels for one real type, rule and column count."""
    import cupy as cp
    names = {"float": ("sqrtf", "sincosf", "atan2f"), "double": ("sqrt", "sincos", "atan2")}[real]
    src = _MF_SRC
    if slender:
        src = _slender_source(src, "{e.v0x, e.v0y, e.v0z}, {e.v1x, e.v1y, e.v1z}, "
                              "{e.v2x, e.v2y, e.v2z}")
    src = (src.replace("REAL", real).replace("SQRT", names[0]).replace("SINCOS", names[1])
           .replace("ATAN2", names[2]).replace("STORAGE", storage))
    defs = (f"#define NQ {nq}\n#define KC {kc}\n#define INNER {_MF_INNER}\n"
            f"#define CENTROID {int(centroid)}\n#define FIXED_COLUMNS {int(fixed)}\n"
            f"#define IMPEDANCE {int(impedance)}\n")
    mod = cp.RawModule(code=defs + src)
    kernels = mod.get_function("dl_matvec"), mod.get_function("dl_rmatvec")
    return kernels + (mod.get_function("sl_entries"),) if impedance else kernels


def _cutoff2(el):
    """Squared distance for switching to the static integral on the GPU."""
    import cupy as cp
    if not hasattr(el, "_sl_cutoff2"):
        distances = [cp.sum((v - el.centroids)**2, axis=1) for v in (el.v0, el.v1, el.v2)]
        el._sl_cutoff2 = 64 * cp.maximum(cp.maximum(distances[0], distances[1]), distances[2])
    return el._sl_cutoff2


def _device_coefficients(el, coefficient):
    import cupy as cp
    dtype = cp.complex64 if el.real_dtype == np.float32 else cp.complex128
    d = cp.asarray(coefficient, dtype=dtype)
    return cp.ascontiguousarray(cp.broadcast_to(d, (el.n,)))


def single_layer_gpu(k, x, el, out=None, coefficient=None, pairs=None):
    """Add V diag(d) in place or return a host vector of selected V entries for the ILU."""
    import cupy as cp
    rdt = np.dtype(el.real_dtype)
    real = "float" if rdt == np.float32 else "double"
    dtype = cp.complex64 if rdt == np.float32 else cp.complex128
    null = np.uint64(0)
    if pairs is not None:
        rows, cols = (cp.asarray(v, dtype=cp.int64, order="C") for v in pairs)
        out = cp.empty(len(rows), dtype=dtype)
        st = sj = 0
        d = null
    else:
        if not supported(el, out):
            raise ValueError("unsupported coordinate and single-layer types for the GPU")
        rows = cols = null
        d = _device_coefficients(el, coefficient)
        st, sj = (s // out.itemsize for s in out.strides)
    if out.size:
        storage = "float" if out.dtype == cp.complex64 else "double"
        fn = _mf_kernels(real, storage, len(el.qw), False, 1, False, True, False)[2]
        fn(((out.size + 127) // 128,), (128,),
           (cp.asarray(x, dtype=rdt, order="C"), el.v0, el.v1, el.v2, el.n2, el.normals,
            el.centroids, el.areas, el.qp, cp.asarray(el.qw, dtype=rdt), rdt.type(k),
            np.int64(el.n), _cutoff2(el), d, rows, cols, np.int64(out.size), np.int64(len(x)),
            np.int64(st), np.int64(sj), out))
    if pairs is not None:
        return cp.asnumpy(out)


@functools.lru_cache(maxsize=None)
def _sm_count(device_id: int) -> int:
    """Number of multiprocessors of the GPU."""
    import cupy as cp
    return int(cp.cuda.Device(device_id).attributes["MultiProcessorCount"])


_GMRES = r"""
__device__ double2 warp_sum(double2 v) {
    for (int delta = 16; delta; delta >>= 1) {
        v.x += __shfl_down_sync(0xffffffff, v.x, delta);
        v.y += __shfl_down_sync(0xffffffff, v.y, delta);
    }
    return v;
}

extern "C" __global__
void project(const double2* basis, const double2* w, double2* sums,
             int n, int count, long long stride, int parts) {
    const int pair = blockIdx.x / parts;
    const int column = pair / count;
    const int row = pair % count;
    const int part = blockIdx.x % parts;
    const int t = threadIdx.x;
    const double2* v = basis + column * stride + (long long)row * n;
    w += (long long)column * n;
    double2 h = make_double2(0., 0.);
    for (int i = part * blockDim.x + t; i < n; i += parts * blockDim.x) {
        const double2 a = v[i], b = w[i];
        h.x += a.x * b.x + a.y * b.y;
        h.y += a.x * b.y - a.y * b.x;
    }
    __shared__ double2 partial[4];
    h = warp_sum(h);
    if (t % 32 == 0) partial[t / 32] = h;
    __syncthreads();
    if (t < 32) {
        h = warp_sum(t < 4 ? partial[t] : make_double2(0., 0.));
        if (t == 0) sums[blockIdx.x] = h;
    }
}

extern "C" __global__
void subtract_projection(const double2* basis, double2* w, const double2* h,
                         int n, int count, long long stride, int columns) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (long long)columns * n) return;
    const int column = index / n;
    const double2* v = basis + column * stride + index % n;
    h += (long long)column * count;
    double2 total = make_double2(0., 0.);
    for (int j = 0; j < count; ++j) {
        const double2 a = v[(long long)j * n], b = h[j];
        total.x += a.x * b.x - a.y * b.y;
        total.y += a.x * b.y + a.y * b.x;
    }
    const double2 x = w[index];
    w[index] = make_double2(x.x - total.x, x.y - total.y);
}
"""


@functools.lru_cache(maxsize=1)
def _gmres_kernels():
    import cupy as cp
    module = cp.RawModule(code=_GMRES)
    return module.get_function("project"), module.get_function("subtract_projection")


def gmres_orthogonalize(basis, w):
    """Two Gram-Schmidt passes over a prefix of each column's contiguous basis."""
    import cupy as cp

    project, subtract = _gmres_kernels()
    columns, count, n = basis.shape
    v = cp.ascontiguousarray(w.T, dtype=cp.complex128)
    pairs = columns * count
    blocks = 4 * _sm_count(cp.cuda.runtime.getDevice())
    parts = max(1, min(n // 1024, -(-blocks // pairs)))
    sums = cp.empty((columns, count, parts), dtype=cp.complex128)
    dims = np.int32(n), np.int32(count), np.int64(basis.strides[0] // basis.itemsize)
    for step in range(2):
        project((pairs * parts,), (128,), (basis, v, sums, *dims, np.int32(parts)))
        h = sums.sum(axis=2) if parts > 1 else sums[:, :, 0]
        total = h.copy() if step == 0 else total + h
        subtract((-(columns * n // -128),), (128,), (basis, v, h, *dims, np.int32(columns)))
    return v.T, cp.asnumpy(total).T


def product_splits(rows_in, rows_out, multiprocessors):
    """Assign up to 8192 threads per multiprocessor, in groups of at least 32 terms."""
    want = 8192 * multiprocessors
    splits = max(1, min(-(-want // rows_out), -(-rows_in // 32), 65535))
    per = -(-rows_in // splits)
    return -(-rows_in // per), per


def double_layer_apply_gpu(k: float, x, el, X, integration: str, n_self: int = 0,
                           diag: float = 0.0, adjoint: bool = False, coefficient=None):
    """Product with the double-layer rows of the targets, without storing them.

    The matrix is A[t, j] = M[t, j], except A[t, t] = `diag` for t < `n_self`.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    x : array, shape (T, 3)
        Targets.
    el : kernels.Elements
        Elements of the surface (N of them).
    X : cupy.ndarray of complex
        Columns to multiply, of shape (N, m), or (T, m) with `adjoint`. Their type is complex64
        for float32 elements and complex128 for float64 elements.
    integration : {"analytic", "centroid"}
        Integration of the kernel, as in ``kernels.double_layer``.
    n_self : int
        Number of leading targets that are the element centroids, in element order.
    diag : float
        Diagonal entry of those targets.
    adjoint : bool
        Multiply by A^H.
    coefficient : complex or array, optional
        Add V diag(coefficient) before conjugation, also on the diagonal.

    Returns
    -------
    Y : cupy.ndarray of complex
        A X of shape (T, m), or A^H X of shape (N, m) with `adjoint`.
    """
    import cupy as cp
    rdt = np.dtype(el.real_dtype)
    cdt = X.dtype
    storage = "float" if cdt == np.complex64 else "double"
    x = cp.ascontiguousarray(x, dtype=rdt)
    T, N = int(x.shape[0]), int(el.n)
    rows_in, rows_out = (T, N) if adjoint else (N, T)
    if X.ndim != 2 or X.shape[0] != rows_in or not supported(el, X):
        raise ValueError(f"expected a compatible complex matrix with {rows_in} rows")
    m = X.shape[1]
    out = cp.empty((rows_out, m), dtype=cdt)
    if m == 0 or rows_out == 0:
        return out
    if rows_in == 0:
        out[...] = 0
        return out
    qw = cp.asarray(el.qw, dtype=rdt)
    nq = 1 if integration == "centroid" else len(el.qw)
    splits, per = product_splits(rows_in, rows_out, _sm_count(cp.cuda.runtime.getDevice()))
    real = "float" if rdt == np.float32 else "double"
    centroid = integration == "centroid"
    slender = el._guard_angles and not centroid
    material = () if coefficient is None else (_cutoff2(el), _device_coefficients(el, coefficient))
    c0 = 0
    for kc, fixed in _product_blocks(m, cdt.itemsize, integration, nq):
        c1 = c0 + kc
        kcap = kc if fixed else 1 << (kc - 1).bit_length()
        fn = _mf_kernels(real, storage, nq, centroid, kcap, fixed, bool(material),
                         slender)[int(adjoint)]
        Xc = cp.ascontiguousarray(X[:, c0:c1])
        result = out[:, c0:c1]
        part = cp.empty((splits, rows_out, kc), dtype=cdt) if splits > 1 else result
        stride = np.int64(part.strides[-2] // part.itemsize)
        fn(((rows_out + _MF_THREADS - 1) // _MF_THREADS, splits), (_MF_THREADS,),
           (x, np.int64(T), np.int64(n_self), rdt.type(diag), el.v0, el.v1, el.v2, el.n2,
            el.normals, el.centroids, el.areas, el.qp, qw, rdt.type(k), np.int64(N), Xc,
            np.int32(kc), np.int64(per), stride, part, *material))
        if splits > 1:
            part.sum(axis=0, out=result)
        del part, Xc
        c0 = c1
    return out
