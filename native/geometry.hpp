// Assemble column-major Helmholtz double-layer matrices on flat triangles.
#pragma once

#include "lanes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>

namespace wave {
using std::size_t;
constexpr double ip4 = 0.079577471545947667884;
constexpr int width = 32;
constexpr int max_threads = 64;
static_assert(width % lanes == 0);

struct Point {
    double x, y, z;
    Point operator+(Point b) const { return {x + b.x, y + b.y, z + b.z}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y, z - b.z}; }
    Point operator*(double q) const { return {x * q, y * q, z * q}; }
};

inline Point point(const double* p) { return {p[0], p[1], p[2]}; }
inline double dot(Point a, Point b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(Point p) { return std::sqrt(dot(p, p)); }
inline Point cross(Point a, Point b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct Panel {
    Point a, b, c, center, normal, n2;
    double area, radius;
    Panel(const double* tri, const double* x, const double* n, double s)
        : a(point(tri)), b(point(tri + 3)), c(point(tri + 6)), center(point(x)),
          normal(point(n)), n2(cross(b - a, c - a)), area(s),
          radius(std::max({norm(a - center), norm(b - center), norm(c - center)})) {}
};

inline Point difference_error(Point a, Point b, Point d) {
    Point t = d - a;
    return (a - (d - t)) - (b + t);
}

inline double minor2(double a, double b, double c, double d) {
    double t = c * d;
    return std::fma(a, b, -t) - std::fma(c, d, -t);
}

// For nearly opposite rays, recover 1 + cos(theta) from sin(theta) squared.
inline Point sine(Point a, Point da, Point b, Point db, double lengths, double& factor) {
    Point x = {minor2(a.y, b.z, a.z, b.y), minor2(a.z, b.x, a.x, b.z),
               minor2(a.x, b.y, a.y, b.x)};
    x = (x + (cross(a, db) + cross(da, b))) * (1. / lengths);
    double cosine = dot(a, b) / lengths;
    factor = cosine < 0. ? dot(x, x) / (1. - cosine) : 1. + cosine;
    return x;
}

inline double edge_angle(const Panel& p, Point x, Point a, Point b, Point c,
                         double l, double m, double n) {
    Point offset[] = {a, b, c};
    Point lo[] = {difference_error(p.a, x, a), difference_error(p.b, x, b),
                  difference_error(p.c, x, c)};
    double length[] = {l, m, n};
    double product[] = {dot(b, c) * l, dot(c, a) * m, dot(a, b) * n};
    int i = int(std::max_element(product, product + 3) - product);
    int j = (i + 1) % 3, k = (i + 2) % 3;
    double g, h;
    Point u = sine(offset[i], lo[i], offset[j], lo[j], length[i] * length[j], g);
    Point v = sine(offset[i], lo[i], offset[k], lo[k], length[i] * length[k], h);
    return std::atan2(dot(offset[i], cross(u, v)) / length[i] + 0., dot(u, v) + g * h);
}

inline double edge(Point a, Point b, Point n, double h) {
    Point e = b - a, t = e * (1. / norm(e));
    double d = dot(a, cross(t, n));
    if (d == 0.) return 0.;
    double r = std::hypot(d, h);
    return d * (std::asinh(dot(b, t) / r) - std::asinh(dot(a, t) / r));
}

template<int Q>
struct alignas(64) Tile {
    double angle[width], correction[width];
    double radius[Q][width], gain[Q][width];
};

inline bool unusual(double d) { return d > 0. && (d < 1.e-90 || d > 1.e90); }

template<int Q>
int geometry(Tile<Q>& tile, int i, const Panel& p, const Point* nodes, Point x, bool self) {
    Point a = p.a - x, b = p.b - x, c = p.c - x;
    double l = norm(a), m = norm(b), n = norm(c);
    double det = dot(a, p.n2);
    double den = l * m * n + dot(a, b) * n + dot(a, c) * m + dot(b, c) * l;
    double tol = 32. * std::numeric_limits<double>::epsilon() * l * m * n;
    // Match a reduction starting at +0 when all three products equal -0.
    double omega = det == 0. ? (den >= -tol ? 0. : std::atan2(0., den))
                             : std::atan2(det, den);
    if (!self && det != 0. && m != 0. && n != 0. &&
        std::abs(den) + std::abs(det) < 1.e-4 * l * (l + m) * (l + n)) {
        omega = edge_angle(p, x, a, b, c, l, m, n);
    }
    tile.angle[i] = self ? .5 : (2. * ip4) * omega;
    int status = 0;
    double sampled = 0.;
    for (int r = 0; r < Q; ++r) {
        Point y = x - nodes[r];
        double d = norm(y);
        double projected = self || d == 0. ? 0. : dot(y, p.normal) / d;
        sampled += projected / Q;
        double gain = ((p.area / Q) * ip4) * projected;
        if (unusual(d)) status |= 1;
        else if (d != 0.) gain /= d * d;
        tile.radius[r][i] = d;
        tile.gain[r][i] = gain;
        if (!std::isfinite(d) || !std::isfinite(gain)) status |= 2;
    }
    double distance = norm(x - p.center);
    double correction = 0.;
    if (!self && distance < 4. * p.radius) {
        double h = -dot(a, p.normal);
        double exact = -std::abs(h) * 2. * std::abs(omega)
                     + edge(a, b, p.normal, h) + edge(b, c, p.normal, h)
                     + edge(c, a, p.normal, h);
        double t = std::min(1., 4. - distance / p.radius);
        correction = (t * t * (3. - 2. * t)) * (.5 * ip4) * (p.area * sampled - h * exact);
    }
    tile.correction[i] = correction;
    if (!std::isfinite(correction) || !std::isfinite(omega)) status |= 2;
    return status;
}

// Include both quadrature nodes and targets in the phase bound.
template<int Q>
double diameter(const double* center, const double* quad, int n) {
    Point lo = point(center), hi = lo;
    auto include = [&](Point x) {
        lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
        hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
    };
    for (int i = 0; i < n; ++i) {
        include(point(center + 3 * i));
        for (int q = 0; q < Q; ++q) include(point(quad + 9 * i + 3 * q));
    }
    return norm(hi - lo);
}

template<int Q>
inline void packed(Tile<Q>& tile, int len, double k, double near_k2, double* out) {
    for (int i = 0; i < len; i += lanes) {
        Pack re = load(tile.angle + i) + near_k2 * load(tile.correction + i);
        Pack im = 0.;
        for (int r = 0; r < Q; ++r) {
            Pack d = load(tile.radius[r] + i);
            Pack gain = load(tile.gain[r] + i);
            Pack x = d * k;
            Phase a = direct(x);
            auto small = smaller(x, .1);
            Pack z = x * x;
            Pack sr = z * (-.5 + z * (.125 - z * (1. / 144.)));
            Pack si = (x * z) * (1. / 3. - z * (1. / 30.));
            re = re + gain * select(small, sr, (1. - a.cosine) - x * a.sine);
            im = im + gain * select(small, si, a.sine - x * a.cosine);
        }
        if (i + lanes <= len) {
            interleave(out + 2 * i, re, im);
        } else {
            double tail[2 * lanes];
            interleave(tail, re, im);
            std::copy_n(tail, 2 * (len - i), out + 2 * i);
        }
    }
}

// Avoid integer range reduction at large phases and r^-2 at subnormal distances.
template<int Q>
void wide(const Tile<Q>& tile, int len, double k, double near_k2, double* out) {
    for (int i = 0; i < len; ++i) {
        double re = tile.angle[i] + near_k2 * tile.correction[i], im = 0.;
        for (int r = 0; r < Q; ++r) {
            double d = tile.radius[r][i], gain = tile.gain[r][i];
            double x = d * k;
            if (x < .1) {
                double z = x * x;
                double coeff = unusual(d) ? (gain * k) * k : gain * z;
                re += coeff * (-.5 + z * (.125 - z / 144.));
                im += coeff * x * (1. / 3. - z / 30.);
            } else {
                double s = std::sin(x), c = std::cos(x);
                if (unusual(d)) gain = (gain / d) / d;
                re += gain * (1. - c - x * s);
                im += gain * (s - x * c);
            }
        }
        out[2 * i] = re;
        out[2 * i + 1] = im;
    }
}

template<class Task>
int columns(int size, int threads, Task task) {
    const int count = std::min(size, threads);
    if (count == 1) return task(0, size);
    std::array<int, max_threads> flags{};
    std::array<std::thread, max_threads - 1> workers;
    auto apply = [&](int i) {
        flags[i] = task(size * i / count, size * (i + 1) / count);
    };
    try {
        for (int i = 1; i < count; ++i) workers[i - 1] = std::thread(apply, i);
        apply(0);
    } catch (...) {
        for (auto& worker : workers) if (worker.joinable()) worker.join();
        throw;
    }
    int status = flags[0];
    for (int i = 1; i < count; ++i) {
        workers[i - 1].join();
        status |= flags[i];
    }
    return status;
}

struct Cache {
    int n;
    explicit Cache(int count) : n(count) {}
    virtual ~Cache() = default;
    virtual bool apply(double k, bool near, double* out, int ld, int threads) = 0;
};

template<int Q>
struct Sweep final : Cache {
    int blocks, status = 0;
    double extent;
    std::unique_ptr<Tile<Q>[]> tiles;

    static size_t bytes(int count) {
        size_t cols = (count + width - 1) / width;
        if (size_t(count) > (SIZE_MAX - sizeof(Sweep)) / sizeof(Tile<Q>) / cols) return 0;
        return sizeof(Sweep) + size_t(count) * cols * sizeof(Tile<Q>);
    }

    Sweep(int count, const double* tri, const double* quad, const double* center,
          const double* normal, const double* area, int threads)
        : Cache(count), blocks((n + width - 1) / width), extent(diameter<Q>(center, quad, n)),
          tiles(new Tile<Q>[size_t(n) * blocks]) {
        status = columns(n, threads, [&](int begin, int end) {
            int flag = 0;
            for (int j = begin; j < end; ++j) {
                Panel panel(tri + 9 * j, center + 3 * j, normal + 3 * j, area[j]);
                Point nodes[Q];
                for (int r = 0; r < Q; ++r) nodes[r] = point(quad + 9 * j + 3 * r);
                for (int b = 0; b < blocks; ++b) {
                    auto& tile = tiles[size_t(j) * blocks + b];
                    int len = std::min(n - b * width, width);
                    for (int i = 0; i < len; ++i) {
                        int row = b * width + i;
                        Point x = point(center + 3 * row);
                        flag |= geometry(tile, i, panel, nodes, x, row == j);
                    }
                    for (int i = len; i % lanes != 0; ++i) {
                        tile.angle[i] = tile.correction[i] = 0.;
                        for (int r = 0; r < Q; ++r) tile.radius[r][i] = tile.gain[r][i] = 0.;
                    }
                }
            }
            return flag;
        });
    }

    bool apply(double k, bool near, double* out, int ld, int threads) override {
        const double near_k2 = near ? k * k : 0.;
        if (!std::isfinite(near_k2) || !std::isfinite(k * extent)) return false;
        const bool use_wide = (status & 1) != 0 || k * extent > 8192.;
        columns(n, threads, [&](int begin, int end) {
            for (int j = begin; j < end; ++j) {
                for (int b = 0; b < blocks; ++b) {
                    auto& tile = tiles[size_t(j) * blocks + b];
                    int len = std::min(n - b * width, width);
                    double* dest = out + 2 * (size_t(j) * ld + b * width);
                    if (use_wide) wide(tile, len, k, near_k2, dest);
                    else packed(tile, len, k, near_k2, dest);
                }
            }
            return 0;
        });
        return true;
    }
};

template<int Q>
Cache* make(int n, const double* tri, const double* quad, const double* center,
            const double* normal, const double* area, int threads) {
    auto state = std::make_unique<Sweep<Q>>(n, tri, quad, center, normal, area, threads);
    if ((state->status & 2) || !std::isfinite(state->extent)) return nullptr;
    return state.release();
}

}  // namespace wave
