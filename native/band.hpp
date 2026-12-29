// Assemble two to four adjacent frequencies per pass over the geometry.
#pragma once

#include "geometry.hpp"

namespace wave {

struct Grid {
    double k[4];
    double near_k2[4];
    double step;
};

template<int Q, int N>
void group(const Tile<Q>& tile, int len, Grid grid, double* dest, size_t plane) {
    for (int i = 0; i < len; i += lanes) {
        Pack angle = load(tile.angle + i), corr = load(tile.correction + i);
        struct Sum { Pack re = 0., im = 0.; } sum[N];
        for (int f = 0; f < N; ++f) {
            sum[f].re = angle + grid.near_k2[f] * corr;
        }
        for (int r = 0; r < Q; ++r) {
            Pack d = load(tile.radius[r] + i), gain = load(tile.gain[r] + i);
            Pack dx = d * grid.step;
            // For |dx| <= 1/2 the omitted terms are below 8e-19.
            Phase change = series<0, 7>(dx * dx);
            Pack sd = dx * change.sine, cd = change.cosine;
            Phase a = direct(d * grid.k[0]);
            for (int f = 0; f < N; ++f) {
                Pack x = d * grid.k[f];
                Pack z = x * x;
                auto small = smaller(x, .1);
                Pack sr = z * (-.5 + z * (.125 - z * (1. / 144.)));
                Pack si = x * z * (1. / 3. - z * (1. / 30.));
                sum[f].re = sum[f].re + gain * select(small, sr, (1. - a.cosine) - x * a.sine);
                sum[f].im = sum[f].im + gain * select(small, si, a.sine - x * a.cosine);
                if (f + 1 < N) {
                    a = {a.sine * cd + a.cosine * sd, a.cosine * cd - a.sine * sd};
                }
            }
        }
        for (int f = 0; f < N; ++f) {
            double* out = dest + 2 * (f * plane + i);
            if (i + lanes <= len) {
                interleave(out, sum[f].re, sum[f].im);
            } else {
                double tail[2 * lanes];
                interleave(tail, sum[f].re, sum[f].im);
                std::copy_n(tail, 2 * (len - i), out);
            }
        }
    }
}

template<int Q>
int band(Sweep<Q>& state, Grid grid, int count, bool near, double* dest, int ld,
         int threads) {
    int n = state.n;
    size_t plane = size_t(ld) * n;
    bool adjacent = count >= 2 && !state.status;
    for (int i = 0; i < count; ++i) {
        double phase = grid.k[i] * state.extent;
        if (!std::isfinite(phase)) return 0;
        if (phase > 8192.) adjacent = false;
    }
    if (adjacent) {
        grid.step = (grid.k[count - 1] - grid.k[0]) / (count - 1);
        if (std::abs(grid.step) * state.extent > .5) adjacent = false;
        for (int i = 0; i < count; ++i) {
            double error = (grid.k[0] + i * grid.step) - grid.k[i];
            if (std::abs(error) * state.extent > 1.e-13) adjacent = false;
        }
    }
    if (!adjacent) {
        for (int i = 0; i < count; ++i) {
            if (!state.apply(grid.k[i], near, dest + 2 * i * plane, ld, threads)) return 0;
        }
        return 2;
    }
    columns(n, threads, [&](int begin, int end) {
        for (int j = begin; j < end; ++j) {
            for (int b = 0; b < state.blocks; ++b) {
                auto& tile = state.tiles[size_t(j) * state.blocks + b];
                int len = std::min(n - b * width, width);
                double* out = dest + 2 * (size_t(j) * ld + b * width);
                switch (count) {
                    case 2: group<Q, 2>(tile, len, grid, out, plane); break;
                    case 3: group<Q, 3>(tile, len, grid, out, plane); break;
                    case 4: group<Q, 4>(tile, len, grid, out, plane); break;
                }
            }
        }
        return 0;
    });
    return 1;
}

}  // namespace wave
