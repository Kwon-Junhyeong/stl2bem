// Packed double precision arithmetic for a block of consecutive matrix rows.
#pragma once

#include <cmath>

#if !defined(WAVE_SCALAR) && (defined(__AVX2__) || defined(_M_AVX2))
#  include <immintrin.h>
#  define WAVE_PACK(name) _mm256_##name
#elif !defined(WAVE_SCALAR) && (defined(__SSE2__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#  include <emmintrin.h>
#  define WAVE_PACK(name) _mm_##name
#endif

#ifdef _MSC_VER
#  define WAVE_INLINE __forceinline
#elif defined(__GNUC__)
#  define WAVE_INLINE inline __attribute__((always_inline))
#else
#  define WAVE_INLINE inline
#endif

namespace wave {

#ifdef WAVE_PACK

struct Pack {
    using Native = decltype(WAVE_PACK(setzero_pd)());
    Native x;
    Pack(double a) : x(WAVE_PACK(set1_pd)(a)) {}
    Pack(Native a) : x(a) {}
};

constexpr int lanes = sizeof(Pack) / sizeof(double);
inline Pack load(const double* a) { return WAVE_PACK(load_pd)(a); }
inline Pack operator+(Pack a, Pack b) { return WAVE_PACK(add_pd)(a.x, b.x); }
inline Pack operator-(Pack a, Pack b) { return WAVE_PACK(sub_pd)(a.x, b.x); }
inline Pack operator*(Pack a, Pack b) { return WAVE_PACK(mul_pd)(a.x, b.x); }

inline Pack smaller(Pack a, Pack b) {
#if defined(__AVX2__) || defined(_M_AVX2)
    return _mm256_cmp_pd(a.x, b.x, _CMP_LT_OQ);
#else
    return _mm_cmplt_pd(a.x, b.x);
#endif
}

inline Pack select(Pack mask, Pack a, Pack b) {
#if defined(__AVX2__) || defined(_M_AVX2)
    return _mm256_blendv_pd(b.x, a.x, mask.x);
#else
    return _mm_or_pd(_mm_and_pd(mask.x, a.x), _mm_andnot_pd(mask.x, b.x));
#endif
}

inline Pack quotient(Pack positive, Pack& sign) {
    __m128i n = WAVE_PACK(cvttpd_epi32)(positive.x);
    Pack odd = WAVE_PACK(cvtepi32_pd)(_mm_and_si128(n, _mm_set1_epi32(1)));
    sign = 1. - 2. * odd;
    return WAVE_PACK(cvtepi32_pd)(n);
}

inline void interleave(double* dest, Pack re, Pack im) {
    auto lo = WAVE_PACK(unpacklo_pd)(re.x, im.x);
    auto hi = WAVE_PACK(unpackhi_pd)(re.x, im.x);
#if defined(__AVX2__) || defined(_M_AVX2)
    _mm256_storeu_pd(dest, _mm256_permute2f128_pd(lo, hi, 0x20));
    _mm256_storeu_pd(dest + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
#else
    _mm_storeu_pd(dest, lo);
    _mm_storeu_pd(dest + 2, hi);
#endif
}

#undef WAVE_PACK
#else

using Pack = double;
constexpr int lanes = 1;
inline Pack load(const double* a) { return *a; }
inline bool smaller(Pack a, Pack b) { return a < b; }
inline Pack select(bool mask, Pack a, Pack b) { return mask ? a : b; }
inline Pack quotient(Pack positive, Pack& sign) {
    int n = int(positive);
    sign = (n & 1) ? -1. : 1.;
    return n;
}
inline void interleave(double* dest, Pack re, Pack im) {
    dest[0] = re;
    dest[1] = im;
}

#endif

struct Phase {
    Pack sine, cosine;
};

constexpr double factorial(int i) {
    double value = 1.;
    for (int j = 2; j <= i; ++j) value *= j;
    return value;
}

template<int I, int Last>
WAVE_INLINE Phase series(Pack z) {
    constexpr double sign = I % 2 == 0 ? 1. : -1.;
    constexpr double s = sign / factorial(2 * I + 1);
    constexpr double c = sign / factorial(2 * I);
    if constexpr (I == Last) {
        return {s, c};
    } else {
        Phase tail = series<I + 1, Last>(z);
        return {s + z * tail.sine, c + z * tail.cosine};
    }
}

// For |x| <= pi/2 the two omitted terms are below 2e-17 before rounding.
WAVE_INLINE Phase direct(Pack x) {
    Pack sign = 1.;
    Pack n = quotient(x * 0.31830988618379067154 + 0.5, sign);
    // The high part of pi has 33 significant bits. n is at most 2608.
    Pack y = (x - n * 3.14159265346825122834) - n * 1.21542010130123844986e-10;
    Phase t = series<0, 10>(y * y);
    return {(sign * y) * t.sine, sign * t.cosine};
}

}  // namespace wave
