#pragma once
#include "rounding.h"
#include <cstring>

namespace approx {
// Counter-based SplitMix64. The counter identifies a scalar FMA in guest order.
inline uint32_t draw(uint64_t seed, uint64_t counter) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (counter + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}

inline uint32_t stochastic_e4m3(uint32_t bits, uint32_t random) {
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t mag = bits & 0x7fffffffu;
    // Preserve the existing E4M3FN overflow and NaN policy outside the finite grid.
    if (mag >= 0x43e00000u || !mag) return e4m3fn(bits);
    if (mag >= 0x3c800000u) {
        const uint32_t lower = mag & 0x7ff00000u;
        const uint32_t threshold = (mag & 0xfffffu) << 12;
        return sign | (lower + (random < threshold ? 0x100000u : 0));
    }
    // Below 2^-6 the grid step is 2^-9. Scaling by 512 is exact in binary32.
    float x;
    std::memcpy(&x,&mag,sizeof(x));
    const double position = static_cast<double>(x)*512.0;
    unsigned index = static_cast<unsigned>(position);
    const uint64_t threshold = static_cast<uint64_t>((position-index)*4294967296.0);
    if (random < threshold) ++index;
    x = static_cast<float>(index)/512.0f;
    uint32_t result;
    std::memcpy(&result,&x,sizeof(result));
    return sign | result;
}

inline uint32_t stochastic_e5m2(uint32_t bits, uint32_t random) {
    const uint32_t sign = bits & 0x80000000U;
    const uint32_t mag = bits & 0x7fffffffU;
    // Outside the finite grid use the same overflow rule as nearest rounding.
    if (!mag || mag >= 0x47600000U) return e5m2(bits);
    if (mag >= 0x38800000U) {
        const uint32_t threshold = (mag & 0x1fffffU) << 11;
        return sign | ((mag & 0x7fe00000U) + (random < threshold ? 0x200000U : 0));
    }
    float x;
    std::memcpy(&x,&mag,sizeof(x));
    const double pos = static_cast<double>(x)*65536.0;
    unsigned index = static_cast<unsigned>(pos);
    if (random < static_cast<uint64_t>((pos-index)*4294967296.0)) ++index;
    x = static_cast<float>(index)/65536.0f;
    uint32_t result;
    std::memcpy(&result,&x,sizeof(result));
    return sign | result;
}
}
