#pragma once
#include <cstdint>

namespace approx {
inline uint32_t bf16(uint32_t bits) {
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return (bits & 0xffff0000U) | 0x00400000U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
}

// E4M3FN, round to nearest-even. Out-of-range finite values round
// to NaN above the midpoint 464. Values are returned in FP32 storage.
inline uint32_t e4m3fn(uint32_t bits) {
    const uint32_t sign = bits & 0x80000000U;
    const uint32_t magnitude = bits & 0x7fffffffU;
    if (magnitude > 0x43e80000U) return sign | 0x7fc00000U;
    if (magnitude <= 0x3a800000U) return sign;  // half of 2^-9
    if (magnitude < 0x3c800000U) { // subnormal grid with step 2^-9
        const unsigned shift = 141U - (magnitude >> 23);
        const uint32_t significand = (magnitude & 0x7fffffU) | 0x800000U;
        const uint32_t index = (significand + (1U << (shift-1)) - 1U
                                + ((significand >> shift) & 1U)) >> shift;
        static const uint32_t values[] = {
            0, 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000,
            0x3c200000, 0x3c400000, 0x3c600000, 0x3c800000
        };
        return sign | values[index];
    }
    return sign | ((magnitude + 0x7ffffU + ((magnitude >> 20) & 1U)) & 0x7ff00000U);
}

// E5M2 uses IEEE-style infinity and NaN. Round directly from binary32
// (going through binary16 first would double-round near a midpoint).
inline uint32_t e5m2(uint32_t bits) {
    const uint32_t sign = bits & 0x80000000U;
    const uint32_t mag = bits & 0x7fffffffU;
    if (mag > 0x7f800000U) return sign | 0x7fc00000U;
    if (mag >= 0x47700000U) return sign | 0x7f800000U; // midpoint 61440
    if (mag <= 0x37000000U) return sign;                // half of 2^-16
    if (mag < 0x38800000U) {
        const unsigned shift = 134U - (mag >> 23);
        const uint32_t sig = (mag & 0x7fffffU) | 0x800000U;
        const unsigned index = (sig + (1U << (shift-1)) - 1U
                                + ((sig >> shift) & 1U)) >> shift;
        static const uint32_t grid[] = {0,0x37800000U,0x38000000U,0x38400000U,0x38800000U};
        return sign | grid[index];
    }
    return sign | ((mag + 0xfffffU + ((mag >> 21) & 1U)) & 0x7fe00000U);
}
}
