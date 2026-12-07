#pragma once
#include "softfloat.h"

// Exact for every guest rounding mode. Signed-zero outputs, nonfinite inputs
// and flag-producing cases stay on the original SoftFloat path.
inline bool exact_zero_product(float32_t a, float32_t b, float32_t c) {
    const uint32_t abs_a = a.v & 0x7fffffffU;
    const uint32_t abs_b = b.v & 0x7fffffffU;
    const uint32_t abs_c = c.v & 0x7fffffffU;
    return ((abs_a == 0 && abs_b < 0x7f800000U) ||
         (abs_b == 0 && abs_a < 0x7f800000U)) &&
        abs_c > 0 && abs_c < 0x7f800000U;
}

inline float32_t zero_fma(float32_t a, float32_t b, float32_t c) {
    if (exact_zero_product(a,b,c))
        return c;
    return f32_mulAdd(a,b,c);
}
