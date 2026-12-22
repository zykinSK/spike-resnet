#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include "fp8-encoding.h"
#include "rounding.h"

namespace xfp8_acc {
// Exact widening of each E4M3FN byte, including negative zero and NaNs.
constexpr uint32_t expand(unsigned code) {
    const uint32_t sign = (code & 128u) << 24;
    unsigned mag = code & 127u;
    if (mag == 127) return sign | 0x7fc00000u;
    if (mag == 0) return sign;
    if (mag >= 8) return sign | ((mag + (127-7)*8) << 20);
    const unsigned top = std::bit_width(mag) - 1;
    return sign | ((127-9+top) << 23) | ((mag-(1u<<top)) << (23-top));
}
inline constexpr auto values = [] {
    std::array<uint32_t,256> result{};
    for (unsigned i=0; i<256; ++i) result[i]=expand(i);
    return result;
}();

// The register carries the FP32 encoding of a value on the target grid.
// All-ones exponent reserved for infinity/NaN, gradual underflow, ties to even.
template<int E, int M> inline uint32_t quantize(uint32_t bits) {
    constexpr int bias = (1 << (E-1))-1;
    constexpr int emin = 1-bias;
    constexpr unsigned shift = 23-M, unit = 1u<<shift;
    const unsigned sign=bits&0x80000000u, mag=bits&0x7fffffffu;
    if (mag>=0x7f800000u) return mag==0x7f800000u ? bits : 0x7fc00000u;
    if (mag < (127u+emin)<<23) {
        const int exp=int(mag>>23)-127;
        if (exp < emin-M-1) return sign;
        const unsigned n=shift+emin-exp;
        const unsigned sig=(mag&0x7fffffu)|0x800000u;
        const unsigned q=(sig+(1u<<(n-1))-1+((sig>>n)&1))>>n;
        if (!q) return sign;
        const unsigned top=std::bit_width(q)-1;
        return sign | ((127+emin-M+top)<<23) | ((q-(1u<<top))<<(23-top));
    }
    const unsigned rounded=(mag+unit/2-1+((mag>>shift)&1u))&~(unit-1);
    return sign | (rounded >= ((127u+bias+1)<<23) ? 0x7f800000u : rounded);
}

template<unsigned op> inline uint32_t round_result(uint32_t bits) {
    static_assert(op>=FP8_ACC_E4M7 && op<=FP8_ACC_F32);
    if ((bits & 0x7fffffffu)>0x7f800000u) return 0x7fc00000u;
    if constexpr (op==FP8_ACC_E4M7) return quantize<4,7>(bits);
    if constexpr (op==FP8_ACC_F16) return quantize<5,10>(bits);
    if constexpr (op==FP8_ACC_BF16) return approx::bf16(bits);
    return bits;
}
}
