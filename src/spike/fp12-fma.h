#pragma once
#include <array>
#include <bit>
#include <cstdint>

// Packed E4M3FN x E4M3FN + E4M7 -> E4M7. No floating-point operations.
namespace fp12 {
constexpr unsigned sign = 0x800, inf = 0x780, nan = 0x7c0;

// Exact signed coefficients in units of 2^-9. NaNs are handled before use.
inline constexpr auto factors = [] {
    std::array<int32_t, 256> table{};
    for (unsigned i=0; i<table.size(); ++i) {
        const unsigned mag=i&127, e=mag>>3;
        const int v = e ? (8 + (mag&7)) << (e-1) : mag;
        table[i] = i&128 ? -v : v;
    }
    return table;
}();

constexpr unsigned rne(uint64_t magnitude, unsigned shift) {
    const uint64_t half = uint64_t{1} << (shift-1);
    return (magnitude + half - 1 + ((magnitude >> shift)&1)) >> shift;
}

constexpr uint16_t fma(uint8_t x, uint8_t w, uint16_t acc) {
    acc &= 0xfff;
    const unsigned c=acc&0x7ff;
    if ((x&127)==127 || (w&127)==127 || c>inf) return nan;
    if (c==inf) return acc;

    // Exact 2^-18 units. Even 448*448 + 255 fits in 37 signed bits.
    const int64_t product = int64_t(factors[x]) * factors[w];
    const unsigned e=c>>7;
    const int64_t addend = e ? (128u+(c&127)) << (e+4) : c << 5;
    const int64_t sum = product + ((acc&sign) ? -addend : addend);
    // Exact cancellation gives +0. Only -0 plus -0 gives -0.
    if (!sum) return (acc==sign && ((x^w)&128)) ? sign : 0;
    const unsigned s = sum<0 ? sign : 0;
    const uint64_t v = sum<0 ? -sum : sum;
    if (v >= (255u<<18) + (1u<<17)) return s | inf;
    // Subnormal spacing is 2^-13. A carry naturally advances the exponent.
    const unsigned shift = v < (1u<<12) ? 5 : std::bit_width(v)-8;
    return s | (((shift-5)<<7) + rne(v,shift));
}

// Conversion instructions at network boundaries only. Input is binary32 bits.
template<unsigned M> constexpr unsigned pack(uint32_t bits) {
    static_assert(M==3 || M==7);
    const unsigned s = (bits>>31) << (M+4);
    const unsigned mag=bits&0x7fffffff;
    if constexpr (M==3) {
        if (mag>0x43e80000u) return s|127; // E4M3FN, midpoint 464 ties to 448
    } else {
        if (mag>0x7f800000u) return nan;
        if (mag>=0x437f8000u) return s|inf; // 255.5
    }
    const int e=int(mag>>23)-127;
    if (e < -7-int(M)) return s;
    const unsigned shift=23-M+(e < -6 ? -6-e : 0);
    const unsigned base=e < -6 ? 0 : unsigned(e+6)<<M;
    return s | (base + rne((mag&0x7fffff)|0x800000,shift));
}

constexpr uint32_t unpack(unsigned code) {
    const unsigned s=(code&sign)<<20, mag=code&0x7ff;
    if (mag>inf) return 0x7fc00000;
    if (mag==inf) return s|0x7f800000;
    if (!mag) return s;
    if (mag>=128) return s | ((mag+(120u<<7))<<16);
    const unsigned top=std::bit_width(mag)-1;
    return s | ((114+top)<<23) | ((mag-(1u<<top))<<(23-top));
}
} // namespace fp12
