// Independent reference in units of 2^-32, including exact midpoint comparisons.
// For finite E5M2 factors and addend the largest integer needs < 65 bits.
#include "../src/spike/rounding.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

using Int = __int128;
static Int units16(int code) {
    int a = code & 127, e = a >> 2;
    Int v = e ? Int(4 + (a & 3)) << (e - 1) : a;
    return code & 128 ? -v : v;
}

static float cast5(float x) {
    return std::bit_cast<float>(approx::e5m2(std::bit_cast<uint32_t>(x)));
}

int main() {
    std::array<Int,125> grid{};
    std::array<float,256> x{};
    for (int i=0; i<=124; ++i) grid[i] = units16(i) << 16; // virtual endpoint 65536
    for (int i=0; i<256; ++i) x[i] = float(units16(i)) * 0x1p-16f;
    x[128] = -0.f;
    x[124] = INFINITY;
    x[252] = -INFINITY;
    unsigned boundaries=0, triples=0, diff=0, network_range=0;
    for (int sign : {0,128}) for (int i=0; i<124; ++i) {
        float mid = float(grid[i]+grid[i+1])*0x1p-33f;
        for (int d : {-1,0,1}) {
            float v = d ? std::nextafter(mid, d>0 ? INFINITY : -INFINITY) : mid;
            float expected = x[sign+i+(d==1 || (!d && (i&1)))];
            assert(std::bit_cast<unsigned>(cast5(sign ? -v : v)) == std::bit_cast<unsigned>(expected));
            ++boundaries;
        }
    }
    for (int a=0; a<256; ++a) for (int b=0; b<256; ++b) for (int c=0; c<256; ++c) {
        if ((a&127)>123 || (b&127)>123 || (c&127)>123) continue;
        ++triples;
        Int v = units16(a)*units16(b) + units16(c)*65536;
        Int mag = v<0 ? -v : v;
        int idx = std::lower_bound(grid.begin(),grid.end(),mag)-grid.begin();
        if (idx==125) idx=124;
        else if (idx) {
            Int gap = 2*mag - grid[idx] - grid[idx-1];
            if (gap<0 || (gap==0 && (idx&1))) --idx;
        }
        // Exact zero in round-to-nearest is negative only for -0 + -0.
        bool negative = v<0 || (!v && c==128 && ((a^b)&128));
        float expected = x[idx+(negative?128:0)];
        float actual = cast5(std::fma(x[a],x[b],x[c]));
        if (std::bit_cast<unsigned>(expected)!=std::bit_cast<unsigned>(actual)) {
            if (!diff) std::printf("first_difference a=%02x b=%02x c=%02x exact_RNE=%g via_fp32=%g\n",
                                   a,b,c,expected,actual);
            ++diff;
            if (std::abs(x[a]*x[b])<=64) ++network_range;
        }
    }
    std::printf("midpoint_probes=%u mismatches=0\nfinite_triples=%u differences=%u differences_abs_product_le_64=%u\n",
                boundaries,triples,diff,network_range);
}
