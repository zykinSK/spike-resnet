// Fixed E5M2 factors. Sweep the fraction width of the accumulator alone.
// All input arrays are finite. No fast-math or reassociation of reductions.
#include <bit>
#include <cmath>
#include <cstdint>
#include <algorithm>

template<int m> static inline float quantize(float x) {
    constexpr unsigned shift = 23 - m;
    constexpr uint32_t step = 1u << shift;
    uint32_t b = std::bit_cast<uint32_t>(x);
    b = (b + (step/2 - 1) + ((b >> shift) & 1u)) & ~(step-1);
    return std::bit_cast<float>(b);
}

template<int m>
static void sweep(const float* x, const float* w, const float* bias, int channels,
                  int terms, int sites, bool external_bias, float* __restrict out) {
    for (int c=0; c<channels; ++c) {
        float* y = out+c*sites;
        std::fill_n(y, sites, external_bias ? 0.f : bias[c]);
        for (int i=0; i<terms; ++i) {
            const float a = w[c*terms+i];
            for (int j=0; j<sites; ++j) {
                float v = std::fma(a, x[i*sites+j], y[j]);
                if constexpr (m == 0) { // full E5M2 grid, including subnormals
                    float z = std::abs(v);
                    // At 128 the FP32 spacing is 2^-16. The sum rounds once.
                    float tiny = (128.f + z) - 128.f;
                    float r = z < 0x1p-14f ? tiny : quantize<2>(z);
                    y[j] = std::copysign(r >= 65536.f ? INFINITY : r, v);
                } else {
                    y[j] = quantize<m>(v); // retain binary32 exponent range
                }
            }
        }
        if (external_bias)
            for (int j=0; j<sites; ++j) y[j] += bias[c];
    }
}

extern "C" void vary(const float* x, const float* w, const float* b, int c, int t,
                     int n, int m, bool outside, float* out) {
    switch (m) {
#define RUN(M) case M: return sweep<M>(x,w,b,c,t,n,outside,out)
        RUN(0); RUN(2); RUN(3); RUN(4); RUN(5); RUN(7);
#undef RUN
        default: __builtin_trap();
    }
}
