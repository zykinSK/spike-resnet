// ResNet-20 replay for the mantissa-alignment study. Inputs already use E4M3FN.
#include "../spike/fp12-fma.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

static int exponent(float x) {
    // All nonzero operands and products in this study are normal in binary32.
    return (std::bit_cast<uint32_t>(x) >> 23) & 255;
}

static float round7(float x) {
    // Same grid as acc-width.cl. Below 2^-6 use the fixed spacing 2^-13.
    float a = std::abs(x);
    uint32_t bits = std::bit_cast<uint32_t>(a);
    uint32_t rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000u;
    float q = a < 0x1p-6f ? (1024.0f + a) - 1024.0f : std::bit_cast<float>(rounded);
    return std::copysign(q >= 256 ? INFINITY : q, x);
}

extern "C" void replay(const float* x, const float* w, const float* bias, int channels,
                       int terms, int sites, float* out, int cutoff) {
    for (int c=0; c<channels; ++c) {
        float* y = out+c*sites;
        std::fill_n(y, sites, round7(bias[c]));
        for (int i=0; i<terms; ++i) {
            float weight = w[c*terms+i];
            // FP8 products are exact in binary32. Recompute the gap on the evolving path.
            #pragma omp simd
            for (int j=0; j<sites; ++j) {
                float s = y[j], p = x[i*sites+j]*weight;
                float q = round7(s+p);
                bool drop = (exponent(s)-exponent(p) >= cutoff) & (p != 0);
                y[j] = drop ? s : q;
            }
        }
    }
}

// Independently use the actual packed extension for the histogram and control.
extern "C" void measure(const float* x, const float* w, const float* bias, int channels,
                        int terms, int sites, float* out, int cutoff, int64_t* hist) {
    std::vector<uint8_t> codes(terms*sites);
    for (int i=0; i<terms*sites; ++i) codes[i]=fp12::pack<3>(std::bit_cast<uint32_t>(x[i]));
    for (int c=0; c<channels; ++c) {
        std::vector<uint8_t> weights(terms);
        for (int i=0; i<terms; ++i)
            weights[i]=fp12::pack<3>(std::bit_cast<uint32_t>(w[c*terms+i]));
        for (int j=0; j<sites; ++j) {
            auto acc=uint16_t(fp12::pack<7>(std::bit_cast<uint32_t>(bias[c])));
            for (int i=0; i<terms; ++i) {
                auto a=codes[i*sites+j], b=weights[i];
                auto q=fp12::fma(a,b,acc);
                float s=std::bit_cast<float>(fp12::unpack(acc));
                float p=x[i*sites+j]*w[c*terms+i];
                if (s!=0 && p!=0) {
                    int gap=exponent(s)-exponent(p);
                    // Keep the first term separate to match slide 8's denominator.
                    auto* row=hist+((i==0)*12+std::clamp(gap+1,0,11))*4;
                    bool unchanged = q==acc;
                    auto units=int64_t(std::abs(p)*0x1p18f);
                    ++row[0];
                    row[1]+=unchanged;
                    row[2]+=units;
                    row[3]+=unchanged ? units : 0;
                    if (gap>=cutoff) q=acc;
                }
                acc=q;
            }
            out[c*sites+j]=std::bit_cast<float>(fp12::unpack(acc));
        }
    }
}
