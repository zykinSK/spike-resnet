// Batched replay of the order of scalar FMAs in src/guest/network.c.
// Inputs and weights have already been rounded to the chosen FP8 format by the caller.
#include "../spike/rounding.h"
#include <cmath>
#include <cstring>

static float round_fp8(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
#ifdef USE_E5M2
    bits = approx::e5m2(bits);
#else
    bits = approx::e4m3fn(bits);
#endif
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

template<bool narrow>
static void layer(const float* patches, const float* weights, const float* bias,
                  int channels, int terms, int sites, float* output) {
    for (int ch = 0; ch < channels; ++ch) {
        float* sums = output + ch * sites;
        for (int s = 0; s < sites; ++s) sums[s] = bias[ch];
        for (int term = 0; term < terms; ++term) {
            const float w = weights[ch * terms + term];
            const float* inputs = patches + term * sites;
            for (int s = 0; s < sites; ++s) {
                float result = std::fma(w, inputs[s], sums[s]);
                sums[s] = narrow ? round_fp8(result) : result;
            }
        }
    }
}

extern "C" void accumulate(const float* patches, const float* weights, const float* bias,
                           int channels, int terms, int sites, bool narrow, float* output) {
    if (narrow) layer<true>(patches, weights, bias, channels, terms, sites, output);
    else layer<false>(patches, weights, bias, channels, terms, sites, output);
}

// Start each FP8 block at zero; keep the original bias in the wide total.
// Include the final short block if the reduction length is not divisible by K.
#include <algorithm>
#include <vector>
extern "C" void accumulate_blocks(const float* patches, const float* weights, const float* bias,
                                  int channels, int terms, int sites, int k, float* output) {
    std::vector<float> partial(sites);
    for (int ch = 0; ch < channels; ++ch) {
        float* sums = output + ch * sites;
        std::fill(sums, sums + sites, bias[ch]);
        for (int start = 0; start < terms; start += k) {
            std::fill(partial.begin(), partial.end(), 0.0f);
            for (int term = start; term < std::min(start+k,terms); ++term) {
                const float w = weights[ch*terms+term];
                const float* x = patches + term*sites;
                for (int s=0; s<sites; ++s)
                    partial[s] = round_fp8(std::fma(w,x[s],partial[s]));
            }
            for (int s=0; s<sites; ++s) sums[s] += partial[s];
        }
    }
}
