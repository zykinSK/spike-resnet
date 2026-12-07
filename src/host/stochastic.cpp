#include "../spike/stochastic.h"
#include <cmath>

extern "C" uint32_t quantize(uint32_t bits,uint32_t word) {
#ifdef USE_E5M2
    return approx::stochastic_e5m2(bits,word);
#else
    return approx::stochastic_e4m3(bits,word);
#endif
}

static float rounded(float value,uint64_t seed,uint64_t index) {
    uint32_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    bits=quantize(bits,approx::draw(seed,index));
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}

extern "C" void ones(uint64_t seed,float* steps) {
    float sum=0;
    for(unsigned i=0;i<32;++i) {
        sum=rounded(sum+1,seed,i);
        steps[i]=sum;
    }
}

// Inputs were rounded to FP8 by the caller. Reconstruct the guest's
// channel, pixel, reduction-term order even though the host traverses columns.
extern "C" void accumulate_sr(const float* patches,const float* weights,const float* bias,
                              int channels,int terms,int sites,uint64_t seed,uint64_t offset,float* output) {
    for(int ch=0;ch<channels;++ch) {
        float* sums=output+ch*sites;
        for(int s=0;s<sites;++s) sums[s]=bias[ch];
        for(int k=0;k<terms;++k) {
            const float w=weights[ch*terms+k];
            for(int s=0;s<sites;++s) {
                const uint64_t index=offset+(uint64_t(ch)*sites+s)*terms+k;
                sums[s]=rounded(std::fma(w,patches[k*sites+s],sums[s]),seed,index);
            }
        }
    }
}
