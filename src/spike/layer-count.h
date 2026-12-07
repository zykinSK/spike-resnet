#pragma once
#include "zero-fma.h"
#include <cstdio>
#include <cstdlib>
struct LayerCounts {
    unsigned long long calls[21]={}, hits[21]={};
    ~LayerCounts() {
        for(int i=1;i<=20;i++) std::fprintf(stderr,"%d,%llu,%llu\n",i,calls[i],hits[i]);
    }
};
inline float32_t layer_fma(unsigned long layer,float32_t a,float32_t b,float32_t c) {
    static LayerCounts stats;
    if(layer<1 || layer>20) std::abort();
    stats.calls[layer]++;
    if(exact_zero_product(a,b,c)) stats.hits[layer]++;
    return zero_fma(a,b,c);
}
