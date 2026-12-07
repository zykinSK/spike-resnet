#pragma once
#include "zero-fma.h"
#include <cstdio>
struct FmaCounter {
    unsigned long long calls=0, shortcuts=0;
    ~FmaCounter() { std::fprintf(stderr,"calls,shortcuts\n%llu,%llu\n",calls,shortcuts); }
};
inline float32_t count_zero_fma(float32_t a,float32_t b,float32_t c) {
    static FmaCounter counter;
    ++counter.calls;
    if (exact_zero_product(a,b,c)) ++counter.shortcuts;
    return zero_fma(a,b,c);
}
