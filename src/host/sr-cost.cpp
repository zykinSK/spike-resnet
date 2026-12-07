// Compare the two complete software wrappers on identical FMA triples.
#include "softfloat.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstdint>
#include <random>
extern float32_t approx_fma(float32_t,float32_t,float32_t);
static double cpu_ns() {
    timespec t;
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return t.tv_sec*1e9+t.tv_nsec;
}
int main() {
    struct Args { float32_t a,b,c; } data[4096];
    std::mt19937 rng(124);
    auto finite=[&]() -> float32_t {
        return {static_cast<uint32_t>((rng()&0x807fffffu)|((123+rng()%7)<<23))};
    };
    for(auto &v:data) v={finite(),finite(),finite()};
    uint32_t hash=0;
    for(unsigned pass=0;pass<2;pass++) {
        const double start=cpu_ns();
        for(unsigned i=0;i<256;i++)
            for(auto v:data) hash+=approx_fma(v.a,v.b,v.c).v;
        if(pass) std::printf("%.6f,%u\n",(cpu_ns()-start)/1048576,hash);
    }
}
