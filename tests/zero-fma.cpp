#include "../src/spike/zero-fma.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Inputs { float32_t a,b,c; };
__attribute__((noinline)) static float32_t candidate(float32_t a,float32_t b,float32_t c) {
    return zero_fma(a,b,c);
}

static void verify(Inputs in, unsigned rm, unsigned sticky) {
    softfloat_roundingMode=rm;
    softfloat_exceptionFlags=sticky;
    auto reference=f32_mulAdd(in.a,in.b,in.c);
    auto flags=softfloat_exceptionFlags;
    softfloat_exceptionFlags=sticky;
    auto result=candidate(in.a,in.b,in.c);
    if(result.v!=reference.v || flags!=softfloat_exceptionFlags || softfloat_roundingMode!=rm) {
        std::fprintf(stderr,"Mismatch: %08x %08x %08x rm=%u\n",in.a.v,in.b.v,in.c.v,rm);
        std::exit(1);
    }
}

int main() {
    // ±0, subnormals, normal extrema, signed finite values, infinity, quiet/signaling NaN.
    const uint32_t edge[]={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,0x3f800000,
        0xbf800000,0x3f800001,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0x7f800001};
    std::mt19937 rng(20261130);
    unsigned n=0;
    for(unsigned rm=0;rm<5;++rm) {
        for(auto a:edge) for(auto b:edge) for(auto c:edge)
            for(unsigned sticky: {0u,1u,16u,31u}) {verify({{a},{b},{c}},rm,sticky);++n;}
        for(unsigned i=0;i<100000;++i) {
            uint32_t a=rng(),b=rng(),c=rng();
            if(i%3==0) a&=0x80000000u;
            if(i%3==1) b&=0x80000000u;
            verify({{a},{b},{c}},rm,rng()&31u);++n;
        }
    }
    std::fprintf(stderr,"Compared result bits, all five sticky flags and rounding mode: %u cases passed.\n",n);
    std::puts("zero_percent,round,mode,ns_per_fma,checksum,flags");
    softfloat_roundingMode=0;
    for(unsigned pct:{0u,50u,90u}) {
        std::vector<Inputs> data(32768);
        for(auto &v:data) {
            auto finite=[&]() -> float32_t {return {static_cast<uint32_t>((rng()&0x807fffffU) | ((115u+rng()%22u)<<23))};};
            v={finite(),finite(),finite()};
            if(rng()%100<pct) v.a.v=0;
        }
        for(unsigned rep=0;rep<7;++rep) for(unsigned pos=0;pos<2;++pos) {
            const bool fast=(rep+pos)%2;
            auto fn=fast?candidate:f32_mulAdd;
            uint32_t sum=0;
            softfloat_exceptionFlags=0;
            auto start=std::chrono::steady_clock::now();
            for(int loop=0;loop<64;++loop) for(const auto &v:data) sum+=fn(v.a,v.b,v.c).v;
            double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
            if(rep) std::printf("%u,%u,%s,%.6f,%u,%u\n",pct,rep,fast?"zero":"baseline",ns/(64*data.size()),sum,(unsigned)softfloat_exceptionFlags);
        }
    }
}
