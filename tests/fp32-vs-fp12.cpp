// Sample corresponding terms from the two real network paths. Time only
// arithmetic on their respective operands, with no Spike dispatch or conversions.
#include "../src/spike/fp12-fma.h"
#include "softfloat.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
extern "C" { extern const float images[], weights[]; }
struct Term { uint32_t a,b,c; };
static std::vector<Term> base,packed;
static unsigned n32,n12;
static uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
static float trace32(float x,float w,float c) {
    if (n32++ % 8191 == 0) base.push_back({bits(x),bits(w),bits(c)});
    return std::fma(x,w,c);
}
namespace baseline {
#include "sample-network.inc"
}
namespace narrow {
using Operand=uint8_t;
using Reduction=uint16_t;
static Operand fp8_pack(float x) { return fp12::pack<3>(bits(x)); }
static Reduction begin_sum(float x) { return fp12::pack<7>(bits(x)); }
static void add_term(Reduction* c,Operand a,Operand b) {
    if (n12++ % 8191 == 0) packed.push_back({a,b,*c});
    *c=fp12::fma(a,b,*c);
}
static float finish_sum(Reduction c) { return std::bit_cast<float>(fp12::unpack(c)); }
#undef store_operand
#define NATIVE_FP8
#define PACKED_E4M7
#include "sample-network.inc"
}
static uint64_t ns() {
    timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
template<bool fp32> static void timed(unsigned round,unsigned pos,const std::vector<Term>& terms) {
    uint64_t sum=0;
    auto t=ns();
    for(unsigned i=0;i<96;++i) for(const auto& v:terms) {
        uint32_t value=fp32 ? f32_mulAdd({v.a},{v.b},{v.c}).v : fp12::fma(v.a,v.b,v.c);
        asm volatile("" : "+r"(value));
        sum+=value;
    }
    auto elapsed=ns()-t;
    if(round) std::printf("%u,%u,%s,%zu,%llu,%llu\n",round,pos,fp32?"fp32":"xfp12",terms.size()*96,
        (unsigned long long)elapsed,(unsigned long long)sum);
}
int main() {
    softfloat_roundingMode=softfloat_round_near_even;
    float logits[2][10];
    baseline::infer(images,logits[0]);
    narrow::infer(images,logits[1]);
    assert(n32==40551040 && n12==n32 && base.size()==4951 && packed.size()==base.size());
    if (std::fwrite(logits,sizeof(logits),1,stderr)!=1) return 1;
    for(const auto& v:base) {
        auto result=std::fma(std::bit_cast<float>(v.a),std::bit_cast<float>(v.b),std::bit_cast<float>(v.c));
        assert(f32_mulAdd({v.a},{v.b},{v.c}).v==bits(result));
    }
    std::puts("round,position,mode,calls,cpu_ns,checksum");
    for(unsigned r=0;r<=20;++r) for(unsigned j=0;j<2;++j) {
        if ((r+j)%2) timed<true>(r,j,base);
        else timed<false>(r,j,packed);
    }
}
