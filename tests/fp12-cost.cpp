// Cost of the arithmetic in isolation, excluding instruction decode and MMU.
#include "../src/spike/fp12-fma.h"
#include "../src/spike/fp8-accumulator.h"
#include "softfloat.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

struct Input { uint32_t a,b,wide,packed; };
static uint64_t ns() {
    timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
inline uint32_t wide(const Input& v) {
    const auto& t=xfp8_acc::values;
    return xfp8_acc::quantize<4,7>(f32_mulAdd({t[v.a]}, {t[v.b]}, {v.wide}).v);
}
inline uint32_t packed(const Input& v) { return fp12::fma(v.a,v.b,v.packed); }

template<auto fn> void measure(unsigned round, unsigned position, const char* mode,
                               const std::vector<Input>& inputs) {
    constexpr unsigned repeats=96;
    uint64_t checksum=0;
    const auto start=ns();
    for (unsigned r=0;r<repeats;r++) for (const auto& v:inputs) {
        auto result=fn(v);
        asm volatile("" : "+r"(result));
        checksum+=result;
    }
    const auto elapsed=ns()-start;
    if (round) std::printf("%u,%u,%s,%zu,%llu,%llu\n",round,position,mode,inputs.size()*repeats,
        (unsigned long long)elapsed,(unsigned long long)checksum);
}
int main() {
    softfloat_roundingMode=softfloat_round_near_even;
    std::vector<Input> inputs;
    uint32_t row[4];
    while (std::fread(row,sizeof(row),1,stdin)==1) {
        Input v{row[1],row[2],row[3],fp12::pack<7>(row[3])};
        if (v.a>255 || v.b>255) return 1;
        v.wide=fp12::unpack(v.packed);
        if (wide(v)!=fp12::unpack(packed(v))) return 2;
        inputs.push_back(v);
    }
    if (inputs.size()!=4951) return 3;
    std::puts("round,position,mode,calls,thread_ns,checksum");
    for (unsigned r=0;r<=20;r++) for (unsigned j=0;j<2;j++) {
        if ((r+j)%2) measure<wide>(r,j,"matched",inputs);
        else measure<packed>(r,j,"packed",inputs);
    }
}
