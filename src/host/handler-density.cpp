// CPU time for the arithmetic function only. No guest dispatch or register bookkeeping.
#include "../spike/zero-fma.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <numeric>
#include <random>
#include <vector>

struct Args { float32_t a,b,c; };
using Operation = float32_t (*)(float32_t,float32_t,float32_t);
extern float32_t approx_fma(float32_t,float32_t,float32_t);
static float32_t optimized(float32_t a,float32_t b,float32_t c) { return zero_fma(a,b,c); }
static double thread_ns() {
    timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return 1e9*t.tv_sec+t.tv_nsec;
}
constexpr unsigned lanes=4096, repeats=96;
struct Observation { double ns; uint32_t hash; unsigned flags; };
__attribute__((noinline))
static Observation measure(const std::vector<Args>& batch,Operation op) {
    uint32_t hash=0;
    softfloat_exceptionFlags=0;
    double start=thread_ns();
    for(unsigned r=0;r<repeats;r++)
        for(const auto& v:batch) hash+=op(v.a,v.b,v.c).v;
    return {(thread_ns()-start)/(lanes*repeats),hash,softfloat_exceptionFlags};
}
int main() {
    softfloat_roundingMode=softfloat_round_near_even;
    const char* wrapper=std::getenv("SPIKE_APPROX_FMA");
    struct Point { unsigned pct; bool shuffled; };
    std::vector<Point> points;
    if(wrapper) {
        for(unsigned p:{0u,50u,100u}) points.push_back({p,true});
    } else {
        for(unsigned p=0;p<=100;p+=10) for(bool shuffled:{false,true}) points.push_back({p,shuffled});
    }
    std::mt19937 order(30012);
    std::puts("zero_percent,layout,pair,mode,ns_per_fma");
    for(unsigned pair=0;pair<=8;pair++) {
        std::shuffle(points.begin(),points.end(),order);
        for(auto point:points) {
            std::mt19937 rng(48176);
            std::vector<Args> values(lanes);
            auto finite=[&]() -> float32_t {
                uint32_t bits=static_cast<uint32_t>(rng());
                return {(bits&0x807fffffu)|((119u+static_cast<uint32_t>(rng()%16u))<<23)};
            };
            for(auto& v:values) v={finite(),finite(),finite()};
            std::vector<unsigned> idx(lanes);
            std::iota(idx.begin(),idx.end(),0);
            if(point.shuffled) std::shuffle(idx.begin(),idx.end(),rng);
            for(unsigned i=0;i<(lanes*point.pct+50)/100;i++) values[idx[i]].a.v=0;
            for(const auto& v:values) {
                softfloat_exceptionFlags=0;
                auto a=f32_mulAdd(v.a,v.b,v.c);
                unsigned flags=softfloat_exceptionFlags;
                softfloat_exceptionFlags=0;
                auto b=optimized(v.a,v.b,v.c);
                if(a.v!=b.v || flags!=softfloat_exceptionFlags) return 1;
            }
            Observation observations[2];
            for(unsigned pos=0;pos<2;pos++) {
                unsigned fast=(pair+pos)%2;
                Operation candidate=wrapper?approx_fma:optimized;
                observations[fast]=measure(values,fast?candidate:f32_mulAdd);
                if(pair) std::printf("%u,%s,%u,%s,%.6f\n", point.pct,point.shuffled?"random":"block",
                                     pair,fast?(wrapper?wrapper:"zero"):"base",observations[fast].ns);
            }
            if(!wrapper && (observations[0].hash!=observations[1].hash ||
               observations[0].flags!=observations[1].flags)) return 2;
        }
    }
}
