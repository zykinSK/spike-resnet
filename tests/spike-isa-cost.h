// Included in an isolated copy of processor.cc by build-diagnostics.py.
// Replay the same network operands in each variant, outside guest timings.
#pragma once
#include "fp8-accumulator.h"
#include "softfloat.h"
#include <array>
#include <ctime>
#include <random>
#include <functional>
#include <algorithm>
#include <cstring>

namespace isa_cost {
struct Input { uint32_t word, a, b, c, pre; };
static_assert(sizeof(Input)==5*sizeof(uint32_t));
inline uint64_t ns() {
    timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
template<class T> std::vector<T> load(const char* path) {
    FILE* fp=std::fopen(path,"rb");
    if (!fp) std::abort();
    std::fseek(fp,0,SEEK_END);
    long size=std::ftell(fp);
    if (size<=0 || size%sizeof(T)) std::abort();
    std::rewind(fp);
    std::vector<T> v(size/sizeof(T));
    if (std::fread(v.data(),sizeof(T),v.size(),fp)!=v.size()) std::abort();
    std::fclose(fp);
    return v;
}
struct Case {
    const char* stage;
    const char* mode;
    size_t size;
    std::function<uint64_t()> execute;
};

// A compilation barrier makes even the control and identity quantizer observable.
template<class T, class Func>
Case make(const char* stage, const char* mode, const std::vector<T>& inputs, Func f) {
    constexpr unsigned repeats=96;
    return {stage,mode,repeats*inputs.size(),[&inputs,f]() {
        uint64_t hash=0;
        for (unsigned r=0;r<repeats;r++) {
            for (const auto& v:inputs) {
                auto value=f(v);
                asm volatile("" : "+r"(value));
                hash+=uint64_t(value);
            }
        }
        return hash;
    }};
}

template<class Decode> void run(processor_t* p, Decode decode) {
    using namespace xfp8_acc;
    auto values_in=load<Input>("work/spike-isa/cost/fma.bin");
    auto raw=load<uint32_t>("work/spike-isa/cost/pack.bin");
    auto& regs=p->get_state()->XPR;
    auto saved=regs;
    const auto flags=softfloat_exceptionFlags;
    const auto rounding=softfloat_roundingMode;
    softfloat_roundingMode=softfloat_round_near_even;
    std::vector<Case> cases;
    cases.push_back(make("loop","control",values_in,[](const Input& v){return v.pre;}));
    cases.push_back(make("expand_pair","e4m3",values_in,[](const Input& v){
        return (uint64_t(values[v.a])<<32)|values[v.b];
    }));
    cases.push_back(make("round","e4m7",values_in,[](const Input& v){return round_result<5>(v.pre);}));
    cases.push_back(make("round","f16",values_in,[](const Input& v){return round_result<6>(v.pre);}));
    cases.push_back(make("round","bf16",values_in,[](const Input& v){return round_result<7>(v.pre);}));
    cases.push_back(make("round","f32",values_in,[](const Input& v){return round_result<8>(v.pre);}));
    for (const auto& v:values_in) {
        if (v.a>255 || v.b>255 || f32_mulAdd({values[v.a]},{values[v.b]},{v.c}).v!=v.pre)
            std::abort();
    }
    const auto word=[](unsigned op) {
        return (op<<25)|(12u<<20)|(11u<<15)|(10u<<7)|FP8_OPCODE;
    };
    cases.push_back(make("registers","control",values_in,[&](const Input& v){
        regs.write(11,v.a); regs.write(12,v.b); regs.write(10,v.c);
        asm volatile("":::"memory");
        return regs[10];
    }));
    const auto pack=decode(insn_t(word(FP8_PACK)));
    cases.push_back(make("handler","pack",raw,[&,pack,ins=insn_t(word(FP8_PACK))](uint32_t x){
        regs.write(11,x);
        pack(p,ins,0x80000000u);
        return regs[10];
    }));
    const char* names[]={"legacy","e4m7","f16","bf16","f32"};
    unsigned idx=0;
    for (unsigned op:{FP8_FMA_WIDE,FP8_ACC_E4M7,FP8_ACC_F16,FP8_ACC_BF16,FP8_ACC_F32}) {
        const auto ins=insn_t(word(op));
        const auto handler=decode(ins);
        const char* name=names[idx++];
        cases.push_back(make("decode",name,values_in,[decode,op](const Input& v) {
            // Keep the register numbers from the sampled instruction.
            auto fn=decode(insn_t((v.word&0x01ffffffu)|(op<<25)));
            return reinterpret_cast<uintptr_t>(fn);
        }));
        cases.push_back(make("handler",name,values_in,[&,handler,ins](const Input& v){
            regs.write(11,v.a); regs.write(12,v.b); regs.write(10,v.c);
            handler(p,ins,0x80000000u);
            return regs[10];
        }));
    }
    std::mt19937 rng(20261220);
    for (unsigned round=0;round<=11;round++) {
        std::shuffle(cases.begin(),cases.end(),rng);
        for (auto& c:cases) {
            uint64_t before=ns();
            auto checksum=c.execute();
            uint64_t delta=ns()-before;
            if (round) std::fprintf(stderr,"bench,%u,%s,%s,%zu,%llu,%llu\n",round,c.stage,c.mode,c.size,
                           (unsigned long long)delta,(unsigned long long)checksum);
        }
    }
    regs=saved;
    softfloat_roundingMode=rounding;
    softfloat_exceptionFlags=flags;
}
}
