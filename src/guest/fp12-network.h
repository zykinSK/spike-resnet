#pragma once
#include "../spike/fp12-encoding.h"

#define FP12_STR_(x) #x
#define FP12_STR(x) FP12_STR_(x)
#define FP12_INSN(op) ".insn r " FP12_STR(FP8_OPCODE) ",0," FP12_STR(op) ","

typedef unsigned char Operand;
typedef unsigned short Reduction; // low 12 bits, including the first bias

static inline Operand fp8_pack(float value) {
    union { float f; unsigned u; } v = {.f=value};
    unsigned rd;
    __asm__ (FP12_INSN(FP12_PACK_E4M3) "%0,%1,zero" : "=r"(rd) : "r"(v.u));
    return rd;
}

static inline Reduction begin_sum(float bias) {
    union { float f; unsigned u; } v = {.f=bias};
    unsigned rd;
    __asm__ (FP12_INSN(FP12_PACK) "%0,%1,zero" : "=r"(rd) : "r"(v.u));
    return rd;
}

static inline void add_term(Reduction *sum, Operand a, Operand b) {
    unsigned rd=*sum;
    __asm__ (FP12_INSN(FP12_FMA) "%0,%1,%2" : "+r"(rd) : "r"((unsigned)a), "r"((unsigned)b));
    *sum=rd;
}

static inline float finish_sum(Reduction sum) {
    union { float f; unsigned u; } v;
    __asm__ (FP12_INSN(FP12_UNPACK) "%0,%1,zero" : "=r"(v.u) : "r"((unsigned)sum));
    return v.f;
}
