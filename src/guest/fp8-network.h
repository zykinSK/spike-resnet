#pragma once

#include "../spike/fp8-encoding.h"

#define FP8_STR_(x) #x
#define FP8_STR(x) FP8_STR_(x)
#define FP8_INSN(op) ".insn r " FP8_STR(FP8_OPCODE) "," FP8_STR(FP8_FORMAT) "," FP8_STR(op) ","

typedef unsigned char Operand;

static inline unsigned fp32_bits(float value) {
    union { float value; unsigned bits; } word = {.value = value};
    return word.bits;
}

static inline float fp32_value(unsigned bits) {
    union { float value; unsigned bits; } word = {.bits = bits};
    return word.value;
}

static inline Operand fp8_pack(float value) {
    unsigned dest;
    __asm__ (FP8_INSN(FP8_PACK) "%0,%1,zero" : "=r"(dest) : "r"(fp32_bits(value)));
    return dest;
}

static inline float fp8_unpack(Operand value) {
    unsigned dest;
    __asm__ (FP8_INSN(FP8_UNPACK) "%0,%1,zero" : "=r"(dest) : "r"((unsigned)value));
    return fp32_value(dest);
}

#ifndef FP8_WIDE_OP
#define FP8_WIDE_OP FP8_FMA_WIDE
#elif FP8_FORMAT != FP8_E4 || FP8_WIDE_OP < FP8_ACC_E4M7 || FP8_WIDE_OP > FP8_ACC_F32
#error "Explicit accumulator requires E4M3FN and a valid custom funct7"
#endif

static inline unsigned fp8_fma_wide(Operand a, Operand b, unsigned acc) {
    __asm__ (FP8_INSN(FP8_WIDE_OP) "%0,%1,%2" : "+r"(acc) : "r"((unsigned)a), "r"((unsigned)b));
    return acc;
}

static inline Operand fp8_fma_narrow(Operand a, Operand b, Operand acc) {
    unsigned dest = acc;
    __asm__ (FP8_INSN(FP8_FMA_NARROW) "%0,%1,%2" : "+r"(dest) : "r"((unsigned)a), "r"((unsigned)b));
    return dest;
}

static inline Operand fp8_fma_narrow_bias(Operand a, Operand b, float bias) {
    unsigned dest = fp32_bits(bias);
    __asm__ (FP8_INSN(FP8_FMA_NARROW_BIAS) "%0,%1,%2" : "+r"(dest) : "r"((unsigned)a), "r"((unsigned)b));
    return dest;
}

#if defined(FP8_BLOCK)
typedef struct { float total; Operand partial; int used; } Reduction;

static inline Reduction begin_sum(float bias) { return (Reduction){bias, 0, 0}; }

static inline void add_term(Reduction *r, Operand a, Operand b) {
    r->partial = fp8_fma_narrow(a, b, r->partial);
    if (++r->used == FP8_BLOCK) {
        r->total += fp8_unpack(r->partial);
        r->partial = 0;
        r->used = 0;
    }
}

static inline float finish_sum(Reduction r) {
    return r.used ? r.total + fp8_unpack(r.partial) : r.total;
}
#elif defined(FP8_ACC)
typedef struct { float bias; Operand sum; int started; } Reduction;

static inline Reduction begin_sum(float bias) { return (Reduction){bias, 0, 0}; }

static inline void add_term(Reduction *r, Operand a, Operand b) {
    if (r->started) r->sum = fp8_fma_narrow(a, b, r->sum);
    else {
        r->sum = fp8_fma_narrow_bias(a, b, r->bias);
        r->started = 1;
    }
}

static inline float finish_sum(Reduction r) { return r.started ? fp8_unpack(r.sum) : r.bias; }
#else
typedef unsigned Reduction;

static inline Reduction begin_sum(float bias) { return fp32_bits(bias); }

static inline void add_term(Reduction *r, Operand a, Operand b) {
    *r = fp8_fma_wide(a, b, *r);
}

static inline float finish_sum(Reduction r) { return fp32_value(r); }
#endif
