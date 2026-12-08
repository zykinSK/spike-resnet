#pragma once

#include "../spike/mxfp4-encoding.h"

#define MX_STRING_(x) #x
#define MX_STRING(x) MX_STRING_(x)

static inline unsigned mx_scale(const float *values, unsigned count) {
    unsigned scale;
    __asm__ volatile (".insn r " MX_STRING(MX_OPCODE) "," MX_STRING(MX_SCALE) ",0,%0,%1,%2"
                      : "=r"(scale) : "r"(values), "r"(count) : "memory");
    return scale;
}

static inline unsigned long mx_pack(const float *values, unsigned count, unsigned scale) {
    unsigned long packed;
    __asm__ volatile (".insn r4 " MX_STRING(MX_OPCODE) "," MX_STRING(MX_PACK) ",0,%0,%1,%2,%3"
                      : "=r"(packed) : "r"(values), "r"(count), "r"(scale) : "memory");
    return packed;
}

static inline unsigned mx_dot(unsigned acc, const unsigned char *x, const unsigned char *w,
                              unsigned count, unsigned formats) {
#define MX_DOT_CASE(format) \
    __asm__ volatile (".insn r4 " MX_STRING(MX_OPCODE) "," MX_STRING(MX_DOT) "," \
                      MX_STRING(format) ",%0,%1,%2,%3" \
                      : "+r"(acc) : "r"(x), "r"(w), "r"(count) : "memory")
    switch (formats) {
    case 0: MX_DOT_CASE(0); break;
    case MX_W_BF: MX_DOT_CASE(MX_W_BF); break;
    case MX_X_BF: MX_DOT_CASE(MX_X_BF); break;
    default: MX_DOT_CASE(3); break;
    }
#undef MX_DOT_CASE
    return acc;
}
