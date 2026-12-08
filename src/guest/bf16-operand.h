#pragma once

static inline unsigned short bf16_operand(float value) {
    float boxed;
    unsigned bits;
    // fcvt.bf16.s with RNE. f8 supplies the fixed rs2 field of the encoding.
    __asm__ volatile (".insn r 0x53,0,0x22,%0,%1,f8" : "=f"(boxed) : "f"(value));
    __asm__ ("fmv.x.w %0,%1" : "=r"(bits) : "f"(boxed));
    return bits;
}
