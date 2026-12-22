// Controlled Spike loops. 64 operations per iteration, 50,000 iterations.
// FMA inputs are exact in both formats: 1 + 1.5 * (±0.25), alternating.
#include "../src/spike/fp12-encoding.h"
.section .rodata
.balign 8
values: .float 1.5, 0.25, -0.25, 1.0
.byte 0x3c
.section .text
.globl main
main:
    la a0, values
    li t0, 50000
#ifdef PACKED
    li a1, 0x3c
    li a2, 0x28
    li a3, 0xa8
    li a4, 0x380
#else
    flw fa1, 0(a0)
    flw fa2, 4(a0)
    flw fa3, 8(a0)
    flw fa4, 12(a0)
#endif
    .balign 16
1:
    .rept 32
#ifdef LOADS
#ifdef PACKED
    lbu a1, 16(a0)
    lbu a1, 16(a0)
#else
    flw fa1, 0(a0)
    flw fa1, 0(a0)
#endif
#else
#ifdef PACKED
    .insn r FP8_OPCODE, 0, FP12_FMA, a4, a1, a2
    .insn r FP8_OPCODE, 0, FP12_FMA, a4, a1, a3
#else
    fmadd.s fa4, fa1, fa2, fa4
    fmadd.s fa4, fa1, fa3, fa4
#endif
#endif
    .endr
    addi t0, t0, -1
    bnez t0, 1b
#ifdef PACKED
    li t1, 0x380
    bne a4, t1, 2f
    li t1, 0x3c
    bne a1, t1, 2f
#else
    fmv.x.w t1, fa4
    li t2, 0x3f800000
    bne t1, t2, 2f
    fmv.x.w t1, fa1
    li t2, 0x3fc00000
    bne t1, t2, 2f
#endif
    li a0, 0
    ret
2:  li a0, 1
    ret
