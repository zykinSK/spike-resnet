#pragma once

// Project extension xfp8. The opcode uses only integer registers.
#define FP8_OPCODE 0x0b
#define FP8_MASK 0xfe00707f
#define FP8_E4 0
#define FP8_E5 1
#define FP8_PACK 0
#define FP8_UNPACK 1
#define FP8_FMA_WIDE 2
#define FP8_FMA_NARROW 3
#define FP8_FMA_NARROW_BIAS 4

// E4M3FN operands, destructive rd = Q_acc(RN32(a*b + rd)).
// funct7 0..4 remain backward compatible with the original extension.
#define FP8_ACC_E4M7 5
#define FP8_ACC_F16 6
#define FP8_ACC_BF16 7
#define FP8_ACC_F32 8
