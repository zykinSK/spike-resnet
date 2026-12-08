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
