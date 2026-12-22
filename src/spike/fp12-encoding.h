#pragma once
#include "fp8-encoding.h"

// custom-0, funct3=0. Distinct from xfp8's widened accumulator (funct7=5).
#define FP12_FMA 9
#define FP12_PACK 10
#define FP12_UNPACK 11
#define FP12_PACK_E4M3 12
