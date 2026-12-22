// Separate experimental build of xfp8, never loaded in the original runs.
// Guest registers carry widened codes. Only their value grid changes.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "rounding.h"

static uint32_t study_accumulator(uint32_t bits) {
    static const int width=[] {
        const char* mode=std::getenv("STUDY_ACC");
        if (mode && !std::strcmp(mode,"5-5")) return 5;
        if (mode && !std::strcmp(mode,"5-10")) return 10;
        if (mode && !std::strcmp(mode,"8-7")) return 16;
        if (mode && !std::strcmp(mode,"4-7")) return 7;
        std::abort();
    }();
    if (width==16) return approx::bf16(bits);
    const auto sign=bits&0x80000000u;
    const auto mag=bits&0x7fffffffu;
    if (mag<(width==7 ? 0x3c800000u : 0x38800000u)) {
        float scale=width==7 ? 0x1p13f : (width==5 ? 0x1p19f : 0x1p24f);
        float z=std::nearbyint(std::bit_cast<float>(mag)*scale)/scale;
        return sign|std::bit_cast<uint32_t>(z);
    }
    if (mag>=0x7f800000u) return bits;
    unsigned spacing=1u<<(23-width);
    unsigned rounded=(mag+spacing/2-1+((mag/spacing)&1))&~(spacing-1);
    return sign|(rounded>=(width==7 ? 0x43800000u : 0x47800000u) ? 0x7f800000u : rounded);
}
#define STUDY_ACC_WIDTH
#include "fp8-extension.cc"
