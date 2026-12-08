#include "output.h"
#include "fp8-network.h"

static Operand draw_operand(unsigned *seed, unsigned max_finite) {
    *seed = 1664525u * *seed + 1013904223u;
    const unsigned byte = *seed >> 24;
    return (byte & 0x7f) <= max_finite ? byte : byte & 0x80;
}

int main(void) {
    // Exhaust both FP8 code spaces, then probe FP32 to FP8 conversion and FMA.
    unsigned unpacked[256], packed[256];
    for (unsigned i = 0; i < 256; ++i) {
        float value = fp8_unpack(i);
        unpacked[i] = fp32_bits(value);
        packed[i] = fp8_pack(value);
    }
    write_output(unpacked, sizeof(unpacked));
    write_output(packed, sizeof(packed));

#if FP8_FORMAT == FP8_E4
    const float lhs = 0.875f, rhs = 1.5f; // 1.3125, midpoint above 1.25
    const float overflow_midpoint = 464.0f;
    const float zero_midpoint = 0x1p-10f;
    const unsigned max_finite = 0x7e;
#else
    const float lhs = 0.75f, rhs = 1.5f; // 1.125, midpoint above 1.0
    const float overflow_midpoint = 61440.0f;
    const float zero_midpoint = 0x1p-17f;
    const unsigned max_finite = 0x7b;
#endif
    const Operand a = fp8_pack(lhs), b = fp8_pack(rhs);
    const float tiny = 0x1p-30f;
    const unsigned probes[] = {
        fp8_pack(-0.0f), fp8_pack(zero_midpoint), fp8_pack(zero_midpoint * 1.125f),
        fp8_pack(overflow_midpoint), fp8_pack(overflow_midpoint + 1.0f),
        fp8_fma_wide(a, b, fp32_bits(tiny)),
        fp8_fma_narrow(a, b, 0),
        fp8_fma_narrow_bias(a, b, -tiny),
        fp8_fma_narrow_bias(a, b, tiny),
        fp8_fma_narrow(fp8_pack(1.0f), fp8_pack(1.0f), fp8_pack(-1.0f)),
    };
    write_output(probes, sizeof(probes));
    unsigned seed = 0x12345678;
    Operand fused[4096];
    for (unsigned i = 0; i < sizeof(fused); ++i) {
        const Operand x = draw_operand(&seed, max_finite);
        const Operand y = draw_operand(&seed, max_finite);
        const Operand c = draw_operand(&seed, max_finite);
        fused[i] = fp8_fma_narrow(x, y, c);
    }
    write_output(fused, sizeof(fused));
    return 0;
}
