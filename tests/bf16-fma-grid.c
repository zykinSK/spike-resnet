#include "output.h"

extern void bf16_dot_sites(float *, const unsigned short *, const unsigned short *,
                           unsigned, unsigned);

static unsigned short draw(unsigned *seed) {
    *seed = 1664525u * *seed + 1013904223u;
    const unsigned bits = *seed >> 16;
    return (bits & 0x7f80) == 0x7f80 ? bits & 0x8000 : bits;
}

int main(void) {
    enum { lanes = 32, batches = 128 };
    __asm__ volatile ("csrs mstatus,%0" :: "r"(0x600UL) : "memory");
    unsigned seed = 0x12345678;
    for (unsigned batch = 0; batch < batches; ++batch) {
        const unsigned short weight = draw(&seed);
        unsigned short patches[lanes];
        float accumulators[lanes];
        for (unsigned i = 0; i < lanes; ++i) {
            patches[i] = draw(&seed);
            union { unsigned bits; float value; } bias = {.bits = (unsigned)draw(&seed) << 16};
            accumulators[i] = bias.value;
        }
        bf16_dot_sites(accumulators, patches, &weight, lanes, 1);
        write_output(accumulators, sizeof(accumulators));
    }
    return 0;
}
