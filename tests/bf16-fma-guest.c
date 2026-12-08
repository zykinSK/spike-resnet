#include "output.h"

extern void bf16_dot_sites(float *, const unsigned short *, const unsigned short *,
                           unsigned, unsigned);

int main(void) {
    __asm__ volatile ("csrs mstatus,%0" :: "r"(0x600UL) : "memory");
    // Product 259/256 sits halfway between 0x3f81 and 0x3f82 in BF16.
    // The tiny offsets vanish in FP32, but the fused BF16 result must see them.
    const unsigned short patches[] = {0x3f94, 0x3f94, 0x3f94}; // 37/32
    const unsigned short weights[] = {0x3f60};                 // 7/8
    float sums[] = {-0x1p-30f, 0, 0x1p-30f};
    bf16_dot_sites(sums, patches, weights, 3, 1);
    write_output(sums, sizeof(sums));
    unsigned flags;
    __asm__ volatile ("csrr %0,fflags" : "=r"(flags));
    write_output(&flags, sizeof(flags));
    return 0;
}
