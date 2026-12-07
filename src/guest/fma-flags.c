// Exercise the architectural fcsr and operand NaN boxing through actual RISC-V instructions.
#include "output.h"
struct observation { unsigned result, fcsr; };
int main(void) {
    const unsigned inputs[][3] = {
        {0,0x40400000,0x3f800000}, {0x80000000,1,0x80000001},
        {0xff7fffff,0,0xbf800000}, {0x80000000,0x40000000,0x80000000},
        {0,0x7f800000,0x3f800000}, {0,0x7f800001,0x3f800000},
        {0,0xbf800000,0x7fc00000}, {0,0x7f7fffff,0x7f800000},
        {0x3f800001,0x3f800001,0x3f800000}, {0x7f7fffff,0x40000000,0},
        {1,0x3f000000,0}, {0x3f800000,0x3f800000,0xbf800000}
    };
    for (unsigned mode=0; mode<5; ++mode) {
        for (unsigned flags=0; flags<32; ++flags) {
            for (unsigned i=0; i<sizeof(inputs)/sizeof(inputs[0]); ++i) {
                struct observation value;
                unsigned long bits, csr;
                __asm__ volatile (
                    "csrw fcsr,%[cfg]\n\t"
                    "fmv.w.x ft0,%[a]\n\tfmv.w.x ft1,%[b]\n\tfmv.w.x ft2,%[c]\n\t"
                    "fmadd.s ft0,ft0,ft1,ft2,dyn\n\t"
                    "fmv.x.w %[out],ft0\n\tcsrr %[csr], fcsr"
                    : [out]"=r"(bits), [csr]"=r"(csr)
                    : [cfg]"r"((mode<<5)|flags), [a]"r"(inputs[i][0]),
                      [b]"r"(inputs[i][1]), [c]"r"(inputs[i][2])
                    : "ft0","ft1","ft2","memory");
                value.result=bits;
                value.fcsr=csr;
                write_output(&value,sizeof(value));
            }
        }
    }
    return 0;
}
