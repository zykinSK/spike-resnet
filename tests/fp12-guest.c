#include "output.h"
#include "fp12-network.h"

extern const unsigned vectors[][4];
static unsigned long results[512][4];

int main(void) {
    const unsigned long control=0x69; // upward rounding, DZ and NX set
    __asm__ volatile ("csrw fcsr,%0" :: "r"(control) : "memory");
    for (unsigned i=0;i<COUNT;i+=512) {
        unsigned n=COUNT-i < 512 ? COUNT-i : 512;
        for (unsigned j=0;j<n;++j) {
            const unsigned *v=vectors[i+j];
            unsigned long a=v[0]|0xdeadbeef12345600ul, b=v[1]|0xabcdef00ul;
            unsigned long c=v[2]|0x123456789abcd000ul, f=v[3]|0xdeadbeef00000000ul;
            unsigned long rd=c;
            __asm__ volatile (FP12_INSN(FP12_FMA) "%0,%1,%2" : "+r"(rd) : "r"(a), "r"(b));
            results[j][0]=rd;
            __asm__ volatile (FP12_INSN(FP12_PACK) "%0,%1,zero" : "=r"(rd) : "r"(f));
            results[j][1]=rd;
            __asm__ volatile (FP12_INSN(FP12_UNPACK) "%0,%1,zero" : "=r"(rd) : "r"(c));
            results[j][2]=rd;
            __asm__ volatile (FP12_INSN(FP12_PACK_E4M3) "%0,%1,zero" : "=r"(rd) : "r"(f));
            results[j][3]=rd;
        }
        write_output(results,n*sizeof(results[0]));
    }
    unsigned long after;
    __asm__ volatile ("csrr %0,fcsr" : "=r"(after) :: "memory");
    write_output(&after,sizeof(after));
    return after!=control;
}
