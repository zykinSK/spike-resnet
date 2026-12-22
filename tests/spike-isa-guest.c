// Execute all four instructions in a single ELF, with conflicting frm and sticky flags.
#include "output.h"
#include "fp8-network.h"
extern const unsigned vectors[][3];
static unsigned long results[512][4];
#define DO_OP(index, op) do { \
    unsigned long rd = 0xabcdef0000000000ul | c; \
    __asm__ volatile (FP8_INSN(op) "%0,%1,%2" : "+r"(rd) : "r"(a), "r"(b)); \
    results[j][index] = rd; \
} while (0)
int main(void) {
    // Rounding toward +infinity, DZ and NX already set. All custom ops use RNE.
    const unsigned long control=(3u<<5) | 9u;
    __asm__ volatile("csrw fcsr,%0" :: "r"(control) : "memory");
    for (unsigned i=0; i<COUNT; i+=512) {
        const unsigned n=COUNT-i < 512 ? COUNT-i : 512;
        for (unsigned j=0;j<n;j++) {
            const unsigned *row=vectors[i+j];
            const unsigned long a=row[0]|0xdeadbeef12345600ul;
            const unsigned long b=row[1]|0x1122334455667700ul;
            const unsigned c=row[2];
            DO_OP(0,FP8_ACC_E4M7);
            DO_OP(1,FP8_ACC_F16);
            DO_OP(2,FP8_ACC_BF16);
            DO_OP(3,FP8_ACC_F32);
        }
        write_output(results,n*sizeof(results[0]));
    }
    unsigned long final;
    __asm__ volatile("csrr %0,fcsr" : "=r"(final) :: "memory");
    write_output(&final,sizeof(final));
    return final!=control;
}
