#include "output.h"

// Run with the existing fp8_acc Spike. fmadd.s rounds each partial sum;
// the guest's normal fadd.s then merges complete and trailing blocks in FP32.
int main(void) {
    const int blocks[] = {4,8,16,32};
    float results[4];
    for (int j=0;j<4;++j) {
        float total=0.1171875f;
        for (int start=0;start<35;start+=blocks[j]) {
            float partial=0;
            for (int i=start;i<35 && i<start+blocks[j];++i) {
                float a=((i*31)%97-48)*0x1p-6f;
                float b=((i*17)%53-26)*0x1p-5f;
                __asm__ volatile ("fmadd.s %0,%1,%2,%0" : "+f"(partial) : "f"(a),"f"(b));
            }
            total+=partial;
        }
        results[j]=total;
    }
    write_output(results,sizeof(results));
    return 0;
}
