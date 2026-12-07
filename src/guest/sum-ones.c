#include "output.h"

int main(void) {
    const float one = 1.0f;
    float sum = 0.0f;
    float partial[32];
    for (unsigned i = 0; i < 32; ++i) {
        // Force the same guest FMA even though both multiplicands are constants.
        __asm__ volatile ("fmadd.s %0, %1, %1, %0" : "+f"(sum) : "f"(one));
        partial[i] = sum;
    }
    write_output(partial, sizeof(partial));
    return 0;
}
