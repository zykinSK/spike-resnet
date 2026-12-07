#include "output.h"
static float a[2048], b[2048];

__attribute__((noinline))
static float dot(const float *x, const float *y, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i)
        sum += x[i] * y[i];
    return sum;
}

int main(void) {
    for (int i = 0; i < 2048; ++i) {
        a[i] = ((i * 31) % 97 - 48) * 0x1p-6f;
        b[i] = ((i * 17) % 53 - 26) * 0x1p-5f;
    }
    // Exact halfway cases and an input affected by BF16 rounding.
    a[0] = 1.00390625f;
    b[0] = 1.0f;
#ifdef DOT_REPEAT
    float last = 0.0f;
    for (int k = 0; k < DOT_REPEAT; ++k) {
        // Keep the compiler from hoisting repeated reads out of the loop.
        __asm__ volatile ("" ::: "memory");
        last = dot(a, b, 2048);
    }
    write_output(&last, sizeof(last));
#else
    const int sizes[] = {1, 16, 128, 2048};
    for (int j = 0; j < 4; ++j) {
        float result = dot(a, b, sizes[j]);
        write_output(&result, sizeof(result));
    }
#endif
    return 0;
}
