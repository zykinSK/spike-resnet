#include <cstddef>
#include "../src/spike/rounding.h"
extern "C" void convert(uint32_t *bits, size_t n, bool fp8) {
    for (size_t i = 0; i < n; ++i)
        bits[i] = fp8 ? approx::e4m3fn(bits[i]) : approx::bf16(bits[i]);
}
