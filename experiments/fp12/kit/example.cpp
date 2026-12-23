// The numerical example from slide 18, using the same arithmetic as Spike.
#include "src/spike/fp12-encoding.h"
#include "src/spike/fp12-fma.h"
#include <bit>
#include <cstdio>

int main() {
    constexpr unsigned word = (FP12_FMA << 25) | (13 << 20) | (11 << 15)
                            | (12 << 7) | FP8_OPCODE;  // a2, a1, a3
    constexpr auto a = fp12::pack<3>(std::bit_cast<uint32_t>(1.875f));
    constexpr auto c = fp12::pack<7>(std::bit_cast<uint32_t>(1.f / 128));
    constexpr unsigned result = fp12::fma(a, a, c);
    constexpr float value = std::bit_cast<float>(fp12::unpack(result));
    static_assert(word == 0x12d5860b && a == 0x3f && c == 0x040);
    static_assert(result == 0x462 && value == 3.53125f);
    std::printf("0x%08X  fmacc.e4m3.e4m7.p a2, a1, a3\n", word);
    std::printf("a1 = a3 = 0x%02X, a2 = 0x%03X\n", a, c);
    std::printf("1.875 * 1.875 + 1/128 = 3.5234375 -> E4M7 = %.5f (0x%03X)\n", value, result);
}
