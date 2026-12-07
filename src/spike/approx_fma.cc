#include "stochastic.h"
#include <cerrno>
#include "softfloat.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

enum class Mode { fp32, bf16, fp8, fp8_acc, fp8_sr, e5m2, e5m2_acc, e5m2_sr };
static Mode read_mode() {
    const char* mode = std::getenv("SPIKE_APPROX_FMA");
    if (!mode || !std::strcmp(mode, "fp32")) return Mode::fp32;
    if (!std::strcmp(mode, "bf16")) return Mode::bf16;
    if (!std::strcmp(mode, "fp8")) return Mode::fp8;
    if (!std::strcmp(mode, "fp8_acc")) return Mode::fp8_acc;
    if (!std::strcmp(mode, "fp8_sr")) return Mode::fp8_sr;
    if (!std::strcmp(mode, "e5m2")) return Mode::e5m2;
    if (!std::strcmp(mode, "e5m2_acc")) return Mode::e5m2_acc;
    if (!std::strcmp(mode, "e5m2_sr")) return Mode::e5m2_sr;
    std::fprintf(stderr, "Unknown SPIKE_APPROX_FMA: %s\n", mode);
    std::exit(2);
}

static uint64_t read_seed() {
    const char* value = std::getenv("SPIKE_SR_SEED");
    if (!value) return 0;
    char* end;
    errno = 0;
    const auto seed = std::strtoull(value,&end,10);
    if (errno || end==value || *end || *value=='-') {
        std::fprintf(stderr,"SPIKE_SR_SEED must be an unsigned decimal integer\n");
        std::exit(2);
    }
    return seed;
}

float32_t approx_fma(float32_t a, float32_t b, float32_t c) {
    static const Mode mode = read_mode();
    if (mode == Mode::fp32) return f32_mulAdd(a, b, c);
    if (mode == Mode::bf16)
        return f32_mulAdd({approx::bf16(a.v)}, {approx::bf16(b.v)}, c);
    const bool e5 = mode == Mode::e5m2 || mode == Mode::e5m2_acc || mode == Mode::e5m2_sr;
    auto result = e5 ? f32_mulAdd({approx::e5m2(a.v)}, {approx::e5m2(b.v)}, c)
                     : f32_mulAdd({approx::e4m3fn(a.v)}, {approx::e4m3fn(b.v)}, c);
    if (mode == Mode::fp8_acc) result.v = approx::e4m3fn(result.v);
    if (mode == Mode::e5m2_acc) result.v = approx::e5m2(result.v);
    if (mode == Mode::fp8_sr || mode == Mode::e5m2_sr) {
        static const uint64_t seed = read_seed();
        static uint64_t counter = 0;
        const auto word = approx::draw(seed,counter++);
        result.v = e5 ? approx::stochastic_e5m2(result.v,word)
                      : approx::stochastic_e4m3(result.v,word);
    }
    return result;
}
