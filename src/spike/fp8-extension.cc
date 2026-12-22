#include "fp8-encoding.h"
#include "fp8-accumulator.h"

#include "extension.h"
#include "decode_macros.h"

#include <array>

namespace {
template<unsigned fraction, int bias, unsigned max_finite>
struct fp8_t {
    static constexpr unsigned unit = 1U << fraction;
    static constexpr int max_exponent = (max_finite >> fraction) - bias;
    static constexpr bool has_infinity = max_finite == 0x7b;
    static constexpr unsigned nan = has_infinity ? 0x7e : 0x7f;
    static constexpr unsigned overflow = max_finite + 1;
    static constexpr uint64_t hidden = uint64_t{1} << 52;

    static constexpr float64_t decode(unsigned byte) {
        const uint64_t sign = uint64_t(byte & 0x80) << 56;
        const unsigned code = byte & 0x7f;
        if (code > max_finite) {
            if (has_infinity && code == overflow) return {sign | 0x7ff0000000000000ULL};
            return {sign | 0x7ff8000000000000ULL};
        }
        if (code == 0) return {sign};
        int exponent = int(code >> fraction) - bias;
        unsigned significand = unit | (code & (unit - 1));
        if (code < unit) {
            exponent = 1 - bias;
            significand = code;
            while (significand < unit) {
                significand <<= 1;
                --exponent;
            }
        }
        return {sign | (uint64_t(exponent + 1023) << 52)
                     | (uint64_t(significand - unit) << (52 - fraction))};
    }

    static unsigned encode(float64_t value) {
        const uint64_t magnitude = value.v & 0x7fffffffffffffffULL;
        const unsigned sign = (value.v >> 56) & 0x80;
        if (magnitude > 0x7ff0000000000000ULL) return sign | nan;
        const int exponent = int(magnitude >> 52) - 1023;
        if (exponent > max_exponent) return sign | overflow;
        if (exponent < -bias - int(fraction)) return sign;
        const bool subnormal = exponent < 1 - bias;
        const unsigned shift = 52 - fraction + (subnormal ? 1 - bias - exponent : 0);
        const uint64_t significand = hidden | (magnitude & (hidden - 1));
        const uint64_t half = uint64_t{1} << (shift - 1);
        const unsigned rounded = (significand + half - 1 + ((significand >> shift) & 1)) >> shift;
        const unsigned code = subnormal ? rounded : ((exponent + bias - 1) << fraction) + rounded;
        return sign | (code > max_finite ? overflow : code);
    }

    static constexpr auto table = [] {
        std::array<float64_t, 256> values{};
        for (unsigned i = 0; i < values.size(); ++i) values[i] = decode(i);
        return values;
    }();
};

using e4m3fn = fp8_t<3, 7, 0x7e>;
using e5m2 = fp8_t<2, 15, 0x7b>;

template<typename Format, unsigned operation, bool DECODE_MACRO_USAGE_LOGGED>
reg_t fp8_operation(processor_t* p, insn_t insn, reg_t pc) {
    const auto flags = softfloat_exceptionFlags;
    const auto rounding = softfloat_roundingMode;
    softfloat_roundingMode = softfloat_round_near_even;
    const auto a = uint32_t(RS1);
    uint32_t result;
    if constexpr (operation >= FP8_ACC_E4M7) {
        // The instruction selects the grid. The first rd can contain an FP32 bias.
        const float32_t x{xfp8_acc::values[uint8_t(a)]};
        const float32_t w{xfp8_acc::values[uint8_t(RS2)]};
        const float32_t c{uint32_t(READ_REG(insn.rd()))};
        result = xfp8_acc::round_result<operation>(f32_mulAdd(x,w,c).v);
    } else if constexpr (operation == FP8_PACK) {
        result = Format::encode(f32_to_f64({a}));
    } else if constexpr (operation == FP8_UNPACK) {
        result = f64_to_f32(Format::table[uint8_t(a)]).v;
    } else {
        const auto acc = uint32_t(READ_REG(insn.rd()));
        const float64_t c = operation == FP8_FMA_NARROW
            ? Format::table[uint8_t(acc)] : f32_to_f64({acc});
        // Preserve the sticky bit in the intermediate so narrowing rounds the
        // exact fused result once, including at a midpoint of the destination.
        softfloat_roundingMode = softfloat_round_odd;
        const auto fused = f64_mulAdd(Format::table[uint8_t(a)], Format::table[uint8_t(RS2)], c);
        softfloat_roundingMode = softfloat_round_near_even;
        if constexpr (operation == FP8_FMA_WIDE) {
            result = f64_to_f32(fused).v;
#ifdef STUDY_ACC_WIDTH
            result = study_accumulator(result);
#endif
        } else result = Format::encode(fused);
    }
    // These integer-register instructions have a fixed rounding policy and leave fcsr alone.
    softfloat_roundingMode = rounding;
    softfloat_exceptionFlags = flags;
    WRITE_RD(result);
    return pc + 4;
}

constexpr uint32_t encoding(unsigned format, unsigned operation) {
    return FP8_OPCODE | (format << 12) | (operation << 25);
}

template<typename Format, unsigned format, unsigned operation>
insn_desc_t instruction() {
    constexpr auto run = fp8_operation<Format, operation, false>;
    constexpr auto logged = fp8_operation<Format, operation, true>;
    return {encoding(format, operation), FP8_MASK, run, run, run, run, logged, logged, logged, logged};
}

class xfp8_t : public extension_t {
public:
    const char* name() const override { return "xfp8"; }

    std::vector<insn_desc_t> get_instructions(const processor_t&) override {
        return {
            instruction<e4m3fn, FP8_E4, FP8_PACK>(),
            instruction<e4m3fn, FP8_E4, FP8_UNPACK>(),
            instruction<e4m3fn, FP8_E4, FP8_FMA_WIDE>(),
            instruction<e4m3fn, FP8_E4, FP8_FMA_NARROW>(),
            instruction<e4m3fn, FP8_E4, FP8_FMA_NARROW_BIAS>(),
            instruction<e4m3fn, FP8_E4, FP8_ACC_E4M7>(),
            instruction<e4m3fn, FP8_E4, FP8_ACC_F16>(),
            instruction<e4m3fn, FP8_E4, FP8_ACC_BF16>(),
            instruction<e4m3fn, FP8_E4, FP8_ACC_F32>(),
            instruction<e5m2, FP8_E5, FP8_PACK>(),
            instruction<e5m2, FP8_E5, FP8_UNPACK>(),
            instruction<e5m2, FP8_E5, FP8_FMA_WIDE>(),
            instruction<e5m2, FP8_E5, FP8_FMA_NARROW>(),
            instruction<e5m2, FP8_E5, FP8_FMA_NARROW_BIAS>(),
        };
    }

    std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
        std::vector<disasm_insn_t*> disasms;
        const char* names[][5] = {
            {"fcvt.e4m3.s", "fcvt.s.e4m3", "fmacc.s.e4m3", "fmacc.e4m3", "fmacc.e4m3.s"},
            {"fcvt.e5m2.s", "fcvt.s.e5m2", "fmacc.s.e5m2", "fmacc.e5m2", "fmacc.e5m2.s"},
        };
        for (unsigned format = 0; format < 2; ++format)
            for (unsigned op = 0; op < 5; ++op)
                disasms.push_back(new disasm_insn_t(names[format][op], encoding(format, op),
                                                     FP8_MASK, {&xrd, &xrs1, &xrs2}));
        const char* wide[] = {"fmacc.e4m3.e4m7", "fmacc.e4m3.f16",
                              "fmacc.e4m3.bf16", "fmacc.e4m3.f32"};
        for (unsigned op=FP8_ACC_E4M7; op<=FP8_ACC_F32; ++op)
            disasms.push_back(new disasm_insn_t(wide[op-FP8_ACC_E4M7], encoding(FP8_E4, op),
                                                 FP8_MASK, {&xrd, &xrs1, &xrs2}));
        return disasms;
    }

private:
    struct reg_arg : arg_t {
        explicit reg_arg(size_t (insn_t::*field)()) : field(field) {}
        std::string to_string(insn_t insn) const override { return xpr_name[(insn.*field)()]; }
        size_t (insn_t::*field)();
    };
    const reg_arg xrd{&insn_t::rd}, xrs1{&insn_t::rs1}, xrs2{&insn_t::rs2};
};
}

REGISTER_EXTENSION(xfp8, []() { return new xfp8_t; })
