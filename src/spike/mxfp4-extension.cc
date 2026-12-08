#include "mxfp4-encoding.h"

#include "extension.h"
#include "decode_macros.h"
#include "mmu.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace {
constexpr float64_t nan64{0x7ff8000000000000ULL};

float64_t decode_mx(unsigned code, unsigned scale) {
    constexpr double levels[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    if (scale == 255) return nan64;
    const uint64_t sign = uint64_t(code & 8) << 60;
    const uint64_t magnitude = std::bit_cast<uint64_t>(levels[code & 7]);
    // The E2M1 significand and E8M0 scale are exact throughout the FP64 exponent range.
    const uint64_t delta = uint64_t(int(scale) - 127) << 52;
    return {sign | (magnitude ? magnitude + delta : 0)};
}

unsigned encode_mx(uint32_t bits, unsigned scale) {
    constexpr double boundaries[] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5};
    const unsigned sign = (bits >> 28) & 8;
    if (scale == 255) return sign;
    const auto magnitude = std::bit_cast<float>(bits & 0x7fffffffU);
    const double normalized = std::ldexp(double(magnitude), 127 - int(scale));
    unsigned code = 0;
    for (double boundary : boundaries) {
        if (normalized < boundary || (normalized == boundary && !(code & 1))) break;
        ++code;
    }
    return sign | code;
}

template<bool bf16>
struct block_t {
    uint8_t bytes[64];
    unsigned scale = 0;

    block_t(mmu_t& mmu, reg_t addr, unsigned count) {
        if constexpr (bf16) {
            for (unsigned i = 0; i < count * 2; ++i) bytes[i] = mmu.load<uint8_t>(addr + i);
        } else {
            scale = mmu.load<uint8_t>(addr);
            for (unsigned i = 0; i < (count + 1) / 2; ++i)
                bytes[i] = mmu.load<uint8_t>(addr + 1 + i);
        }
    }

    float64_t value(unsigned index) const {
        if constexpr (bf16) {
            const auto code = uint16_t(bytes[2 * index] | (unsigned(bytes[2 * index + 1]) << 8));
            return bf16_to_f64({code});
        } else {
            return decode_mx((bytes[index / 2] >> (4 * (index % 2))) & 15, scale);
        }
    }
};

template<unsigned formats, bool DECODE_MACRO_USAGE_LOGGED>
reg_t dot(processor_t* p, insn_t insn, reg_t pc) {
    const reg_t count = RS3;
    if (count < 1 || count > 32) throw trap_illegal_instruction(insn.bits());
    const block_t<(formats & MX_X_BF) != 0> x(MMU, RS1, count);
    const block_t<(formats & MX_W_BF) != 0> w(MMU, RS2, count);
    const auto flags = softfloat_exceptionFlags;
    const auto rounding = softfloat_roundingMode;
    float32_t sum{uint32_t(READ_REG(insn.rd()))};
    for (unsigned i = 0; i < count; ++i) {
        // Keep the original reduction order and one FP32 rounding per term.
        softfloat_roundingMode = softfloat_round_odd;
        const auto fused = f64_mulAdd(x.value(i), w.value(i), f32_to_f64(sum));
        softfloat_roundingMode = softfloat_round_near_even;
        sum = f64_to_f32(fused);
    }
    softfloat_roundingMode = rounding;
    softfloat_exceptionFlags = flags;
    WRITE_RD(sum.v);
    return pc + 4;
}

template<bool DECODE_MACRO_USAGE_LOGGED>
reg_t scale(processor_t* p, insn_t insn, reg_t pc) {
    const reg_t count = RS2;
    if (count < 1 || count > 32) throw trap_illegal_instruction(insn.bits());
    const reg_t addr = RS1;
    uint32_t peak = 0;
    for (unsigned i = 0; i < count; ++i)
        peak = std::max(peak, MMU.load<uint32_t>(addr + 4 * i) & 0x7fffffffU);
    const int exponent = peak >> 23;
    // For finite inputs: clamp(floor(log2(peak)) - 2, -127, 127) + 127.
    // Both zero and all FP32 subnormals clamp to E8M0 code zero.
    WRITE_RD(exponent == 255 ? 255 : std::max(0, exponent - 2));
    return pc + 4;
}

template<bool DECODE_MACRO_USAGE_LOGGED>
reg_t pack(processor_t* p, insn_t insn, reg_t pc) {
    const reg_t count = RS2, factor = RS3;
    if (count < 1 || count > 16 || factor > 255) throw trap_illegal_instruction(insn.bits());
    const reg_t addr = RS1;
    uint64_t result = 0;
    for (unsigned i = 0; i < count; ++i)
        result |= uint64_t(encode_mx(MMU.load<uint32_t>(addr + 4 * i), factor)) << (4 * i);
    WRITE_RD(result);
    return pc + 4;
}

constexpr uint32_t encoding(unsigned op, unsigned formats = 0) {
    return MX_OPCODE | (op << 12) | (formats << 25);
}

constexpr uint32_t r4_mask = 0x0600707f, r_mask = 0xfe00707f;

insn_desc_t rv64(uint32_t match, uint32_t mask, insn_func_t fast, insn_func_t logged) {
    const auto& illegal = insn_desc_t::illegal_instruction;
    return {match, mask, illegal.fast_rv32i, fast, illegal.fast_rv32e, fast,
            illegal.logged_rv32i, logged, illegal.logged_rv32e, logged};
}

class xmxfp4_t : public extension_t {
public:
    const char* name() const override { return "xmxfp4"; }

    std::vector<insn_desc_t> get_instructions(const processor_t&) override {
        return {
            rv64(encoding(MX_DOT, 0), r4_mask, dot<0, false>, dot<0, true>),
            rv64(encoding(MX_DOT, MX_W_BF), r4_mask, dot<MX_W_BF, false>, dot<MX_W_BF, true>),
            rv64(encoding(MX_DOT, MX_X_BF), r4_mask, dot<MX_X_BF, false>, dot<MX_X_BF, true>),
            rv64(encoding(MX_DOT, MX_X_BF | MX_W_BF), r4_mask,
                 dot<MX_X_BF | MX_W_BF, false>, dot<MX_X_BF | MX_W_BF, true>),
            rv64(encoding(MX_SCALE), r_mask, scale<false>, scale<true>),
            rv64(encoding(MX_PACK), r4_mask, pack<false>, pack<true>),
        };
    }

    std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
        return {
            new disasm_insn_t("mxdot.mx.mx", encoding(MX_DOT, 0), r4_mask, {&rd, &rs1, &rs2, &rs3}),
            new disasm_insn_t("mxdot.mx.bf", encoding(MX_DOT, MX_W_BF), r4_mask, {&rd, &rs1, &rs2, &rs3}),
            new disasm_insn_t("mxdot.bf.mx", encoding(MX_DOT, MX_X_BF), r4_mask, {&rd, &rs1, &rs2, &rs3}),
            new disasm_insn_t("mxdot.bf.bf", encoding(MX_DOT, MX_X_BF | MX_W_BF), r4_mask, {&rd, &rs1, &rs2, &rs3}),
            new disasm_insn_t("mxscale.s", encoding(MX_SCALE), r_mask, {&rd, &rs1, &rs2}),
            new disasm_insn_t("mxpack.s", encoding(MX_PACK), r4_mask, {&rd, &rs1, &rs2, &rs3}),
        };
    }

private:
    struct reg_arg : arg_t {
        explicit reg_arg(size_t (insn_t::*field)()) : field(field) {}
        std::string to_string(insn_t insn) const override { return xpr_name[(insn.*field)()]; }
        size_t (insn_t::*field)();
    };
    const reg_arg rd{&insn_t::rd}, rs1{&insn_t::rs1}, rs2{&insn_t::rs2}, rs3{&insn_t::rs3};
};
}

REGISTER_EXTENSION(xmxfp4, []() { return new xmxfp4_t; })
