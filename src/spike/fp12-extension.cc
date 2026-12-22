#include "fp12-encoding.h"
#include "fp12-fma.h"
#include "extension.h"
#include "decode_macros.h"

namespace {
template<unsigned op, bool DECODE_MACRO_USAGE_LOGGED>
reg_t execute(processor_t* p, insn_t insn, reg_t pc) {
    const uint32_t a=RS1;
    uint32_t result;
    if constexpr (op==FP12_FMA)
        result=fp12::fma(a,RS2,READ_REG(insn.rd()));
    else if constexpr (op==FP12_PACK) result=fp12::pack<7>(a);
    else if constexpr (op==FP12_UNPACK) result=fp12::unpack(a);
    else result=fp12::pack<3>(a);
    WRITE_RD(result);
    return pc+4;
}

constexpr uint32_t encoding(unsigned op) { return FP8_OPCODE | (op<<25); }
constexpr uint32_t mask(unsigned op) {
    return FP8_MASK | (op==FP12_FMA ? 0 : 0x01f00000u); // conversions require rs2=x0
}
template<unsigned op> insn_desc_t instruction() {
    constexpr auto run=execute<op,false>, logged=execute<op,true>;
    return {encoding(op),mask(op),run,run,run,run,logged,logged,logged,logged};
}

class xfp12_t : public extension_t {
    struct reg_arg : arg_t {
        explicit reg_arg(size_t (insn_t::*field)()) : field(field) {}
        std::string to_string(insn_t insn) const override { return xpr_name[(insn.*field)()]; }
        size_t (insn_t::*field)();
    };
    const reg_arg rd{&insn_t::rd}, rs1{&insn_t::rs1}, rs2{&insn_t::rs2};
public:
    const char* name() const override { return "xfp12"; }
    std::vector<insn_desc_t> get_instructions(const processor_t&) override {
        return {instruction<FP12_FMA>(),instruction<FP12_PACK>(),
                instruction<FP12_UNPACK>(),instruction<FP12_PACK_E4M3>()};
    }
    std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
        return {
            new disasm_insn_t("fmacc.e4m3.e4m7.p",encoding(FP12_FMA),mask(FP12_FMA),{&rd,&rs1,&rs2}),
            new disasm_insn_t("fcvt.e4m7.s",encoding(FP12_PACK),mask(FP12_PACK),{&rd,&rs1}),
            new disasm_insn_t("fcvt.s.e4m7",encoding(FP12_UNPACK),mask(FP12_UNPACK),{&rd,&rs1}),
            new disasm_insn_t("fcvt.e4m3fn.s",encoding(FP12_PACK_E4M3),mask(FP12_PACK_E4M3),{&rd,&rs1})
        };
    }
};
}
REGISTER_EXTENSION(xfp12, []() { return new xfp12_t; })
