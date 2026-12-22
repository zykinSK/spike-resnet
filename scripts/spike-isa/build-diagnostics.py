"""Instrument scratch copies only. Never patch the running Spike checkout."""
from pathlib import Path
import subprocess
from network import W, SPIKE, SOURCE, build_extension


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError(f"Spike source mismatch: {before}")
    return text.replace(before, after)


def build(kind):
    stage = W / kind
    stage.mkdir(exist_ok=True, parents=True)
    b = SPIKE.parent
    source = (SOURCE / "riscv/processor.cc").read_text()
    if kind == "count":
        source = replace_once(
            source,
            "  const auto& pool = opcode_map[",
            """
  if ((insn.bits() & 0x707f) == 0x0b) {
    unsigned code=(insn.bits()>>25)&127;
    ++isa_decode_count[code];
  }
  const auto& pool = opcode_map[""",
        )
        source = replace_once(
            source,
            "processor_t::~processor_t()\n{",
            """processor_t::~processor_t()
{
  for (int op=0;op<128;++op)
    if (isa_decode_count[op])
      fprintf(stderr,"decode,%d,%llu\\n",op,isa_decode_count[op]);""",
        )
        source = "static unsigned long long isa_decode_count[128];\n" + source
        ext = Path("src/spike/fp8-extension.cc").read_text()
        ext = replace_once(
            ext,
            "    const auto a = uint32_t(RS1);",
            """    const auto a = uint32_t(RS1);
    auto index=isa_stats.calls[operation]++;
    if constexpr (operation==FP8_ACC_E4M7) {
        if (index%8191==0) {
            fprintf(stderr,"sample,%u,%u,%u,%u\\n",unsigned(insn.bits()),
                    unsigned(uint8_t(a)),unsigned(uint8_t(RS2)),uint32_t(READ_REG(insn.rd())));
        }
    }
    if constexpr (operation==FP8_PACK) {
        if (index%127==0) fprintf(stderr,"pack,%u\\n",a);
    }""",
        )
        ext = ext.replace('#include "fp8-', '#include "../../../src/spike/fp8-')
        ext = replace_once(
            ext,
            "namespace {",
            """namespace {
struct IsaStats {
    unsigned long long calls[128]{};
    ~IsaStats() {
        for (int op=0;op<128;++op)
            if (calls[op]) fprintf(stderr,"execute,%d,%llu\\n",op,calls[op]);
    }
} isa_stats;""",
        )
        (stage / "count.cc").write_text(ext)
        build_extension(stage / "count.so", stage / "count.cc")
    elif kind == "cost":
        source = replace_once(source, "#undef STATE", '#include "spike-isa-cost.h"\n#undef STATE')
        source = replace_once(
            source,
            "  if (!custom_extensions.insert(",
            """  if (std::string(x->name())=="xfp8")
    isa_cost::run(this, [this](insn_t word) { return decode_insn(word); });
  if (!custom_extensions.insert(""",
        )
    else:
        raise ValueError(kind)
    (stage / "processor.cc").write_text(source)
    inc = [b, SOURCE, Path("tests"), Path("src/spike")] + [
        SOURCE / s
        for s in (
            "riscv",
            "fesvr",
            "disasm",
            "customext",
            "fdt",
            "softfloat",
            "spike_main",
            "spike_dasm",
            "berkeley-softfloat-3/source/include",
            "berkeley-softfloat-3/source/RISCV",
        )
    ]
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-g0",
            "-fPIC",
            *(flag for path in inc for flag in ("-iquote", path)),
            "-c",
            stage / "processor.cc",
            "-o",
            stage / "processor.o",
        ],
        check=True,
    )
    subprocess.run(
        [
            "g++",
            "-Wl,--export-dynamic",
            "-o",
            (stage / "spike").resolve(),
            "extension.o",
            "spike.o",
            (stage / "processor.o").resolve(),
            "libspike_main.a",
            "libriscv.a",
            "libdisasm.a",
            "libsoftfloat.a",
            "libfesvr.a",
            "libfdt.a",
            "-lpthread",
        ],
        cwd=b,
        check=True,
    )


if __name__ == "__main__":
    import sys

    for kind in sys.argv[1:] or ("count", "cost"):
        build(kind)
